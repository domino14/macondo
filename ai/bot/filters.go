package bot

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/move"
)

// Note: because of the nature of this algorithm, the lower these numbers, the
// more time the bot will take to find its move.
var BotConfigs = map[pb.BotRequest_BotCode]struct {
	baseFindability     float64
	longWordFindability float64
	parallelFindability float64
	isCommonWord        bool
	// allowFullLexiconTwos widens isCommonWord to admit any two-letter word
	// from the game's own lexicon. See lexicon.Hybrid for why the twos in
	// particular are worth letting through.
	allowFullLexiconTwos bool
	// softmaxTemperature and softmaxLongWeight: in the Zig engine, the
	// bot chooses by a softmax over the moves (zigcore/SIU.md) instead of
	// filter's walk down them, these numbers fitted so that each level
	// wins half its games against the walk of the same level and bingos
	// as often as it in them (NWL23). Zero: the walk. Level 0 is level
	// 1's chances scaled down, walk and softmax each fitted to beat level 1
	// (as each plays it) about one game in seven.
	softmaxTemperature float64
	softmaxLongWeight  float64
}{
	pb.BotRequest_LEVEL0_COMMON_WORD_BOT: {baseFindability: 0.1579, longWordFindability: 0.0526, parallelFindability: 0.1579, isCommonWord: true, softmaxTemperature: 5.8233, softmaxLongWeight: 4.0262},
	pb.BotRequest_LEVEL1_COMMON_WORD_BOT: {baseFindability: 0.3, longWordFindability: 0.1, parallelFindability: 0.3, isCommonWord: true, softmaxTemperature: 4.2776, softmaxLongWeight: 4.0262},
	pb.BotRequest_LEVEL2_COMMON_WORD_BOT: {baseFindability: 0.7, longWordFindability: 0.4, parallelFindability: 0.5, isCommonWord: true, softmaxTemperature: 2.8247, softmaxLongWeight: 8.9971},
	pb.BotRequest_LEVEL3_COMMON_WORD_BOT: {baseFindability: 0.8, longWordFindability: 0.5, parallelFindability: 0.75, isCommonWord: true, softmaxTemperature: 2.2371, softmaxLongWeight: 13.0107},
	pb.BotRequest_LEVEL4_COMMON_WORD_BOT: {baseFindability: 1.0, longWordFindability: 1.0, parallelFindability: 1.0, isCommonWord: true},

	pb.BotRequest_COMMON_WORD_PLUS_TWOS_BOT: {baseFindability: 1.0, longWordFindability: 1.0, parallelFindability: 1.0, isCommonWord: true, allowFullLexiconTwos: true},

	pb.BotRequest_LEVEL0_PROBABILISTIC: {baseFindability: 0.1021, longWordFindability: 0.0357, parallelFindability: 0.0766, isCommonWord: false, softmaxTemperature: 6.5377, softmaxLongWeight: 3.5318},
	pb.BotRequest_LEVEL1_PROBABILISTIC: {baseFindability: 0.2, longWordFindability: 0.07, parallelFindability: 0.15, isCommonWord: false, softmaxTemperature: 4.9159, softmaxLongWeight: 3.5318},
	pb.BotRequest_LEVEL2_PROBABILISTIC: {baseFindability: 0.4, longWordFindability: 0.2, parallelFindability: 0.3, isCommonWord: false, softmaxTemperature: 3.8444, softmaxLongWeight: 5.3713},
	pb.BotRequest_LEVEL3_PROBABILISTIC: {baseFindability: 0.55, longWordFindability: 0.35, parallelFindability: 0.45, isCommonWord: false, softmaxTemperature: 3.3334, softmaxLongWeight: 7.8717},
	pb.BotRequest_LEVEL4_PROBABILISTIC: {baseFindability: 0.85, longWordFindability: 0.45, parallelFindability: 0.85, isCommonWord: false, softmaxTemperature: 2.2203, softmaxLongWeight: 12.6035},
	pb.BotRequest_LEVEL5_PROBABILISTIC: {baseFindability: 0.9, longWordFindability: 0.8, parallelFindability: 0.85, isCommonWord: false, softmaxTemperature: 1.8541, softmaxLongWeight: 33.5983},
}

// IsCommonWordBot reports whether a bot code restricts the plays it will make
// to a common-word list. Such a bot loses equity against a full-lexicon
// evaluator on nearly every turn, by design, so callers that measure equity
// loss need to know not to hold it against them.
func IsCommonWordBot(botType pb.BotRequest_BotCode) bool {
	return BotConfigs[botType].isCommonWord
}

func filter(cfg *config.Config, g *game.Game, rack *tilemapping.Rack, plays []*move.Move, botType pb.BotRequest_BotCode,
	lexName string) *move.Move {
	passMove := move.NewPassMove(rack.TilesOn(), g.Alphabet())
	if _, exists := BotConfigs[botType]; !exists {
		if len(plays) > 0 {
			return plays[0]
		}
		return passMove
	}
	chance, err := filterChance(cfg, g, botType, lexName)
	if err != nil {
		log.Err(err).Str("lexicon", lexName).Msg("bot-filter")
		return passMove
	}
	for _, play := range plays {
		// A roll for every move looked at, drawn before looking.
		r := filterRoll()
		c, err := chance(play)
		if err != nil {
			log.Err(err).Msg("bot-type-move-filter-internal-error")
			break
		}
		if r < c {
			return play
		}
	}
	return passMove
}

// FilterChance is a move's chance of being taken by a filtering bot on
// g's turn: 0 for a play with a word off its common-word list, 1 for a
// pass or for a play when the bot has no findability rolls.
func FilterChance(cfg *config.Config, g *game.Game, play *move.Move, botType pb.BotRequest_BotCode) (float64, error) {
	chance, err := filterChance(cfg, g, botType, g.LexiconName())
	if err != nil {
		return 0, err
	}
	return chance(play)
}

// filterChance is the function giving a move's chance of being taken by
// the bot: it is taken when its roll, uniform in [0, 1), is below it.
func filterChance(cfg *config.Config, g *game.Game, botType pb.BotRequest_BotCode, lexName string) (func(*move.Move) (float64, error), error) {
	botConfig := BotConfigs[botType]

	onList := func([]tilemapping.MachineWord) (bool, error) { return true, nil }
	if botConfig.isCommonWord {
		pld, err := tilemapping.ProbableLetterDistributionName(lexName)
		if err != nil {
			return nil, fmt.Errorf("could not load the probable letter distribution name: %w", err)
		}
		var commonWordLexicon string
		switch pld {
		case "english":
			commonWordLexicon = "ECWL"
		case "german":
			commonWordLexicon = "CGL"
		default:
			return nil, fmt.Errorf("no common word lexicon for letter distribution %s", pld)
		}

		// The common-word dictionary is not the game's lexicon, so no game
		// setup path has fetched it. Without it every play is rejected below
		// and the bot passes until the game ends, so it is worth fetching
		// here; a deployment whose data directory is read-only gets the same
		// failure it would have had anyway, just once instead of every turn.
		if err := lexicon.EnsureLexiconFileOnce(commonWordLexicon, ".kwg", cfg.WGLConfig()); err != nil {
			log.Info().Err(err).Str("commonWordLexicon", commonWordLexicon).
				Msg("could not fetch the common word lexicon")
		}
		gd, err := kwg.GetKWG(cfg.WGLConfig(), commonWordLexicon)
		if err != nil {
			log.Err(err).Str("commonWordLexicon", commonWordLexicon).Msg("could-not-load-cwl")
			onList = func([]tilemapping.MachineWord) (bool, error) { return false, err }
		} else {
			var lex lexicon.Lexicon = kwg.Lexicon{KWG: *gd}
			if botConfig.allowFullLexiconTwos {
				lex, err = withFullLexiconTwos(cfg, lex, lexName)
				if err != nil {
					return nil, fmt.Errorf("could not build the hybrid lexicon: %w", err)
				}
			}
			onList = func(mws []tilemapping.MachineWord) (bool, error) {
				// A validation error means at least one word is phony.
				return g.ValidateWords(lex, mws) == nil, nil
			}
		}
	}

	// LEVEL4_COMMON_WORD_BOT and COMMON_WORD_PLUS_TWOS_BOT are unfiltered
	// common-word bots: they take the best move their word list allows, with no
	// findability roll. Only apply findability if we're not one of those.
	findability := botType != pb.BotRequest_LEVEL4_COMMON_WORD_BOT &&
		botType != pb.BotRequest_COMMON_WORD_PLUS_TWOS_BOT
	dist := g.Bag().LetterDistribution()
	// XXX: This should be cached
	subChooseCombos := createSubCombos(dist)

	return func(play *move.Move) (float64, error) {
		switch play.Action() {
		case move.MoveTypeExchange:
			return botConfig.baseFindability, nil
		case move.MoveTypePlay:
		default:
			return 1, nil
		}
		mws, err := g.Board().FormedWords(play)
		if err != nil {
			return 0, fmt.Errorf("formed words: %w", err)
		}
		allowed, err := onList(mws)
		if err != nil {
			return 0, err
		}
		if !allowed {
			return 0, nil
		}
		if !findability {
			return 1, nil
		}
		ans := botConfig.baseFindability * math.Pow(botConfig.parallelFindability, float64(len(mws)-1))
		mw := mws[0] // assume len > 0
		// Check for long words (7 or more letters, whatever the
		// game's exchange limit)
		if len(mw) >= game.RackTileLimit {
			ans *= probableFindability(len(mw), combinations(dist, subChooseCombos, mw, true)) * botConfig.longWordFindability
		}
		return ans, nil
	}, nil
}

// withFullLexiconTwos wraps a common-word lexicon so that any two-letter word
// from the game's own lexicon also passes. The game lexicon is already loaded
// and globally cached by this point, so looking it up again is free.
func withFullLexiconTwos(cfg *config.Config, common lexicon.Lexicon, lexName string) (lexicon.Lexicon, error) {
	gd, err := kwg.GetKWG(cfg.WGLConfig(), lexName)
	if err != nil {
		return nil, err
	}
	return lexicon.NewHybrid(common, kwg.Lexicon{KWG: *gd}, 2)
}

// filterRoll is the roll for each move the filter looks at.
var filterRoll = frand.Float64

// SetFilterRolls replaces the filter's rolls, for a test that replays
// another engine's, and returns a function that puts them back. Not safe
// while bots are choosing moves.
func SetFilterRolls(roll func() float64) (restore func()) {
	prev := filterRoll
	filterRoll = roll
	return func() { filterRoll = prev }
}

// FilterMove is the move a filtering bot takes from plays (best first)
// on g's turn, as its turn does after ranking every move: for a test that
// gives it another engine's list.
func FilterMove(cfg *config.Config, g *game.Game, plays []*move.Move, botType pb.BotRequest_BotCode) *move.Move {
	return filter(cfg, g, g.RackFor(g.PlayerOnTurn()), plays, botType, g.LexiconName())
}

// EngineBotOptions are the Zig engine's `go gen` options for a filtering
// bot as the engine plays it: EngineFilterOptions, and the level's softmax
// if it has one.
func EngineBotOptions(botType pb.BotRequest_BotCode, lexName string) (opts string, ok bool, err error) {
	opts, ok, err = EngineFilterOptions(botType, lexName)
	if !ok || err != nil {
		return opts, ok, err
	}
	if bc := BotConfigs[botType]; bc.softmaxTemperature > 0 {
		f := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
		opts += " softmax " + f(bc.softmaxTemperature) + " longweight " + f(bc.softmaxLongWeight)
	}
	return opts, true, nil
}

// EngineFilterOptions are the Zig engine's `go gen` options for a
// filtering bot (zigcore/SIU.md): its findability chances and common-word
// list, from BotConfigs, as filter applies them (the walk down the moves).
// ok is false for a bot that doesn't filter.
func EngineFilterOptions(botType pb.BotRequest_BotCode, lexName string) (opts string, ok bool, err error) {
	bc, exists := BotConfigs[botType]
	if !exists {
		return "", false, nil
	}
	var parts []string
	if bc.isCommonWord {
		pld, err := tilemapping.ProbableLetterDistributionName(lexName)
		if err != nil {
			return "", false, err
		}
		switch pld {
		case "english":
			parts = append(parts, "commonwords ECWL")
		case "german":
			parts = append(parts, "commonwords CGL")
		default:
			return "", false, fmt.Errorf("no common word lexicon for letter distribution %s", pld)
		}
		if bc.allowFullLexiconTwos {
			parts = append(parts, "twos 1")
		}
	}
	if botType != pb.BotRequest_LEVEL4_COMMON_WORD_BOT &&
		botType != pb.BotRequest_COMMON_WORD_PLUS_TWOS_BOT {
		f := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
		parts = append(parts, "filter "+f(bc.baseFindability)+" "+f(bc.longWordFindability)+" "+f(bc.parallelFindability))
	}
	return strings.Join(parts, " "), true, nil
}

func probableFindability(wordLen int, combos uint64) float64 {
	// This assumes the following preconditions:
	//   len(word) >= 2
	//   combos >= 1
	return math.Min(math.Log10(float64(combos))/float64(wordLen-1), 1.0)
}

func createSubCombos(dist *tilemapping.LetterDistribution) [][]uint64 {
	// Adapted from GPL Zyzzyva's calculation code.
	maxFrequency := uint8(0)
	totalLetters := uint8(0)
	for _, value := range dist.Distribution() {
		freq := value
		totalLetters += freq
		if freq > maxFrequency {
			maxFrequency = freq
		}
	}
	// Precalculate M choose N combinations
	r := uint8(1)
	subChooseCombos := make([][]uint64, maxFrequency+1)
	for i := uint8(0); i <= maxFrequency; i, r = i+1, r+1 {
		subList := make([]uint64, maxFrequency+1)
		for j := uint8(0); j <= maxFrequency; j++ {
			if (i == j) || (j == 0) {
				subList[j] = 1.0
			} else if i == 0 {
				subList[j] = 0.0
			} else {
				subList[j] = subChooseCombos[i-1][j-1] +
					subChooseCombos[i-1][j]
			}
		}
		subChooseCombos[i] = subList
	}
	return subChooseCombos
}

func combinations(dist *tilemapping.LetterDistribution, subChooseCombos [][]uint64,
	alphagram tilemapping.MachineWord, withBlanks bool) uint64 {
	// Adapted from GPL Zyzzyva's calculation code.
	letters := make([]tilemapping.MachineLetter, 0)
	counts := make([]uint8, 0)
	combos := make([][]uint64, 0)
	for _, letter := range alphagram {
		foundLetter := false
		for j, char := range letters {
			if char == letter {
				counts[j]++
				foundLetter = true
				break
			}
		}
		if !foundLetter {
			letters = append(letters, letter)
			counts = append(counts, 1)
			combos = append(combos,
				subChooseCombos[dist.Distribution()[letter]])

		}
	}
	totalCombos := uint64(0)
	numLetters := len(letters)
	// Calculate combinations with no blanks
	thisCombo := uint64(1)
	for i := 0; i < numLetters; i++ {
		thisCombo *= combos[i][counts[i]]
	}
	totalCombos += thisCombo
	if !withBlanks {
		return totalCombos
	}
	// Calculate combinations with one blank
	for i := 0; i < numLetters; i++ {
		counts[i]--
		thisCombo = subChooseCombos[dist.Distribution()[0]][1]
		for j := 0; j < numLetters; j++ {
			thisCombo *= combos[j][counts[j]]
		}
		totalCombos += thisCombo
		counts[i]++
	}
	// Calculate combinations with two blanks
	for i := 0; i < numLetters; i++ {
		counts[i]--
		for j := i; j < numLetters; j++ {
			if counts[j] == 0 {
				continue
			}
			counts[j]--
			thisCombo = subChooseCombos[dist.Distribution()[0]][2]

			for k := 0; k < numLetters; k++ {
				thisCombo *= combos[k][counts[k]]
			}
			totalCombos += thisCombo
			counts[j]++
		}
		counts[i]++
	}
	return totalCombos
}
