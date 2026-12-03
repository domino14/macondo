// Package bot holds the bot levels as the engine plays them: which ones
// sim, search endgames or read the opponent's rack, and the weaker
// levels' options.
package bot

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// BotConfigs are the weaker bot levels. The engine values each move at its
// equity less what the move costs the level to find, in equity points, and
// chooses by a softmax over the values at the level's temperature, or takes
// the best value with none. A bot passes only when it has no other move.
var BotConfigs = map[pb.BotRequest_BotCode]struct {
	// temperature is equity points per unit of log weight: the level's
	// strength. Zero: the move of the best value.
	temperature float64
	// wordCost is what a play costs for each word it forms after the
	// first; longCost what a main word of seven letters or more costs, and
	// findSlope what such a word costs for each unit of -ln of its probable
	// findability (how drawable its tiles are). They keep a level's
	// flavour, plays making several words and bingos found less often; at
	// the same strength, the long-word costs move how often a level bingos.
	//
	// The numbers are those of Go's filter, which walked down the moves
	// taking each on a roll under its chance (a base chance, times a lower
	// one for each word after the first, times a long-word chance and the
	// findability for a long word), restated exactly: each level's
	// temperature and long-word weight were fitted so that it wins half its
	// games against that walk and bingos as often (NWL23), and level 0 to
	// beat level 1 about one game in seven.
	wordCost, longCost, findSlope float64
	isCommonWord                  bool
	// allowFullLexiconTwos widens isCommonWord to admit any two-letter word
	// from the game's own lexicon. See lexicon.Hybrid for why the twos in
	// particular are worth letting through.
	allowFullLexiconTwos bool
}{
	pb.BotRequest_LEVEL0_COMMON_WORD_BOT: {temperature: 5.8233, wordCost: 10.748608460014022, longCost: 69.04871212321662, findSlope: 23.44577046, isCommonWord: true},
	pb.BotRequest_LEVEL1_COMMON_WORD_BOT: {temperature: 4.2776, wordCost: 5.1501140677846236, longCost: 39.65620987060265, findSlope: 17.22247312, isCommonWord: true},
	pb.BotRequest_LEVEL2_COMMON_WORD_BOT: {temperature: 2.8247, wordCost: 1.9579328409276775, longCost: 23.286711958276385, findSlope: 25.414108369999997, isCommonWord: true},
	pb.BotRequest_LEVEL3_COMMON_WORD_BOT: {temperature: 2.2371, wordCost: 0.6435735642818791, longCost: 20.174906092465143, findSlope: 29.106236969999998, isCommonWord: true},
	pb.BotRequest_LEVEL4_COMMON_WORD_BOT: {isCommonWord: true},

	pb.BotRequest_COMMON_WORD_PLUS_TWOS_BOT: {isCommonWord: true, allowFullLexiconTwos: true},

	pb.BotRequest_LEVEL0_PROBABILISTIC: {temperature: 6.5377, wordCost: 16.796385578755626, longCost: 76.94933629778043, findSlope: 23.08984886},
	pb.BotRequest_LEVEL1_PROBABILISTIC: {temperature: 4.9159, wordCost: 9.326052133700504, longCost: 46.170007928467186, findSlope: 17.36197562},
	pb.BotRequest_LEVEL2_PROBABILISTIC: {temperature: 3.8444, wordCost: 4.628553048950629, longCost: 33.233968623759814, findSlope: 20.649425719999996},
	pb.BotRequest_LEVEL3_PROBABILISTIC: {temperature: 3.3334, wordCost: 2.66174555457232, longCost: 27.5468336503753, findSlope: 26.23952478},
	pb.BotRequest_LEVEL4_PROBABILISTIC: {temperature: 2.2203, wordCost: 0.36084077916390966, longCost: 22.345080880927902, findSlope: 27.98355105},
	pb.BotRequest_LEVEL5_PROBABILISTIC: {temperature: 1.8541, wordCost: 0.30132634718182455, longCost: 13.900640063540887, findSlope: 62.294608030000006},
}

// IsCommonWordBot reports whether a bot code restricts the plays it will make
// to a common-word list. Such a bot loses equity against a full-lexicon
// evaluator on nearly every turn, by design, so callers that measure equity
// loss need to know not to hold it against them.
func IsCommonWordBot(botType pb.BotRequest_BotCode) bool {
	return BotConfigs[botType].isCommonWord
}

// EngineBotOptions are the Zig engine's `go gen` options for a filtering
// bot (zigcore/SIU.md): its common-word list and its costs and temperature,
// from BotConfigs. ok is false for a bot that doesn't filter.
func EngineBotOptions(botType pb.BotRequest_BotCode, lexName string) (opts string, ok bool, err error) {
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
	if bc.temperature > 0 {
		f := func(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }
		parts = append(parts, "softmax "+f(bc.temperature), "wordcost "+f(bc.wordCost),
			"longcost "+f(bc.longCost), "findslope "+f(bc.findSlope))
	}
	return strings.Join(parts, " "), true, nil
}
