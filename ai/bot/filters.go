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

// BotConfigs are the weaker bot levels, which the engine plays by walking
// down the moves by static equity, taking each with a chance that falls
// with the words it forms and its length (its findability), or by a
// softmax over them.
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
