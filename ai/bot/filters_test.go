package bot

import (
	"math"
	"strings"
	"testing"

	"github.com/matryer/is"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The engine's options for each bot: its word list, then its temperature
// and costs; nothing for a bot that doesn't filter.
func TestEngineBotOptions(t *testing.T) {
	is := is.New(t)
	opts, ok, err := EngineBotOptions(pb.BotRequest_LEVEL2_PROBABILISTIC, "NWL23")
	is.NoErr(err)
	is.True(ok)
	is.Equal(opts, "softmax 3.8444 wordcost 4.628553048950629 longcost 33.233968623759814 findslope 20.649425719999996")

	// The full-strength common-word bot takes its best move on the list.
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL4_COMMON_WORD_BOT, "CSW24")
	is.NoErr(err)
	is.True(ok)
	is.Equal(opts, "commonwords ECWL")
	opts, ok, err = EngineBotOptions(pb.BotRequest_COMMON_WORD_PLUS_TWOS_BOT, "NWL23")
	is.NoErr(err)
	is.True(ok)
	is.Equal(opts, "commonwords ECWL twos 1")
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL1_COMMON_WORD_BOT, "RD29")
	is.NoErr(err)
	is.True(ok)
	is.True(strings.HasPrefix(opts, "commonwords CGL softmax 4.2776 wordcost "))

	// Level 0, below BeginnerBot: common words for English, the
	// probabilistic one elsewhere.
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL0_COMMON_WORD_BOT, "NWL23")
	is.NoErr(err)
	is.True(ok)
	is.True(strings.HasPrefix(opts, "commonwords ECWL softmax 5.8233 "))
	is.True(IsCommonWordBot(pb.BotRequest_LEVEL0_COMMON_WORD_BOT))
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL0_PROBABILISTIC, "FILE2017")
	is.NoErr(err)
	is.True(ok)
	is.True(strings.HasPrefix(opts, "softmax 6.5377 "))

	_, ok, err = EngineBotOptions(pb.BotRequest_HASTY_BOT, "NWL23")
	is.NoErr(err)
	is.True(!ok)
}

// Each level's costs are those of Go's filter at its temperature: a
// chance c becomes -temperature ln c points, the long-word chances
// weighted by the level's fitted long-word weight. Level 1, from its
// parallel chance 0.15, long-word chance 0.07 and weight 3.5318.
func TestCostsFromTheFilterChances(t *testing.T) {
	is := is.New(t)
	bc := BotConfigs[pb.BotRequest_LEVEL1_PROBABILISTIC]
	near := func(a, b float64) bool { return a-b < 1e-9 && b-a < 1e-9 }
	is.True(near(bc.wordCost, -4.9159*math.Log(0.15)))
	is.True(near(bc.longCost, -4.9159*3.5318*math.Log(0.07)))
	is.True(near(bc.findSlope, 4.9159*3.5318))
}
