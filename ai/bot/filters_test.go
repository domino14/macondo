package bot

import (
	"fmt"
	"strings"
	"testing"

	"github.com/matryer/is"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The engine's options for each bot: the walk's numbers, and the softmax
// after them for a level that has one; nothing for a bot that doesn't
// filter.
func TestEngineBotOptions(t *testing.T) {
	is := is.New(t)
	walk, ok, err := EngineFilterOptions(pb.BotRequest_LEVEL2_PROBABILISTIC, "NWL23")
	is.NoErr(err)
	is.True(ok)
	is.Equal(walk, "filter 0.4 0.2 0.3")
	opts, ok, err := EngineBotOptions(pb.BotRequest_LEVEL2_PROBABILISTIC, "NWL23")
	is.NoErr(err)
	is.True(ok)
	bc := BotConfigs[pb.BotRequest_LEVEL2_PROBABILISTIC]
	is.True(bc.softmaxTemperature > 0)
	is.Equal(opts, fmt.Sprintf("filter 0.4 0.2 0.3 softmax %v longweight %v", bc.softmaxTemperature, bc.softmaxLongWeight))

	// The full-strength common-word bot doesn't roll: no softmax.
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL4_COMMON_WORD_BOT, "CSW24")
	is.NoErr(err)
	is.True(ok)
	is.Equal(opts, "commonwords ECWL")
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL1_COMMON_WORD_BOT, "RD29")
	is.NoErr(err)
	is.True(ok)
	is.True(strings.HasPrefix(opts, "commonwords CGL filter 0.3 0.1 0.3 softmax "))

	// Level 0, below BeginnerBot: common words for English, the
	// probabilistic one elsewhere, each with its softmax.
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL0_COMMON_WORD_BOT, "NWL23")
	is.NoErr(err)
	is.True(ok)
	is.Equal(opts, "commonwords ECWL filter 0.1579 0.0526 0.1579 softmax 5.8233 longweight 4.0262")
	is.True(IsCommonWordBot(pb.BotRequest_LEVEL0_COMMON_WORD_BOT))
	opts, ok, err = EngineBotOptions(pb.BotRequest_LEVEL0_PROBABILISTIC, "FILE2017")
	is.NoErr(err)
	is.True(ok)
	is.Equal(opts, "filter 0.1021 0.0357 0.0766 softmax 6.5377 longweight 3.5318")

	_, ok, err = EngineBotOptions(pb.BotRequest_HASTY_BOT, "NWL23")
	is.NoErr(err)
	is.True(!ok)
}
