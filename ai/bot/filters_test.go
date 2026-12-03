package bot

import (
	"fmt"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/turnplayer"
	"github.com/domino14/word-golib/tilemapping"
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

func TestCombinations(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	ld, err := tilemapping.EnglishLetterDistribution(cfg.WGLConfig())
	is.NoErr(err)

	scc := createSubCombos(ld)
	cmbs := combinations(ld, scc, []tilemapping.MachineLetter{1, 5, 8, 10}, true)
	is.Equal(cmbs, uint64(1121))
}

// A long word is one of seven letters or more whatever the game's exchange
// limit: in Spanish (exchanges down to one tile in the bag) a short opening
// play is no long word, so a probabilistic bot finds it on a roll under its
// base chance alone, not under the long-word chance as well.
func TestFilterLongWordIsSevenLetters(t *testing.T) {
	is := is.New(t)
	if DefaultConfig.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	opts := &turnplayer.GameOptions{Variant: game.VarClassic}
	opts.Lexicon = &turnplayer.Lexicon{Name: "FILE2017", Distribution: "spanish"}
	players := []*pb.PlayerInfo{{Nickname: "p1", RealName: "one"}, {Nickname: "p2", RealName: "two"}}
	p, err := NewBotTurnPlayer(&BotConfig{Config: *DefaultConfig}, opts, players, pb.BotRequest_HASTY_BOT)
	is.NoErr(err)
	p.StartGame()
	p.SetBackupMode(game.NoBackup)
	is.Equal(p.ExchangeLimit(), 1)
	is.NoErr(p.SetRackFor(0, tilemapping.RackFromString("CASAERT", p.Alphabet())))

	var short *move.Move
	for _, m := range p.GenerateMoves(100_000) {
		if m.Action() != move.MoveTypePlay {
			continue
		}
		words, err := p.Board().FormedWords(m)
		is.NoErr(err)
		if len(words) == 1 && len(words[0]) == 4 {
			short = m
			break
		}
	}
	is.True(short != nil)
	// LEVEL1_PROBABILISTIC's base chance is 0.2, its long-word one 0.07.
	restore := SetFilterRolls(func() float64 { return 0.1 })
	defer restore()
	got := FilterMove(DefaultConfig, p.Game, []*move.Move{short}, pb.BotRequest_LEVEL1_PROBABILISTIC)
	is.True(got.Equals(short, false, false))
}
