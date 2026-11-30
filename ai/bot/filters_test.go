package bot

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/turnplayer"
	"github.com/domino14/word-golib/tilemapping"
)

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
