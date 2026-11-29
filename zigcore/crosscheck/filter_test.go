package crosscheck

import (
	"flag"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

var filterGames = flag.Int("crosscheck.filtergames", 2, "games per case in the filtering-bot cross-check")

// TestFilterCrossCheck has every filtering bot (Macondo's weaker levels:
// common words and findability, ai/bot/filters.go) choose a move at every
// turn of static games in the Zig engine (`go gen` with the options
// bot.EngineFilterOptions gives), and Go's filter go down the moves the
// engine looked at, in its order and with its rolls: they must choose the
// same move. (The order itself, moves by static equity, is the move-list
// cross-checks'.)
func TestFilterCrossCheck(t *testing.T) {
	t.Parallel()
	e := startEngine(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	if err := e.Send("setoption name DataPath value " + dataPath); err != nil {
		t.Fatal(err)
	}
	var codes []pb.BotRequest_BotCode
	for c := range bot.BotConfigs {
		codes = append(codes, c)
	}
	slices.Sort(codes)
	for _, fc := range []struct {
		boardCase
		variant game.Variant
	}{
		{boardCase{lexicon: "NWL23", dist: "english", layout: board.CrosswordGameLayout}, game.VarClassic},
		{boardCase{lexicon: "CSW24", dist: "english", layout: board.CrosswordGameLayout}, game.VarClassic},
		{boardCase{lexicon: "RD29", dist: "german", layout: board.CrosswordGameLayout}, game.VarClassic},
		{boardCase{lexicon: "NWL23", dist: "english", layout: board.CrosswordGameLayout}, game.VarWordSmog},
	} {
		t.Run(fc.lexicon+"-"+string(fc.variant), func(t *testing.T) {
			if testing.Short() && fc.lexicon != "NWL23" {
				t.Skip("NWL23 only in -short mode")
			}
			games := *filterGames
			if testing.Short() {
				games = 1
			}
			turns := 0
			for gi := range games {
				turns += crossCheckFilterGame(t, e, cfg, fc.boardCase, fc.variant, codes, uint64(gi))
				if t.Failed() {
					return
				}
			}
			t.Logf("%d turns x %d bots match", turns, len(codes))
		})
	}
}

func crossCheckFilterGame(t *testing.T, e *Engine, cfg *config.Config, bc boardCase, variant game.Variant, codes []pb.BotRequest_BotCode, seed uint64) int {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, bc.lexicon, bc.layout, bc.dist, game.CrossScoreAndSet, variant)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "a", RealName: "a"}, {Nickname: "b", RealName: "b"}}
	g, err := game.NewGame(rules, players)
	if err != nil {
		t.Fatal(err)
	}
	var bagSeed [32]byte
	copy(bagSeed[:], fmt.Sprintf("filter-%s-%s-%d", bc.lexicon, variant, seed))
	g.SeedBag(bagSeed)
	g.StartGame()
	suffix := ""
	if variant == game.VarWordSmog {
		suffix = " var wordsmog;"
	}
	alph := g.Alphabet()
	turns := 0
	for g.Playing() == pb.PlayState_PLAYING {
		cgpStr := g.ToCGP(false) + suffix
		if err := e.Send("position cgp " + cgpStr); err != nil {
			t.Fatal(err)
		}
		for ci, code := range codes {
			opts, ok, err := bot.EngineFilterOptions(code, bc.lexicon)
			if err != nil || !ok {
				continue
			}
			cmd := fmt.Sprintf("go gen %s seed %d trace 1", opts, seed*1000+uint64(turns*len(codes)+ci))
			lines, err := e.Command(cmd, "bestmove")
			if err != nil {
				t.Fatalf("%s: %s: %v", cgpStr, cmd, err)
			}
			var rolls []float64
			var plays []*move.Move
			for _, l := range lines {
				f := strings.Fields(l)
				if len(f) < 4 || f[0] != "info" || f[1] != "filter" {
					continue
				}
				m, err := siuengine.MoveFromSIU(g, f[3])
				if err != nil {
					t.Fatalf("%s: %v", cgpStr, err)
				}
				plays = append(plays, m)
				for i := 4; i+1 < len(f); i++ {
					if f[i] == "roll" {
						r, err := strconv.ParseFloat(f[i+1], 64)
						if err != nil {
							t.Fatalf("bad roll in %q", l)
						}
						rolls = append(rolls, r)
					}
				}
			}
			got := strings.TrimPrefix(lines[len(lines)-1], "bestmove ")
			n := 0
			restore := bot.SetFilterRolls(func() float64 {
				defer func() { n++ }()
				if n < len(rolls) {
					return rolls[n]
				}
				return 1
			})
			want := ucgiMove(bot.FilterMove(cfg, g, plays, code), alph)
			restore()
			if want != got {
				t.Fatalf("%s (%s, %s): Go chose %s after %d rolls, Zig %s after %d; Zig said:\n  %s",
					cgpStr, code, cmd, want, n, got, len(rolls), strings.Join(lines, "\n  "))
			}
		}
		turns++
		// The game goes on with HastyBot's move.
		m := new(move.Move)
		m.CopyFrom(turnplayer.GenBestStaticTurn(g, staticPlayer(t, cfg, g), g.PlayerOnTurn()))
		if err := g.PlayMove(m, false, 0); err != nil {
			t.Fatal(err)
		}
	}
	return turns
}
