package crosscheck

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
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

var filterGoldens = flag.String("crosscheck.filtergoldens", "",
	"write the filtering bots' golden file into this directory (zigcore/src/golden/testdata)")

// TestWriteFilterGoldens records, for positions of games in the filter
// cross-check's lexicons, every filtering bot's chance of taking each move
// (Macondo's findability and common-word lists: bot.FilterChance), for the
// Zig engine's tests once the Go engine is gone:
//
//	go test ./zigcore/crosscheck/ -run TestWriteFilterGoldens -crosscheck.filtergoldens $PWD/zigcore/src/golden/testdata
func TestWriteFilterGoldens(t *testing.T) {
	dir := *filterGoldens
	if dir == "" {
		t.Skip("no -crosscheck.filtergoldens directory")
	}
	cfg := config.DefaultConfig()
	var codes []pb.BotRequest_BotCode
	for c := range bot.BotConfigs {
		codes = append(codes, c)
	}
	slices.Sort(codes)
	var b strings.Builder
	n := 0
	for _, fc := range []struct {
		boardCase
		variant game.Variant
	}{
		{boardCase{lexicon: "NWL23", dist: "english", layout: board.CrosswordGameLayout}, game.VarClassic},
		{boardCase{lexicon: "CSW24", dist: "english", layout: board.CrosswordGameLayout}, game.VarClassic},
		{boardCase{lexicon: "RD29", dist: "german", layout: board.CrosswordGameLayout}, game.VarClassic},
		{boardCase{lexicon: "NWL23", dist: "english", layout: board.CrosswordGameLayout}, game.VarWordSmog},
	} {
		rules, err := game.NewBasicGameRules(cfg, fc.lexicon, fc.layout, fc.dist, game.CrossScoreAndSet, fc.variant)
		if err != nil {
			t.Fatal(err)
		}
		players := []*pb.PlayerInfo{{Nickname: "a", RealName: "a"}, {Nickname: "b", RealName: "b"}}
		g, err := game.NewGame(rules, players)
		if err != nil {
			t.Fatal(err)
		}
		var bagSeed [32]byte
		copy(bagSeed[:], fmt.Sprintf("golden-filter-%s-%s", fc.lexicon, fc.variant))
		g.SeedBag(bagSeed)
		g.StartGame()
		fmt.Fprintf(&b, "case %s %s %s %s\n", fc.lexicon, fc.dist, fc.layout, fc.variant)
		alph := g.Alphabet()
		for turn := 0; g.Playing() == pb.PlayState_PLAYING; turn++ {
			if turn%3 == 0 {
				fmt.Fprintf(&b, "position %s\n", g.ToCGP(false))
				// The moves the engine's bot looks at: all of them, or in
				// WordSmog (whose moves can't all be listed) Go's pool for
				// one move, its smallest: the best 20.
				limit := 1 << 30
				if fc.variant == game.VarWordSmog {
					limit = 20
				}
				plays := staticPlayer(t, cfg, g).GenerateMoves(limit)
				for _, code := range codes {
					opts, ok, err := bot.EngineFilterOptions(code, fc.lexicon)
					if err != nil || !ok {
						continue
					}
					var lines []string
					for _, m := range plays {
						c, err := bot.FilterChance(cfg, g, m, code)
						if err != nil {
							t.Fatalf("%s: %v", code, err)
						}
						if c > 0 {
							// To 1e-9: the engine's long-word chances may
							// differ from Go's in the last bit (another log).
							lines = append(lines, fmt.Sprintf("%s %d", siuengine.MoveToSIU(m, g.Board(), alph), int64(math.Round(c*1e9))))
						}
					}
					sort.Strings(lines)
					fmt.Fprintf(&b, "filter %s %d %s %s\n", code, len(lines), hashLines(lines), opts)
				}
				n++
			}
			m := new(move.Move)
			m.CopyFrom(turnplayer.GenBestStaticTurn(g, staticPlayer(t, cfg, g), g.PlayerOnTurn()))
			if err := g.PlayMove(m, false, 0); err != nil {
				t.Fatal(err)
			}
		}
	}
	path := filepath.Join(dir, "filters.txt")
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d positions", path, n)
}
