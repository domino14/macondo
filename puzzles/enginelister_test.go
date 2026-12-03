package puzzles

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/siuengine"
)

// testLister is the engine's move lister, one engine for the package's
// tests (MACONDO_ZIG_ENGINE, or the one zigcore/ builds); nil without one.
var testLister MoveLister

func TestMain(m *testing.M) {
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		path, _ = filepath.Abs("../zigcore/zig-out/bin/macondo-zig")
	}
	var e *siuengine.Engine
	if _, err := os.Stat(path); err == nil {
		e, err = siuengine.Start(path, siuengine.Options{
			DataPath: DefaultConfig.GetString(config.ConfigDataPath),
			Threads:  1,
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		testLister = e.ListMoves
	}
	code := m.Run()
	if e != nil {
		e.Close()
	}
	os.Exit(code)
}

// lister is the engine's move lister, or skips the test.
func lister(t *testing.T) MoveLister {
	t.Helper()
	if testLister == nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	return testLister
}

func gcgGame(t *testing.T, gcgfile string) *game.Game {
	t.Helper()
	h, err := gcgio.ParseGCG(DefaultConfig, fmt.Sprintf("./testdata/%s.gcg", gcgfile))
	if err != nil {
		t.Fatal(err)
	}
	h.ChallengeRule = pb.ChallengeRule_FIVE_POINT
	rules, err := game.NewBasicGameRules(DefaultConfig, "CSW21", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	g, err := game.NewFromHistory(h, rules, 0)
	if err != nil {
		t.Fatal(err)
	}
	return g
}
