package crosscheck

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/domino14/word-golib/kwg"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/siuengine"
)

var endgameGoldens = flag.String("crosscheck.endgamegoldens", "",
	"write the endgame golden file into this directory (zigcore/src/golden/testdata)")

// TestWriteEndgameGoldens records the Go engine's endgame values for
// TestEndgameCrossCheck's and TestEndgameMultiPVCrossCheck's positions, for
// the Zig engine's tests once the Go engine is gone:
//
//	go test ./zigcore/crosscheck/ -run TestWriteEndgameGoldens -crosscheck.endgamegoldens $PWD/zigcore/src/golden/testdata
//
// The values are at a given depth, under the engine options that give Go's
// values (goGame + goplayout); see zigcore/src/golden/testdata/README.md.
func TestWriteEndgameGoldens(t *testing.T) {
	dir := *endgameGoldens
	if dir == "" {
		t.Skip("no -crosscheck.endgamegoldens directory")
	}
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	var b strings.Builder
	n := 0
	for _, bc := range boardCases {
		if bc.peg {
			continue
		}
		if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", bc.lexicon+".kwg")); err != nil {
			t.Fatalf("no %s word graph", bc.lexicon)
		}
		fmt.Fprintf(&b, "case %s %s %s\n", bc.lexicon, bc.dist, bc.layout)
		for i := range 6 {
			cgpStr := endgamePosition(t, cfg, bc, uint64(i))
			plies := 1 + i%4
			s, _ := goEndgameSolver(t, cfg, cgpStr)
			val, _, err := s.Solve(context.Background(), plies)
			if err != nil {
				t.Fatalf("%s: %v", cgpStr, err)
			}
			fmt.Fprintf(&b, "position %s\nendgame %d %d\n", cgpStr, plies, val)
			n++
		}
		if bc.layout != board.CrosswordGameLayout {
			continue
		}
		for i := range 4 {
			cgpStr := endgamePosition(t, cfg, bc, uint64(100+i))
			if line, ok := multiPVGolden(t, cfg, cgpStr, 2+i%2); ok {
				fmt.Fprintf(&b, "position %s\n%s\n", cgpStr, line)
				n++
			}
		}
	}
	path := filepath.Join(dir, "endgames.txt")
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d endgames", path, n)
}

// multiPVGolden solves an endgame for its three best moves and its
// lowest-scoring tile play besides, as compareMultiPV does: the line
// `top <plies> <also> <values...>`.
func multiPVGolden(t *testing.T, cfg *config.Config, cgpStr string, plies int) (string, bool) {
	t.Helper()
	s, _ := goEndgameSolver(t, cfg, cgpStr)
	g := s.Game()
	gd, err := kwg.GetKWG(cfg.WGLConfig(), g.LexiconName(), kwg.WithDistribution(g.Rules().LetterDistributionName()))
	if err != nil {
		t.Fatal(err)
	}
	gen := movegen.NewGordonGenerator(gd, g.Board(), g.Rules().LetterDistribution())
	var also *move.Move
	for _, m := range gen.GenAll(g.RackFor(g.PlayerOnTurn()), false) {
		if m.Action() == move.MoveTypePlay && (also == nil || m.Score() < also.Score()) {
			also = new(move.Move)
			also.CopyFrom(m)
		}
	}
	if also == nil {
		return "", false
	}
	s.SetThreads(2)
	s.SetSolveMultipleVariations(3)
	s.SetAlsoSolveMove(also)
	if _, _, err := s.Solve(context.Background(), plies); err != nil {
		t.Fatalf("%s: %v", cgpStr, err)
	}
	var values []string
	for _, v := range s.Variations() {
		values = append(values, fmt.Sprint(v.Score()))
	}
	return fmt.Sprintf("top %d %s %s", plies, siuengine.MoveToSIU(also, g.Board(), g.Alphabet()), strings.Join(values, ",")), true
}
