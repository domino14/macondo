package crosscheck

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/config"
)

// TestSimLogCrossCheck sims positions in both engines on one thread with
// the same seed, each writing its rollout log (Go's SetLogStream, the
// engine's `go sim ... log <file>`), and compares the logs byte for byte:
// plain runs, best-arm runs with and without bag cycles, endgame leaves,
// and tiles known on the opponent's rack (the records' inferred_rack).
func TestSimLogCrossCheck(t *testing.T) {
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
	const master = 20261201
	bc := boardCases[0]
	positions := simPositionsFrom(t, cfg, bc, automatic.DeriveSeed(master, 0), *simPositions)
	logs := 0
	for i, cgpStr := range positions {
		plies := 2 + i%3
		cases := []simCase{
			{plies: plies, iters: 6, seed: uint64(i + 1)},
			{plies: plies, stop: 99, cap: 60, bestCap: 2000, seed: uint64(i + 1)},
			{plies: plies, stop: 99, cap: 60, bestCap: 2000, seed: uint64(i + 1), cycle: true},
		}
		for _, c := range cases {
			compareSimLog(t, e, cfg, cgpStr, c)
			logs++
		}
		// Two tiles known on the opponent's rack.
		known := withKnownOppTiles(t, cfg, cgpStr, 2)
		for _, c := range cases[:2] {
			compareSimLog(t, e, cfg, known, c)
			logs++
		}
	}
	for i, cgpStr := range lowBagPositions(t, cfg, bc, automatic.DeriveSeed(master, 1), 2) {
		c := simCase{plies: 2 + i%3, iters: 6, seed: uint64(i + 1), leaves: true}
		compareSimLog(t, e, cfg, cgpStr, c)
		logs++
	}
	t.Logf("%d rollout logs match", logs)
}

// compareSimLog sims cgpStr in both engines, logging, and compares the
// logs.
func compareSimLog(t *testing.T, e *Engine, cfg *config.Config, cgpStr string, c simCase) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "simlog.yaml")
	if err := e.Send("setoption name Threads value 1"); err != nil {
		t.Fatal(err)
	}
	if err := e.Send("position cgp " + cgpStr); err != nil {
		t.Fatal(err)
	}
	cmd := c.command() + " log " + path
	lines, err := e.Command(cmd, "bestmove")
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range lines {
		if strings.HasPrefix(l, "info string error") {
			t.Fatalf("%s (%s): %s", cgpStr, cmd, l)
		}
	}
	zig, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var goLog bytes.Buffer
	c.log = &goLog
	goSim(t, cfg, cgpStr, automatic.DeriveSeed(c.seed, 0), c, 10)
	if goLog.Len() == 0 {
		t.Fatalf("%s (%s): Go wrote no log", cgpStr, cmd)
	}
	if !bytes.Equal(goLog.Bytes(), zig) {
		gl, zl := strings.Split(goLog.String(), "\n"), strings.Split(string(zig), "\n")
		for i := range min(len(gl), len(zl)) {
			if gl[i] != zl[i] {
				t.Fatalf("%s (%s): the logs differ at line %d:\n  Go:  %s\n  Zig: %s", cgpStr, cmd, i+1, gl[i], zl[i])
			}
		}
		t.Fatalf("%s (%s): Go's log has %d lines, Zig's %d", cgpStr, cmd, len(gl), len(zl))
	}
}

// withKnownOppTiles gives the opponent in cgpStr the first n tiles (in
// letter order) of those the player on turn can't see.
func withKnownOppTiles(t *testing.T, cfg *config.Config, cgpStr string, n int) string {
	t.Helper()
	g := parseCGP(t, cfg, cgpStr)
	unseen := slices.Clone(g.Bag().Tiles())
	slices.Sort(unseen)
	var opp strings.Builder
	for _, ml := range unseen[:n] {
		opp.WriteString(ml.UserVisible(g.Alphabet(), false))
	}
	f := strings.SplitN(cgpStr, " ", 3)
	racks := strings.SplitN(f[1], "/", 2)
	return fmt.Sprintf("%s %s/%s %s", f[0], racks[0], opp.String(), f[2])
}
