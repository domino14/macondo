package gameanalysis

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/siuengine"
)

// enginePath is the Zig engine to test: MACONDO_ZIG_ENGINE, or the one
// zigcore/ builds; it skips without one.
func enginePath(t *testing.T) string {
	t.Helper()
	p := os.Getenv("MACONDO_ZIG_ENGINE")
	if p == "" {
		p, _ = filepath.Abs("../zigcore/zig-out/bin/macondo-zig")
	}
	if _, err := os.Stat(p); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	return p
}

// A game's first turns, a quick analysis of them, and engines to run it on.
func restartSetup(t *testing.T) (*pb.GameHistory, *Analyzer, func() *siuengine.Engine) {
	t.Helper()
	path := enginePath(t)
	cfg := config.DefaultConfig()
	bytes, err := os.ReadFile("../gcgio/testdata/doug_v_emely.json")
	if err != nil {
		t.Fatal(err)
	}
	h := &pb.GameHistory{}
	if err := json.Unmarshal(bytes, h); err != nil {
		t.Fatal(err)
	}
	h.Lexicon = "NWL20"
	h.Events = h.Events[:3]
	ac := DefaultAnalysisConfig()
	ac.SimPlaysEarlyMid, ac.SimPliesEarlyMid, ac.SimStopEarlyMid, ac.SimBestPlayCap = 3, 1, 90, 50
	ac.Threads = 1
	start := func() *siuengine.Engine {
		e, err := siuengine.Start(path, siuengine.Options{DataPath: cfg.GetString(config.ConfigDataPath), Threads: 1})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { e.Close() })
		return e
	}
	return h, New(cfg, ac, "test"), start
}

// A turn whose engine died is tried once more on a fresh one.
func TestAnalyzeGameRestartsTheEngine(t *testing.T) {
	is := is.New(t)
	h, a, start := restartSetup(t)
	dead := start()
	dead.Close()
	a.SetEngine(dead)
	restarts := 0
	a.SetRestart(func() (*siuengine.Engine, error) {
		restarts++
		return start(), nil
	})
	var seen []int
	a.SetProgress(func(done, total, turn int) {
		is.Equal(total, 3)
		seen = append(seen, done)
	})
	res, err := a.AnalyzeGame(context.Background(), h)
	is.NoErr(err)
	is.Equal(len(res.Failed), 0)
	is.Equal(len(res.Turns), 3)
	is.Equal(restarts, 1)
	is.Equal(seen, []int{1, 2, 3})
}

// A turn that fails again is recorded with its position; without a
// restart, at once.
func TestAnalyzeGameRecordsFailedTurns(t *testing.T) {
	is := is.New(t)
	h, a, start := restartSetup(t)
	dead := start()
	dead.Close()
	a.SetEngine(dead)
	a.SetRestart(func() (*siuengine.Engine, error) { return dead, nil })
	res, err := a.AnalyzeGame(context.Background(), h)
	is.NoErr(err)
	is.Equal(len(res.Turns), 0)
	is.Equal(len(res.Failed), 3)
	for _, f := range res.Failed {
		is.True(f.CGP != "")
		is.True(f.Err != nil)
		is.Equal(f.Player, h.Players[h.Events[f.Turn].PlayerIndex].Nickname)
		is.True(f.Rack != "")
	}
	is.Equal(res.Failed[1].Turn, 1)

	_, b, _ := restartSetup(t)
	b.SetEngine(dead)
	res, err = b.AnalyzeGame(context.Background(), h)
	is.NoErr(err)
	is.Equal(len(res.Failed), 3)
}

// A sim's turn reports the sim: its rollouts, time and threads, and each
// play's rollout time and the rollouts at each ply (all of them at ply 1,
// with the bag too full for endgame searches).
func TestAnalyzeGameReportsTheSim(t *testing.T) {
	is := is.New(t)
	h, a, start := restartSetup(t)
	a.SetEngine(start())
	res, err := a.AnalyzeGame(context.Background(), h)
	is.NoErr(err)
	is.Equal(len(res.Turns), 3)
	for _, turn := range res.Turns {
		is.True(turn.SimRollouts > 0)
		is.Equal(turn.SimThreads, 1)
		is.Equal(turn.SimEndgamePlies, 0)
		var sum int64
		for _, p := range turn.TopSimPlays {
			sum += int64(p.Iterations)
			is.True(p.RolloutMs > 0)
			is.Equal(p.EndgameRollouts, 0)
			is.Equal(len(p.PlyStats), 1)
			is.Equal(p.PlyStats[0].Rollouts, p.Iterations)
		}
		is.True(sum <= turn.SimRollouts)
		pt := turn.ToProto()
		is.Equal(pt.SimRollouts, turn.SimRollouts)
		is.Equal(pt.TopSimPlays[0].PlyStats[0].Rollouts, int32(turn.TopSimPlays[0].Iterations))
	}
}
