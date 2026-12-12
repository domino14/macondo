package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gameanalysis"
)

// A game analyzed: followed as it goes, the engine refused to the app's
// searches meanwhile; reported (each player, each turn with its moves'
// tiles and chances) and kept in the store, shown again from it while the
// game is as loaded; an edited game's analysis isn't kept; one player's
// moves alone; an analysis stopped.
func TestAnalyzeGame(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	dir := t.TempDir()
	gcg := filepath.Join(dir, "four.gcg")
	is.NoErr(os.WriteFile(gcg, []byte(fourTurns), 0o600))
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan AnalysisUpdate, 10000)
	leafBag := -1
	quick := func(ac *gameanalysis.AnalysisConfig) {
		ac.SimPlaysEarlyMid, ac.SimPliesEarlyMid, ac.SimStopEarlyMid, ac.SimBestPlayCap = 3, 1, 90, 50
		leafBag = ac.SimLeafBag
	}
	s := &GameService{cfg: cfg, engine: engine, storeDir: dir, tuneAnalysis: quick,
		onAnalysis: func(u AnalysisUpdate) { updates <- u }, onSim: func(SimUpdate) {}}
	until := func(f func(AnalysisUpdate) bool) AnalysisUpdate {
		t.Helper()
		timeout := time.After(2 * time.Minute)
		for {
			select {
			case u := <-updates:
				if f(u) {
					return u
				}
			case <-timeout:
				t.Fatal("no update")
			}
		}
	}
	done := func(u AnalysisUpdate) bool { return !u.Running }

	_, err := s.Load(gcg)
	is.NoErr(err)
	saved, err := s.SavedAnalysis()
	is.NoErr(err)
	is.True(saved == nil)

	u0, err := s.AnalyzeGame(AnalysisSettings{Threads: 1, EndgameLeavesBag: 7})
	is.NoErr(err)
	is.True(u0.Running)
	is.Equal(leafBag, 7) // endgames searched from 7 in the bag, by default
	var u AnalysisUpdate
	_, err = s.Moves(0, 5, false)
	is.Equal(err, errAnalyzing)
	turns := map[int]bool{}
	u = until(func(u AnalysisUpdate) bool {
		turns[u.Progress.Turn] = true
		return done(u)
	})
	is.Equal(u.Error, "")
	is.True(turns[0] && turns[3])
	is.Equal(len(u.Progress.Turns), 4)
	r := u.Report
	is.True(r != nil)
	is.Equal(u.Saved, gcg)
	is.Equal(len(r.Players), 2)
	is.Equal(r.Players[0].Name, "doug")
	is.Equal(r.Players[0].Turns, 2)
	is.Equal(len(r.Turns), 4)
	t0 := r.Turns[0]
	is.Equal(t0.Turn, 0)
	is.Equal(t0.Player, 0)
	is.Equal(t0.Played.Move, "8D WINDY")
	is.Equal(len(t0.Played.Tiles), 5)
	is.True(len(t0.Best.Tiles) > 0)
	is.True(len(t0.Plays) > 0)
	is.True(t0.Win >= 0 && t0.Win <= 100)
	is.True(t0.BestWin >= t0.Win)
	is.Equal(r.Turns[2].Played.Move, "E3 JAVE(LI)N") // through the board's tiles
	_, err = s.Moves(0, 5, false)
	is.NoErr(err) // the engine is the app's again

	// Shown again from the store.
	saved, err = s.SavedAnalysis()
	is.NoErr(err)
	is.True(saved != nil)
	is.Equal(saved.Saved, gcg)
	is.Equal(len(saved.Report.Turns), 4)
	is.Equal(saved.Report.Turns[2].Played.Move, "E3 JAVE(LI)N")
	is.Equal(saved.Report.Players[1].MistakeIndex, r.Players[1].MistakeIndex)

	// One player's moves.
	_, err = s.AnalyzeGame(AnalysisSettings{Player: "1", Threads: 1, EndgameLeavesBag: 7})
	is.NoErr(err)
	u = until(done)
	is.Equal(len(u.Report.Turns), 2)
	is.Equal(u.Report.Turns[0].Player, 1)

	// Edited, the game's analysis isn't kept, nor the old one shown.
	_, err = s.Pass(4, "")
	is.NoErr(err)
	saved, err = s.SavedAnalysis()
	is.NoErr(err)
	is.True(saved == nil)
	_, err = s.AnalyzeGame(AnalysisSettings{Player: "0", Threads: 1, EndgameLeavesBag: 7})
	is.NoErr(err)
	u = until(done)
	is.Equal(u.Saved, "")
	is.True(u.Report != nil)

	// Stopped.
	s.tuneAnalysis = nil
	_, err = s.AnalyzeGame(AnalysisSettings{Threads: 1, EndgameLeavesBag: 7})
	is.NoErr(err)
	s.StopAnalysis()
	u = until(done)
	is.True(u.Stopped)
	is.True(u.Report == nil)
	_, err = s.Moves(0, 5, false)
	is.NoErr(err)
}
