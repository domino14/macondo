//go:build !js

package main

import (
	"os"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A sim that compares with no read skips the sim without it where the read
// is sure to find nothing: doug_v_emely opens WINDY, then DONATES (a
// bingo) at turn 4, and emely's phony TIL.. comes off at turn 6.
func TestUnreadable(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	at := func(turns int, st SimSettings) bool {
		g, sess, err := s.at(lookPosition, turns)
		is.NoErr(err)
		return unreadable(g, sess.History().Events[:turns], sess.StartMove(), st)
	}
	is.True(at(0, SimSettings{}))                   // the opening: no move to read
	is.True(!at(1, SimSettings{}))                  // WINDY kept two tiles
	is.True(at(5, SimSettings{}))                   // DONATES kept none
	is.True(at(7, SimSettings{}))                   // the phony came off
	is.True(!at(7, SimSettings{Carry: 0.5}))        // the read before it may be held over
	is.True(at(2, SimSettings{OppRack: "ADEEGIL"})) // their whole rack known
	is.True(!at(2, SimSettings{OppRack: "DEI"}))    // some of it
	is.True(at(s.game.Turns(), SimSettings{}))      // the game's end: the bag is empty
}

// Simming the opening with a read and the comparison sims once, without a
// baseline, and says why there's no read.
func TestSimOpeningNoCompare(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan SimUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(u SimUpdate) { updates <- u }}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	st := simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.MaxTime, st.EndgameLeavesBag = 2, 5, 2, 0
		st.Infer, st.Compare = true, true
	})
	u, err := s.Sim(0, st, nil)
	is.NoErr(err)
	is.True(u.Baseline == nil)
	for u := range updates {
		is.Equal(u.Phase, "")
		if !u.Running {
			is.Equal(u.Error, "")
			is.True(u.Baseline == nil)
			is.True(u.Read == nil)
			is.True(strings.Contains(u.NoRead, "hasn't moved")) // NoRead: the opening
			is.True(len(u.Plays) > 0)
			break
		}
	}
}
