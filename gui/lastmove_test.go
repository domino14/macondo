//go:build !js

package main

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A position the opponent's (WO)E, for 6, led to: its E is the one tile of
// the play new on the board.
const woeCGP = "VIRGA2O3V3/4BARITONES2/2J4D3GO2/2UMMA1I2HAW2/2D1a2AG1ON3/2Y1C3OHO4/4A3PEER3/4BARFI1YE3/4R3K2P3/4EXIT2QUIZ1/4r4WIT1OF/8LOSE1NU/9E1D1EN/13S1/15 AEELLNT/ 379/326 0 -lex NWL23"

// A CGP's last move shows as the last play where the game starts; one
// without its parentheses is put right, and one that doesn't fit is left
// out, each with a note.
func TestLoadLastMove(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load(woeCGP + " -lm J11.(WO)E 6")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	e := [][2]int{{12, 9}}
	is.Equal(v.Positions[0].Last, e)
	is.Equal(v.StartMove, "J11 (WO)E")
	is.Equal(v.LoadNote, "")

	v, err = s.Load(woeCGP + " -lm J11.WOE 6")
	is.NoErr(err)
	is.Equal(v.Positions[0].Last, e)
	is.True(strings.Contains(v.LoadNote, "J11.(WO)E 6"))
	cgp, err := s.CGP(0)
	is.NoErr(err)
	is.True(strings.Contains(cgp, "lm J11.(WO)E 6;"))
	// Put right for good: a snapshot restored has it so.
	snap, err := s.Snapshot()
	is.NoErr(err)
	v, err = (&GameService{cfg: config.DefaultConfig()}).Restore(snap)
	is.NoErr(err)
	is.Equal(v.Positions[0].Last, e)

	v, err = s.Load(woeCGP + " -lm J11.WOE 7")
	is.NoErr(err)
	is.Equal(len(v.Positions[0].Last), 0)
	is.Equal(v.StartMove, "")
	is.True(strings.Contains(v.LoadNote, "left out"))
	cgp, err = s.CGP(0)
	is.NoErr(err)
	is.True(!strings.Contains(cgp, "lm "))

	for lm, read := range map[string]bool{"J11.(WO)E 6": true, "ex.3 0": true, "pass 0": false, "phony.J13.EX 0": false} {
		_, err = s.Load(woeCGP + " -lm " + lm)
		is.NoErr(err)
		g, sess, err := s.at(lookPosition, 0)
		is.NoErr(err)
		is.Equal(!unreadable(g, nil, sess.StartMove(), SimSettings{}), read) // unreadable
	}
}

// within fails the test if f takes longer than a minute.
func within(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { defer close(done); f() }()
	select {
	case <-done:
	case <-time.After(time.Minute):
		t.Fatalf("%s hangs", what)
	}
}

// A search of a position the engine refuses leaves nothing running: the
// next load, and a sim of it, go ahead. And a position from a CGP with a
// last move can be read, on its own and by a sim that compares.
func TestRefusedPosition(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	sims, reads := make(chan SimUpdate, 10000), make(chan InferUpdate, 10000)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(u SimUpdate) { sims <- u }, onInfer: func(u InferUpdate) { reads <- u }}
	_, err := s.Load(woeCGP + " -lm J11.(WO)E 6")
	is.NoErr(err)
	st := simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.MaxTime, st.EndgameLeavesBag = 2, 3, 2, 0
		st.Infer, st.InferBudget, st.Compare = true, 50, true
	})
	ist := *DefaultSettings().Infer
	ist.Budget = 50

	// Loading leaves a last move like this out: put it in all the same.
	h := s.game.History()
	good := h.StartingCgp
	h.StartingCgp = strings.Replace(good, "(WO)", "WO", 1)
	for _, compare := range []bool{false, true} {
		bad := st
		bad.Infer, bad.Compare = compare, compare
		if _, err = s.Sim(0, bad, nil); err == nil && !compare {
			t.Fatal("the engine took a bad last move")
		}
		within(t, "StopSim", s.StopSim)
	}
	_, err = s.Infer(0, ist)
	is.True(err != nil)
	is.True(!s.reading())
	is.True(!s.simming())
	within(t, "a load after a refused sim", func() { _, err = s.Load(woeCGP + " -lm J11.(WO)E 6") })
	is.NoErr(err)

	u, err := s.Infer(0, ist)
	is.NoErr(err)
	is.Equal(u.Of, "J11 (WO)E")
	is.Equal(u.By, "Player 2")
	for u := range reads {
		if !u.Running {
			is.Equal(u.Error, "")
			is.Equal(u.Read.Kept, 6)
			break
		}
	}
	for len(sims) > 0 {
		<-sims
	}
	su, err := s.Sim(0, st, nil)
	is.NoErr(err)
	is.True(su.Baseline != nil)
	for u := range sims {
		if u.ID == su.ID && !u.Running {
			is.Equal(u.Error, "")
			is.True(u.Read != nil)
			is.Equal(u.Read.Kept, 6)
			break
		}
	}

	// What the sim read, from the engine's results of it.
	r, err := s.SimRead()
	is.NoErr(err)
	is.Equal(r.ID, su.ID)
	is.Equal(r.Read.Kept, 6)
	is.Equal(len(r.Top), min(r.Read.Leaves, inferShown))
	is.Equal(r.Top[0].Rank, 1)
	is.True(len(r.Tiles) > 0)
	is.True(r.Pairs != nil)
	ranks, err := s.SimReadRanks("E", 5, "")
	is.NoErr(err)
	is.True(len(ranks.Leaves) > 0 && ranks.Matched > 0)
	look, err := s.SimReadLeave(r.Top[0].Leave)
	is.NoErr(err)
	is.Equal(look[0].Rank, 1)

	// A sim without a read has none.
	st.Infer, st.Compare = false, false
	su, err = s.Sim(0, st, nil)
	is.NoErr(err)
	for u := range sims {
		if u.ID == su.ID && !u.Running {
			break
		}
	}
	_, err = s.SimRead()
	is.Equal(err, errNoSimRead)
}
