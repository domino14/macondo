package main

import (
	"errors"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/session"
)

var (
	errFakeEdit = errors.New("fake owner: no such edit")
	errFakeLook = errors.New("fake owner: no such look")
)

// fakeOwner lets only moves be made, and only the moves of a position be
// looked at; it marks the views it's shown and counts its releases.
type fakeOwner struct {
	edits    []gameEdit
	looks    []gameLook
	releases int
}

func (f *fakeOwner) show(sess *session.Session, v *GameView) { v.Source, v.Mode = "owned", "fake" }

func (f *fakeOwner) look(sess *session.Session, r gameLook, g *game.Game) error {
	f.looks = append(f.looks, r)
	if r.kind != lookMoves {
		return errFakeLook
	}
	if g == nil {
		return errors.New("a look at a position without it")
	}
	return nil
}

func (f *fakeOwner) edit(sess *session.Session, e gameEdit) error {
	f.edits = append(f.edits, e)
	if e.kind != editMove {
		return errFakeEdit
	}
	return nil
}

func (f *fakeOwner) released() { f.releases++ }

func newOwnedGame(t *testing.T) (*GameService, *fakeOwner) {
	t.Helper()
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.New(NewGameOptions{Players: []string{"Amaranta", "Rebeca"}, Lexicon: "NWL23", Variant: "classic", Challenge: "void"}); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	o := &fakeOwner{}
	s.mu.Lock()
	err := s.own(o)
	s.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	return s, o
}

func TestOwnerEdits(t *testing.T) {
	is := is.New(t)
	s, o := newOwnedGame(t)

	// A move: let through, and the view is the owner's.
	v, err := s.Pass(0, "")
	is.NoErr(err)
	is.Equal(v.Source, "owned")
	is.Equal(v.Mode, "fake")
	is.Equal(len(v.Turns), 1)
	is.Equal(o.edits, []gameEdit{{editMove, 0, -1}})

	// Every other kind of edit is asked about by kind, and refused.
	for _, c := range []struct {
		want gameEdit
		f    func() (*GameView, error)
	}{
		{gameEdit{editRack, 1, 1}, func() (*GameView, error) { return s.SetRack(1, 1, "AEINRST") }},
		{gameEdit{editRule, -1, -1}, func() (*GameView, error) { return s.SetChallengeRule("double") }},
		{gameEdit{editChallenge, 1, -1}, func() (*GameView, error) { return s.Challenge(1, nil, false) }},
		{gameEdit{editScores, -1, 0}, func() (*GameView, error) { return s.SetTimePenalty(0, 10) }},
		{gameEdit{editScores, -1, -1}, func() (*GameView, error) { return s.FixScores() }},
		{gameEdit{editNote, 0, -1}, func() (*GameView, error) { return s.SetNote(0, "hm") }},
		{gameEdit{editNote, -1, -1}, func() (*GameView, error) { return s.SetPlayers([]string{"A", "B"}) }},
		{gameEdit{editLine, -1, -1}, func() (*GameView, error) { return s.SwitchLine(0) }},
	} {
		_, err := c.f()
		is.Equal(err, errFakeEdit)
		is.Equal(o.edits[len(o.edits)-1], c.want)
	}
	is.Equal(len(s.game.History().Events), 1) // none of them made

	// The owner's own edits are made without asking it.
	n := len(o.edits)
	_, err = s.editBy(o, func(g *session.Session) error { return g.Pass(1, "") })
	is.NoErr(err)
	is.Equal(len(o.edits), n)
	is.Equal(len(s.game.History().Events), 2)
}

func TestOwnerLooks(t *testing.T) {
	is := is.New(t)
	s, o := newOwnedGame(t)

	_, _, err := s.at(lookMoves, 0)
	is.NoErr(err)
	_, _, err = s.at(lookSim, 0)
	is.Equal(err, errFakeLook)
	_, err = s.CGP(0)
	is.Equal(err, errFakeLook)
	_, err = s.GCG()
	is.Equal(err, errFakeLook)
	// Saving the game writes its record too.
	_, err = s.ExportGCG()
	is.Equal(err, errFakeLook)
	_, err = s.SaveGCG()
	is.Equal(err, errFakeLook)
	_, err = s.AnalyzeGame(AnalysisSettings{})
	is.Equal(err, errFakeLook)
	is.Equal(o.looks, []gameLook{{lookMoves, 0}, {lookSim, 0}, {lookPosition, 0}, {lookRecord, -1}, {lookRecord, -1}, {lookRecord, -1}, {lookAnalysis, -1}})
}

func TestOwnerReleased(t *testing.T) {
	is := is.New(t)

	// Let go: the game is an analysis game again.
	s, o := newOwnedGame(t)
	s.disown(&fakeOwner{}) // not its owner: nothing happens
	is.Equal(o.releases, 0)
	s.disown(o)
	is.Equal(o.releases, 1)
	_, err := s.SetPlayers([]string{"A", "B"})
	is.NoErr(err)
	_, err = s.editBy(o, func(g *session.Session) error { return g.Pass(0, "") })
	is.Equal(err, errNotOwner)

	// Replaced by another game: no longer the owner's.
	s, o = newOwnedGame(t)
	_, err = s.New(NewGameOptions{Lexicon: "NWL23", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	is.Equal(o.releases, 1)
	v, err := s.SetPlayers([]string{"A", "B"})
	is.NoErr(err)
	is.True(v.Source != "owned")
	is.Equal(v.Mode, "") // analysis
	_, err = s.editBy(o, func(g *session.Session) error { return g.Pass(0, "") })
	is.Equal(err, errNotOwner)

	// Replaced by a snapshot (a saved game reopened).
	s, o = newOwnedGame(t)
	snap, err := s.Snapshot()
	is.NoErr(err)
	_, err = s.restore(snap, true)
	is.NoErr(err)
	is.Equal(o.releases, 1)
	is.True(s.owner == nil)
}

// Each kind of edit and look has its name, as Limits gives them.
func TestKindNames(t *testing.T) {
	for k := editMove; k <= editLine; k++ {
		if k.String() == "" {
			t.Errorf("edit kind %d has no name", k)
		}
	}
	for k := lookMoves; k <= lookAnalysis; k++ {
		if k.String() == "" {
			t.Errorf("look kind %d has no name", k)
		}
	}
}
