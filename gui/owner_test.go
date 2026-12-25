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
// looked at; it marks the views it's shown, counts its claims and
// releases, and is done with its game once it has two moves (or never,
// with done nil).
type fakeOwner struct {
	edits    []gameEdit
	looks    []gameLook
	claims   int
	releases int
	refuse   error // claimed's answer
	done     func(*session.Session) bool
}

func (f *fakeOwner) claimed(sess *session.Session) error {
	if f.refuse != nil {
		return f.refuse
	}
	f.claims++
	return nil
}

func (f *fakeOwner) over(sess *session.Session) bool { return f.done != nil && f.done(sess) }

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
	is.Equal(o.edits, []gameEdit{{kind: editMove, turn: 0, player: -1}})

	// Every other kind of edit is asked about by kind, and refused.
	for _, c := range []struct {
		want gameEdit
		f    func() (*GameView, error)
	}{
		{gameEdit{kind: editRack, turn: 1, player: 1, rack: "AEINRST"}, func() (*GameView, error) { return s.SetRack(1, 1, "AEINRST") }},
		{gameEdit{kind: editRule, turn: -1, player: -1}, func() (*GameView, error) { return s.SetChallengeRule("double") }},
		{gameEdit{kind: editChallenge, turn: 1, player: -1}, func() (*GameView, error) { return s.Challenge(1, nil, false) }},
		{gameEdit{kind: editScores, turn: -1, player: 0}, func() (*GameView, error) { return s.SetTimePenalty(0, 10) }},
		{gameEdit{kind: editScores, turn: -1, player: -1}, func() (*GameView, error) { return s.FixScores() }},
		{gameEdit{kind: editNote, turn: 0, player: -1}, func() (*GameView, error) { return s.SetNote(0, "hm") }},
		{gameEdit{kind: editNote, turn: -1, player: -1}, func() (*GameView, error) { return s.SetPlayers([]string{"A", "B"}) }},
		{gameEdit{kind: editLine, turn: -1, player: -1}, func() (*GameView, error) { return s.SwitchLine(0) }},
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
	for k := editMove; k <= editViewer; k++ {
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

// An owner expected (expectOwner) has the next game started, from its
// first view; another game opened first takes it back.
func TestOwnerExpected(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	opts := NewGameOptions{Lexicon: "NWL23", Variant: "classic", Challenge: "void"}
	if _, err := s.New(opts); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	o := &fakeOwner{}
	s.expectOwner(o)
	v, err := s.New(opts)
	is.NoErr(err)
	is.Equal(v.Mode, "fake")
	is.Equal(o.claims, 1)

	// Taken back, by the owner or another game opened.
	o2 := &fakeOwner{}
	s.expectOwner(o2)
	s.cancelOwner(o2)
	v, err = s.New(opts)
	is.NoErr(err)
	is.Equal(v.Mode, "")
	is.Equal(o.releases, 1)
	snap, err := s.Snapshot()
	is.NoErr(err)
	s.expectOwner(o2)
	_, err = s.restore(snap, true)
	is.NoErr(err)
	v, err = s.New(opts)
	is.NoErr(err)
	is.Equal(v.Mode, "")
	is.Equal(o2.claims, 0)

	// An owner that won't have the game: it's started all the same.
	s.expectOwner(&fakeOwner{refuse: errFakeEdit})
	_, err = s.New(opts)
	is.Equal(err, errFakeEdit)
	is.True(s.owner == nil && s.game != nil)
}

// An owner done with its game after a change lets it go.
func TestOwnerOver(t *testing.T) {
	is := is.New(t)
	s, o := newOwnedGame(t)
	o.done = func(sess *session.Session) bool { return sess.Turns() >= 2 }
	_, err := s.Pass(0, "")
	is.NoErr(err)
	is.True(s.owner == o)
	v, err := s.editBy(o, func(g *session.Session) error { return g.Pass(1, "") })
	is.NoErr(err)
	is.True(s.owner == nil)
	is.Equal(o.releases, 1)
	is.Equal(v.Mode, "") // shown as an analysis game from then
}

// The owner decides who the game may be shown to.
func TestOwnerViewer(t *testing.T) {
	is := is.New(t)
	s, o := newOwnedGame(t)
	_, err := s.SetViewer(0)
	is.Equal(err, errFakeEdit)
	is.Equal(o.edits[len(o.edits)-1], gameEdit{kind: editViewer, turn: -1, player: 0})
}
