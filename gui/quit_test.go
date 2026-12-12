package main

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A game loaded or started has nothing to save; an edit (a note, a move)
// does, and quitting then asks first, until the user says to quit anyway.
func TestUnsavedHoldsQuit(t *testing.T) {
	is := is.New(t)
	asked := 0
	s := &GameService{cfg: config.DefaultConfig(), onQuit: func() { asked++ }}
	is.True(!s.Unsaved()) // no game
	is.True(!s.holdQuit())
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.True(!s.Unsaved())
	is.True(!s.holdQuit())
	is.Equal(asked, 0)

	_, err := s.SetNote(0, "WINDY or WIDEN?")
	is.NoErr(err)
	is.True(s.Unsaved())
	is.True(s.holdQuit())
	is.Equal(asked, 1)
	_, err = s.SetNote(0, "") // back as it was
	is.NoErr(err)
	is.True(!s.Unsaved())

	_, err = s.New(NewGameOptions{Players: []string{"A", "B"}, Lexicon: "NWL23", Challenge: "double"})
	is.NoErr(err)
	is.True(!s.Unsaved())
	_, err = s.Play(0, "AEINRST", "8D", "RETAINS")
	is.NoErr(err)
	is.True(s.Unsaved())
	is.True(s.holdQuit())
	is.Equal(asked, 2)

	s.Quit() // without saving: no more asking
	is.True(!s.holdQuit())
	is.Equal(asked, 2)
}
