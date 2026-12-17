package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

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

// A page that doesn't say it's asking whether to quit (its web process
// gone) can't ask: the app quits, keeping the game; the next start reopens
// it as it was, its changes still not saved, once. A page that says it's
// asking holds the quit.
func TestQuitWithoutPage(t *testing.T) {
	is := is.New(t)
	defer func(w time.Duration) { quitAnswerWait = w }(quitAnswerWait)
	quitAnswerWait = 50 * time.Millisecond
	settings := filepath.Join(t.TempDir(), SettingsFileName)
	s := &GameService{cfg: config.DefaultConfig(), settingsPath: settings}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	_, err := s.SetNote(0, "WINDY or WIDEN?")
	is.NoErr(err)

	// Asked, and the page asks: the app stays, and keeps nothing.
	is.True(s.holdQuit())
	s.QuitAsked()
	time.Sleep(4 * quitAnswerWait)
	is.True(!s.quitting.Load())
	_, err = os.Stat(s.reopenPath())
	is.True(os.IsNotExist(err))

	// Asked, and no answer: it quits, the game kept.
	is.True(s.holdQuit())
	time.Sleep(4 * quitAnswerWait)
	is.True(s.quitting.Load())
	_, err = os.Stat(s.reopenPath())
	is.NoErr(err)

	next := &GameService{cfg: config.DefaultConfig(), settingsPath: settings}
	v, err := next.Reopen()
	is.NoErr(err)
	is.True(v != nil)
	is.True(v.Copy != "")
	is.Equal(v.Turns[0].Note, "WINDY or WIDEN?")
	is.True(next.Unsaved())
	_, err = os.Stat(next.reopenPath())
	is.True(os.IsNotExist(err))
	v, err = (&GameService{cfg: config.DefaultConfig(), settingsPath: settings}).Reopen()
	is.NoErr(err)
	is.True(v == nil) // once
}
