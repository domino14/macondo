package main

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// keepGamesInMemory turns on keeping games as the browser does, in a map,
// for this test.
func keepGamesInMemory(t *testing.T) map[string]string {
	kept := map[string]string{}
	old := [4]any{keepsGames, hostSavedGames, hostKeepGame, hostForgetGame}
	keepsGames = true
	hostSavedGames = func() ([]string, error) {
		var out []string
		for _, r := range kept {
			out = append(out, r)
		}
		return out, nil
	}
	hostKeepGame = func(id, record string) error { kept[id] = record; return nil }
	hostForgetGame = func(id string) error { delete(kept, id); return nil }
	t.Cleanup(func() {
		keepsGames = old[0].(bool)
		hostSavedGames = old[1].(func() ([]string, error))
		hostKeepGame = old[2].(func(string, string) error)
		hostForgetGame = old[3].(func(string) error)
	})
	return kept
}

// A game saved in the browser: listed; saved again, over itself; reopened
// in place of another, with its lines; it's saved as it was (Unsaved
// false) until it changes; deleted, the open game it was is unsaved.
func TestSavedGames(t *testing.T) {
	is := is.New(t)
	kept := keepGamesInMemory(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	_, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	is.True(s.Unsaved())

	id, err := s.KeepGame()
	is.NoErr(err)
	is.True(!s.Unsaved())
	is.Equal(len(kept), 1)
	games, err := s.SavedGames()
	is.NoErr(err)
	is.Equal(len(games), 1)
	is.Equal(games[0].ID, id)
	is.Equal(games[0].Lines, 2)
	is.Equal(games[0].Players[0], v.Players[0])

	// Saved again: over itself.
	_, err = s.Play(0, "", "8F", "WIND")
	is.NoErr(err)
	is.True(s.Unsaved())
	again, err := s.KeepGame()
	is.NoErr(err)
	is.Equal(again, id)
	is.Equal(len(kept), 1)

	// Another game, then the saved one reopened in its place.
	_, err = s.Load("../gcgio/testdata/vs_frentz.gcg")
	is.NoErr(err)
	r, err := s.OpenSavedGame(id)
	is.NoErr(err)
	is.Equal(len(r.Lines), 3) // the game and the two lines played from its start
	is.Equal(r.Players, v.Players)
	is.True(!s.Unsaved())
	// Loaded by its source name, as the load box and the Library do.
	r, err = s.Load("saved:" + id)
	is.NoErr(err)
	is.Equal(len(r.Lines), 3)
	// A game loaded is a new one to save.
	_, err = s.Load("../gcgio/testdata/vs_frentz.gcg")
	is.NoErr(err)
	other, err := s.KeepGame()
	is.NoErr(err)
	is.True(other != id)
	is.Equal(len(kept), 2)

	// The saved game reopened, then deleted: unsaved.
	_, err = s.OpenSavedGame(id)
	is.NoErr(err)
	is.NoErr(s.DeleteSavedGame(id))
	is.True(s.Unsaved())
	_, err = s.OpenSavedGame(id)
	is.True(err != nil && strings.Contains(err.Error(), "isn't saved"))

	// The desktop app keeps none.
	keepsGames = false
	_, err = s.KeepGame()
	is.True(err != nil)
	games, err = s.SavedGames()
	is.NoErr(err)
	is.Equal(len(games), 0)
}
