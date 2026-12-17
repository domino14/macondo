//go:build !js

package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// Saved as a GCG once, the game saves there again without asking where:
// the line saved there, whichever is shown, even promoted; a game loaded,
// or the line deleted, asks again.
func TestSaveGCGAgain(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	file := filepath.Join(t.TempDir(), "game.gcg")
	asked := 0
	defer func(f func(string, string, [2]string) (string, error)) { hostSaveFile = f }(hostSaveFile)
	hostSaveFile = func(string, string, [2]string) (string, error) {
		asked++
		return file, nil
	}
	read := func() string {
		b, err := os.ReadFile(file)
		is.NoErr(err)
		return string(b)
	}

	path, err := s.SaveGCG() // not saved as a GCG yet: ExportGCG asks
	is.NoErr(err)
	is.Equal(path, "")
	path, err = s.ExportGCG()
	is.NoErr(err)
	is.Equal(path, file)
	is.Equal(asked, 1)

	v, err := s.SetNote(0, "WINDY or WIDEN?")
	is.NoErr(err)
	is.Equal(v.SavedAs, file)
	is.Equal(v.SavedLine, 0)
	is.True(s.Unsaved())
	path, err = s.SaveGCG()
	is.NoErr(err)
	is.Equal(path, file)
	is.Equal(asked, 1)
	is.True(!s.Unsaved())
	is.True(strings.Contains(read(), "#note WINDY or WIDEN?\n"))

	// A variation shown: the main line, saved there, is saved again.
	v, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	is.Equal(v.Line, 1)
	_, err = s.SaveGCG()
	is.NoErr(err)
	is.Equal(asked, 1)
	is.True(strings.Contains(read(), " 8D WINDY "))
	is.True(!strings.Contains(read(), " 8G WIND "))
	is.Equal(s.game.Line().ID, 1) // still shown

	// Promoted, the variation takes the main line's ID: the line saved is
	// the old main line still.
	v, err = s.PromoteLine(1)
	is.NoErr(err)
	is.Equal(v.SavedLine, 1)
	_, err = s.SetNote(0, "promoted")
	is.NoErr(err)
	_, err = s.SaveGCG()
	is.NoErr(err)
	is.True(strings.Contains(read(), " 8D WINDY "))
	is.True(!strings.Contains(read(), "#note promoted"))

	// Its line deleted, the game asks again.
	v, err = s.DeleteLine(1)
	is.NoErr(err)
	is.Equal(v.SavedAs, "")
	path, err = s.SaveGCG()
	is.NoErr(err)
	is.Equal(path, "")

	// Saved as another line, then another game loaded: it asks.
	_, err = s.ExportGCG()
	is.NoErr(err)
	is.Equal(asked, 2)
	v, err = s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	is.Equal(v.SavedAs, "")
	path, err = s.SaveGCG()
	is.NoErr(err)
	is.Equal(path, "")
}
