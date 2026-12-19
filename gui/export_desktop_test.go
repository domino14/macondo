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

// copyGCG is a copy of a test game, for a test to save over.
func copyGCG(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "opened.gcg")
	if err := os.WriteFile(file, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return file
}

// A GCG opened saves to its own file without asking where (#752), also
// after the app quit and reopened the game.
func TestSaveGCGOpened(t *testing.T) {
	is := is.New(t)
	file := copyGCG(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load(file)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(v.SavedAs, file)
	is.Equal(v.SavedLine, 0)
	_, err = s.SetNote(0, "WINDY or WIDEN?")
	is.NoErr(err)
	path, err := s.SaveGCG()
	is.NoErr(err)
	is.Equal(path, file)
	is.True(!s.Unsaved())
	b, err := os.ReadFile(file)
	is.NoErr(err)
	is.True(strings.Contains(string(b), "#note WINDY or WIDEN?\n"))
	_, err = os.Stat(file + ".tmp")
	is.True(os.IsNotExist(err))

	// A variation shown: the line opened is the one saved, reopened too.
	_, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	snap, err := s.Snapshot()
	is.NoErr(err)
	next := &GameService{cfg: config.DefaultConfig()}
	v, err = next.Restore(snap)
	is.NoErr(err)
	is.Equal(v.SavedAs, file)
	is.Equal(v.SavedLine, 0)
	_, err = next.SaveGCG()
	is.NoErr(err)
	b, err = os.ReadFile(file)
	is.NoErr(err)
	is.True(strings.Contains(string(b), " 8D WINDY "))
	is.True(!strings.Contains(string(b), " 8G WIND "))
}

// Only a GCG file on disk is one to save to.
func TestOpenedGCG(t *testing.T) {
	is := is.New(t)
	file := filepath.Join(t.TempDir(), "game.GCG")
	is.Equal(openedGCG(file), file)
	for _, source := range []string{
		"", "woog:abc", "xt:123", "example:opening", "https://example.com/game.gcg",
		filepath.Join(t.TempDir(), "position.cgp"),
	} {
		is.Equal(openedGCG(source), "")
	}
}

// A game's GCG file, opened or saved as, is saved to without asking where:
// the line kept there, whichever is shown, even promoted; the line
// deleted, or a new game, asks.
func TestSaveGCGAgain(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	opened := copyGCG(t)
	if _, err := s.Load(opened); err != nil {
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

	path, err := s.ExportGCG() // Save as: another file than the one opened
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

	// Saved as another line, then another game loaded: that one's file;
	// a new game has none.
	_, err = s.ExportGCG()
	is.NoErr(err)
	is.Equal(asked, 2)
	v, err = s.Load(opened)
	is.NoErr(err)
	is.Equal(v.SavedAs, opened)
	v, err = s.New(NewGameOptions{Players: []string{"a", "b"}, Lexicon: v.Lexicon, Variant: "classic", Challenge: "double"})
	is.NoErr(err)
	is.Equal(v.SavedAs, "")
	path, err = s.SaveGCG()
	is.NoErr(err)
	is.Equal(path, "")
}
