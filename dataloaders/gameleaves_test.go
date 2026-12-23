package dataloaders

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	wglconfig "github.com/domino14/word-golib/config"

	"github.com/domino14/macondo/lexicon"
)

// The leaves for a lexicon's games: fetched, tried again after a failure,
// a relative's only where the lexicon has none published, and what the
// engine finds said at each step.
func TestGameLeaves(t *testing.T) {
	is := is.New(t)
	defer func(orig func(string, *wglconfig.Config) error) { fetchLeaves = orig }(fetchLeaves)

	cfg := &wglconfig.Config{DataPath: t.TempDir()}
	dir := LexiconDataPath(cfg)
	is.NoErr(os.MkdirAll(dir, 0o755))

	published := map[string]bool{"CSW24.klv2": true, "CSW21.klv2": true, "super-CSW24.klv2": true}
	offline := errors.New("network down")
	down := true
	var asked []string
	fetchLeaves = func(name string, cfg *wglconfig.Config) error {
		asked = append(asked, name)
		if down {
			return offline
		}
		if !published[name] {
			return ErrNotPublished
		}
		return os.WriteFile(filepath.Join(LexiconDataPath(cfg), name), []byte(name), 0o644)
	}

	// Not downloaded: none, and said to be missing.
	is.True(errors.Is(EnsureGameLeaves(cfg, "CSW24", false), offline))
	is.Equal(GameLeavesOnDisk(cfg, "CSW24", false), GameLeaves{Own: "CSW24", Missing: "CSW24"})

	// Tried again, had.
	down = false
	is.NoErr(EnsureGameLeaves(cfg, "CSW24", false))
	is.Equal(GameLeavesOnDisk(cfg, "CSW24", false), GameLeaves{Own: "CSW24", Using: "CSW24"})

	// Its own are published but can't be had: the engine borrows CSW24's,
	// and its own are missing.
	down = true
	is.True(errors.Is(EnsureGameLeaves(cfg, "CSW21", false), offline))
	is.Equal(GameLeavesOnDisk(cfg, "CSW21", false), GameLeaves{Own: "CSW21", Using: "CSW24", Missing: "CSW21"})
	down = false
	is.NoErr(EnsureGameLeaves(cfg, "CSW21", false))
	is.Equal(GameLeavesOnDisk(cfg, "CSW21", false).Using, "CSW21")

	// None of its own published: a relative's, nothing missing, and the
	// site is asked for its own only once.
	is.NoErr(EnsureGameLeaves(cfg, "CSW12", false))
	is.Equal(GameLeavesOnDisk(cfg, "CSW12", false), GameLeaves{Own: "CSW12", Using: "CSW24"})
	asked = nil
	is.NoErr(EnsureGameLeaves(cfg, "CSW12", false))
	is.Equal(asked, []string{"CSW24.klv2"})

	// The 21x21 board's are others.
	is.Equal(GameLeavesOnDisk(cfg, "CSW24", true), GameLeaves{Own: "super-CSW24", Missing: "super-CSW24"})
	is.NoErr(EnsureGameLeaves(cfg, "CSW24", true))
	is.Equal(GameLeavesOnDisk(cfg, "CSW24", true).Using, "super-CSW24")

	// A lexicon made here from a word list: its name isn't sent.
	is.NoErr(os.WriteFile(filepath.Join(dir, "MINE"+lexicon.UserMarkerSuffix), []byte("{}"), 0o644))
	asked = nil
	is.True(errors.Is(EnsureGameLeaves(cfg, "MINE", false), ErrNotPublished))
	is.Equal(len(asked), 0)
	is.Equal(GameLeavesOnDisk(cfg, "MINE", false), GameLeaves{Own: "MINE"})

	// The legacy strategy folder's, as the engine finds them.
	legacy := filepath.Join(StrategyParamsPath(cfg), "default")
	is.NoErr(os.MkdirAll(legacy, 0o755))
	is.NoErr(os.WriteFile(filepath.Join(legacy, "leaves.klv2"), []byte("old"), 0o644))
	is.Equal(GameLeavesOnDisk(cfg, "MINE", false).Using, filepath.Join("default", "leaves"))
}
