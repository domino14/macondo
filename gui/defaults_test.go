package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// Settings as the defaults have them, but for what f changes.
func simWith(f func(*SimSettings)) SimSettings {
	st := *DefaultSettings().Sim
	f(&st)
	return st
}

func egWith(f func(*EndgameSettings)) EndgameSettings {
	st := *DefaultSettings().Endgame
	f(&st)
	return st
}

func inferWith(f func(*InferSettings)) InferSettings {
	st := *DefaultSettings().Infer
	f(&st)
	return st
}

func pegWith(f func(*PegSettings)) PegSettings {
	st := *DefaultSettings().Peg
	f(&st)
	return st
}

// The settings are the file's over the defaults: what it doesn't say is
// the default, and a 0 it says is 0.
func TestSettingsOverDefaults(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "gui.yaml")
	s := &GameService{cfg: config.DefaultConfig(), settingsPath: path}
	st, err := s.Settings()
	is.NoErr(err)
	is.True(!st.Saved)
	is.Equal(*st.Sim, *DefaultSettings().Sim)
	is.Equal(*st.Peg, *DefaultSettings().Peg)

	is.NoErr(os.WriteFile(path, []byte("sim:\n  candidates: 20\n  endgame-leaves-bag: 0\npeg:\n  early-cutoff: false\n"), 0o600))
	st, err = s.Settings()
	is.NoErr(err)
	is.True(st.Saved)
	is.Equal(st.Sim.Candidates, 20)
	is.Equal(st.Sim.EndgameLeavesBag, 0)
	is.Equal(st.Sim.Plies, DefaultSettings().Sim.Plies)
	is.Equal(st.Sim.InferBudget, 1000)
	is.True(!st.Peg.Cutoff)
	is.Equal(st.Peg.MaxTilesLeft, 1)
	is.Equal(*st.Infer, *DefaultSettings().Infer)
}
