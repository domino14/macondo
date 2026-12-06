package main

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"go.yaml.in/yaml/v3"
)

// The app's settings are kept in gui.yaml, beside Macondo's config.yaml
// (in ~/.config/macondo on Linux): the board's look, the last new game's
// options, how sims, reads, endgame and pre-endgame searches run, and
// who explains a position (the providers' keys are in config.yaml), and
// how the app volunteers. A setting the file doesn't have is the app's
// default. The volunteer's history is a file beside it (volunteer.go).

// Settings are the app's settings. Saved says whether they came from the
// file (false: there is none yet).
type Settings struct {
	Look    *Look            `yaml:"look,omitempty" json:"look"`
	NewGame *NewGameOptions  `yaml:"new-game,omitempty" json:"newGame"`
	Sim     *SimSettings     `yaml:"sim,omitempty" json:"sim"`
	Endgame *EndgameSettings `yaml:"endgame,omitempty" json:"endgame"`
	Infer   *InferSettings   `yaml:"infer,omitempty" json:"infer"`
	Peg     *PegSettings     `yaml:"peg,omitempty" json:"peg"`
	Explain *ExplainSettings `yaml:"explain,omitempty" json:"explain"`
	// Analysis is how the game loaded is analyzed.
	Analysis *AnalysisSettings `yaml:"analysis,omitempty" json:"analysis"`
	// Volunteer is how the app analyzes games for Woogles.
	Volunteer *VolunteerSettings `yaml:"volunteer,omitempty" json:"volunteer"`
	// Batch is how the library's batches are analyzed (their games aside).
	Batch *BatchSettings `yaml:"batch,omitempty" json:"batch"`
	Saved bool           `yaml:"-" json:"saved"`
}

// Look is the board's look: its style (classic or minimal), and the
// classic style's tile and board colors.
type Look struct {
	Style      string `yaml:"style" json:"style"`
	TileColor  string `yaml:"tile-color" json:"tileColor"`
	BoardColor string `yaml:"board-color" json:"boardColor"`
}

// SettingsFileName is the settings file's name, in Macondo's config folder.
const SettingsFileName = "gui.yaml"

// settingsFile is the settings file's path, "" if there's no config folder.
func settingsFile() string {
	dir, err := os.UserConfigDir()
	if err != nil {
		return ""
	}
	return filepath.Join(dir, "macondo", SettingsFileName)
}

// Settings are the settings in the file; none (Saved false) if there's no
// file yet.
func (s *GameService) Settings() (*Settings, error) {
	st := &Settings{}
	if s.settingsPath == "" {
		return st, nil
	}
	b, err := os.ReadFile(s.settingsPath)
	if errors.Is(err, fs.ErrNotExist) {
		return st, nil
	}
	if err != nil {
		return nil, err
	}
	if err := yaml.Unmarshal(b, st); err != nil {
		return nil, fmt.Errorf("%s: %w", s.settingsPath, err)
	}
	st.Saved = true
	return st, nil
}

// SaveSettings writes the settings to the file, whole.
func (s *GameService) SaveSettings(st Settings) error {
	if s.settingsPath == "" {
		return errors.New("no config folder to keep the settings in")
	}
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2) // as config.yaml
	if err := enc.Encode(st); err != nil {
		return err
	}
	if err := enc.Close(); err != nil {
		return err
	}
	b := buf.Bytes()
	if err := os.MkdirAll(filepath.Dir(s.settingsPath), 0o700); err != nil {
		return err
	}
	tmp := s.settingsPath + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.settingsPath)
}
