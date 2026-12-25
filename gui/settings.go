package main

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"

	"go.yaml.in/yaml/v3"
)

// The app's settings are kept in gui.yaml, beside Macondo's config.yaml
// (in ~/.config/macondo on Linux): the board's look, the last new game's
// options, how sims, reads, endgame and pre-endgame searches run, and
// who explains a position (the providers' keys are in config.yaml), and
// how the app volunteers. A setting the file doesn't have is the app's
// default (DefaultSettings, defaults.go). The volunteer's history is a
// file beside it (volunteer.go).

// Settings are the app's settings. Saved says whether they came from the
// file (false: there is none yet).
type Settings struct {
	Look    *Look           `yaml:"look,omitempty" json:"look"`
	NewGame *NewGameOptions `yaml:"new-game,omitempty" json:"newGame"`
	// Play is the last game started against the computer.
	Play    *PlaySettings    `yaml:"play,omitempty" json:"play"`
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
	// Engine is how the engine runs every search; Nets the value nets.
	Engine *EngineSettings `yaml:"engine,omitempty" json:"engine"`
	Nets   *NetSettings    `yaml:"nets,omitempty" json:"nets"`
	// AutoMoves lists each position's moves as it's gone to, without
	// Generate moves.
	AutoMoves bool `yaml:"auto-moves,omitempty" json:"autoMoves"`
	// NotesSeen is the release whose notes (what changed in it, and in
	// the releases since the one before) were last shown or put away: the
	// app offers them again only once it runs a newer release.
	NotesSeen string `yaml:"notes-seen,omitempty" json:"notesSeen"`
	Saved     bool   `yaml:"-" json:"saved"`
}

// PlaySettings are what a game against the computer is started with: the
// player's name, who goes first (me, bot or random), the lexicon ("": the
// new game's), the challenge rule, the computer's level, seconds a move
// and hints, and the clock's minutes (BotPlayer).
type PlaySettings struct {
	Name      string `yaml:"name" json:"name"`
	First     string `yaml:"first" json:"first"`
	Lexicon   string `yaml:"lexicon,omitempty" json:"lexicon"`
	Challenge string `yaml:"challenge" json:"challenge"`
	Level     string `yaml:"level" json:"level"`
	Seconds   int    `yaml:"seconds" json:"seconds"`
	Minutes   int    `yaml:"minutes,omitempty" json:"minutes"`
	Hints     bool   `yaml:"hints,omitempty" json:"hints"`
}

// EngineSettings are how the engine runs every search of the app's (a
// sim, a read, an endgame, a pre-endgame, a game's analysis, a batch;
// volunteering has its own threads): on how many threads (0: every
// core), and the memory of the tables endgame searches keep, in MB (0:
// the app's default for each): a sim's endgames (by the machine's
// memory), an endgame's, a pre-endgame's.
type EngineSettings struct {
	Threads        int `yaml:"threads" json:"threads"`
	SimTableMB     int `yaml:"sim-table-mb,omitempty" json:"simTableMB"`
	EndgameTableMB int `yaml:"endgame-table-mb,omitempty" json:"endgameTableMB"`
	PegTableMB     int `yaml:"peg-table-mb,omitempty" json:"pegTableMB"`
}

// Look is the app's look: the board's style (lagoon, studio or woogles;
// older files say minimal, classic or flat, which the app reads), the
// studio style's tile and board colors, the color mode (dark, light, or
// system: the computer's), the unseen tiles' order (alphabetical, or
// vowels: the vowels, then the consonants; "" is alphabetical), and
// whether the bonus squares' labels are hidden (the Woogles style shows
// a square's on hover).
type Look struct {
	Style      string `yaml:"style" json:"style"`
	TileColor  string `yaml:"tile-color" json:"tileColor"`
	BoardColor string `yaml:"board-color" json:"boardColor"`
	Mode       string `yaml:"mode,omitempty" json:"mode"`
	Pool       string `yaml:"pool,omitempty" json:"pool"`
	HideLabels bool   `yaml:"hide-labels,omitempty" json:"hideLabels"`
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

// Settings are the settings in the file, over the defaults; the defaults
// alone (Saved false) if there's no file yet.
func (s *GameService) Settings() (*Settings, error) {
	// The file read over the defaults: what it doesn't say, they do.
	d := DefaultSettings()
	st := &d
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
	if err := replaceFile(s.settingsPath, b, 0o600); err != nil {
		return err
	}
	s.keepAppSettings(&st)
	return nil
}

// appSettings are the settings the app's searches read themselves (the
// rest come with each search): the engine's and the value nets', read
// from the file once, then kept as saved.
type appSettings struct {
	mu     sync.Mutex
	loaded bool
	engine EngineSettings
	nets   NetSettings
	// netsSaved: the file has the nets' settings (else they are the
	// configuration's).
	netsSaved bool
}

// keepAppSettings keeps the engine's and the nets' settings of st.
func (s *GameService) keepAppSettings(st *Settings) {
	a := &s.appSt
	a.mu.Lock()
	defer a.mu.Unlock()
	a.loaded = true
	a.engine, a.nets = EngineSettings{}, NetSettings{}
	if st.Engine != nil {
		a.engine = *st.Engine
	}
	a.netsSaved = st.Nets != nil
	if st.Nets != nil {
		a.nets = *st.Nets
	}
}

// load reads them from the file the first time.
func (s *GameService) loadAppSettings() {
	s.appSt.mu.Lock()
	loaded := s.appSt.loaded
	s.appSt.mu.Unlock()
	if loaded {
		return
	}
	st, err := s.Settings()
	if err != nil {
		st = &Settings{}
	}
	s.keepAppSettings(st)
}

// engineSettings are how the engine runs the app's searches.
func (s *GameService) engineSettings() EngineSettings {
	s.loadAppSettings()
	s.appSt.mu.Lock()
	defer s.appSt.mu.Unlock()
	return s.appSt.engine
}

// own is a search's own setting (a test's) if it has one, else the app's.
func own(v, app int) int {
	if v > 0 {
		return v
	}
	return app
}

// netSettings are the value nets'.
func (s *GameService) netSettings() NetSettings {
	s.loadAppSettings()
	s.appSt.mu.Lock()
	defer s.appSt.mu.Unlock()
	return s.appSt.nets
}
