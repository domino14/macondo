package main

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// Engine is the app's one engine process, started when it is first needed.
type Engine struct {
	cfg *config.Config
	// dataProblem is what is wrong with the data (setDataPath), given for
	// a search instead of the engine's error.
	dataProblem string

	mu  sync.Mutex
	eng *siuengine.Engine
	// hashMB is the size of the engine's table for endgame searches (and
	// sims' endgame leaves).
	hashMB int
	// held: a game is being analyzed on it (a Woogles game, volunteer.go,
	// or the game loaded, analysis.go), and nothing else may use it
	// meanwhile; it is the error the app's searches get then.
	held error
	// path is the engine's program and started when it started, for
	// EngineInfo.
	path    string
	started time.Time
}

// The app's searches' errors while the engine analyzes a game.
var (
	errVolunteering = errors.New("the engine is analyzing a game for Woogles: stop volunteering first")
	errAnalyzing    = errors.New("the engine is analyzing the game: stop the game's analysis first")
)

// defaultTableMB is the app's table for endgame searches: the engine
// clears the whole table before each search (on one thread), which for
// the shell's default, a quarter of the machine's memory, takes seconds
// even when the search takes milliseconds. The config's endgame-hash,
// set, is taken instead.
const defaultTableMB = 1024

// tableMB is the table size the app starts the engine with.
func (e *Engine) tableMB() int {
	if mb := e.cfg.GetInt(config.ConfigEndgameHash); mb > 0 {
		hashMB, _ := e.cfg.EndgameHashMB()
		return hashMB
	}
	quarter, _ := e.cfg.EndgameHashMB()
	return min(defaultTableMB, quarter)
}

// setTableMB sizes the engine's table for endgame searches; 0 is the
// app's default.
func (e *Engine) setTableMB(eng *siuengine.Engine, mb int) error {
	if mb <= 0 {
		mb = e.tableMB()
	}
	e.mu.Lock()
	same := e.hashMB == mb
	e.mu.Unlock()
	if same {
		return nil
	}
	if _, err := eng.Command(fmt.Sprintf("setoption name EndgameHash value %d", mb)); err != nil {
		return err
	}
	e.mu.Lock()
	e.hashMB = mb
	e.mu.Unlock()
	return nil
}

// get is the engine, started if it isn't, for a search of the app's.
func (e *Engine) get() (*siuengine.Engine, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.held != nil {
		return nil, e.held
	}
	return e.start()
}

// hold keeps the engine for a game's analysis: until release, get refuses
// the app's searches with why.
func (e *Engine) hold(why error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.held != nil {
		return e.held
	}
	e.held = why
	return nil
}

func (e *Engine) release() {
	e.mu.Lock()
	e.held = nil
	e.mu.Unlock()
}

// getHeld is the engine for the analysis that holds it.
func (e *Engine) getHeld() (*siuengine.Engine, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.start()
}

// restart closes the engine and starts a fresh one (after a search
// failed on it).
func (e *Engine) restart() (*siuengine.Engine, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.eng != nil {
		e.eng.Close()
		e.eng = nil
	}
	return e.start()
}

// start starts the engine if it isn't running; e.mu is held.
func (e *Engine) start() (*siuengine.Engine, error) {
	if e.eng != nil {
		return e.eng, nil
	}
	if e.dataProblem != "" {
		return nil, errors.New(e.dataProblem)
	}
	path := e.cfg.ZigEnginePath()
	if path == "" {
		return nil, errors.New("no engine: put macondo-zig beside the app (make macondo_zig builds it into bin/), or name it with the zig-engine setting (setconfig zig-engine <path> in the shell, or MACONDO_ZIG_ENGINE)")
	}
	hashMB := e.tableMB()
	log.Info().Str("path", path).Int("table-mb", hashMB).Msg("Starting macondo-zig engine")
	eng, err := siuengine.Start(path, siuengine.Options{
		DataPath:      e.cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: e.cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       runtime.NumCPU(),
		HashMB:        hashMB,
		Other:         [][2]string{{"FullRacks", "true"}},
	})
	if err != nil {
		return nil, fmt.Errorf("starting the engine (%s): %w", path, err)
	}
	e.eng = eng
	e.hashMB = hashMB
	e.path = path
	e.started = time.Now()
	return eng, nil
}

func (e *Engine) close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.eng != nil {
		e.eng.Close()
		e.eng = nil
	}
}

// EngineInfo is what the app knows of its engine: whether it is running
// (it starts with the first search), and if so, what it calls itself and
// how the app runs it.
type EngineInfo struct {
	Running bool `json:"running"`
	// Name is the engine's name and version (its `id name`), Author and
	// Protocol its `id author` and `id protocol`, Capabilities the
	// searches it offers.
	Name         string   `json:"name"`
	Author       string   `json:"author"`
	Protocol     string   `json:"protocol"`
	Capabilities []string `json:"capabilities"`
	Path         string   `json:"path"`
	Pid          int      `json:"pid"`
	Threads      int      `json:"threads"`
	// TableMB is the size the engine's endgame table is set to.
	TableMB int `json:"tableMB"`
	// Started is when it started, in Unix milliseconds.
	Started int64 `json:"started"`
	// Busy says why the app's searches can't use it now, if they can't
	// (a game's analysis holds it).
	Busy string `json:"busy"`
	// App is the app's own version.
	App string `json:"app"`
}

func (e *Engine) info() EngineInfo {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := EngineInfo{App: GitVersion}
	if e.eng == nil {
		return out
	}
	out.Running = true
	out.Name, out.Author, out.Protocol = e.eng.Name, e.eng.Author, e.eng.Protocol
	out.Capabilities = e.eng.Capabilities
	out.Path, out.Pid = e.path, e.eng.Pid()
	out.Threads = runtime.NumCPU()
	out.TableMB = e.hashMB
	out.Started = e.started.UnixMilli()
	if e.held != nil {
		out.Busy = e.held.Error()
	}
	return out
}

// DataProblem is what keeps the app from working with its data (it was
// started from inside its zip, say), "" if nothing: shown when it starts.
func (s *GameService) DataProblem() string { return s.engine.dataProblem }

// EngineInfo is what the app knows of its engine, running or not: its
// searches' threads are the app's engine settings'.
func (s *GameService) EngineInfo() EngineInfo {
	out := s.engine.info()
	if t := s.engineSettings().Threads; t > 0 && out.Running {
		out.Threads = t
	}
	return out
}
