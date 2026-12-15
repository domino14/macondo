package main

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// Engine is the app's one engine process, started when it is first needed.
type Engine struct {
	cfg *config.Config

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
var defaultTableMB = 1024

// defaultSimTableMB is the table a sim's endgames share by default; 0 is
// by the machine's memory (config.SimTableMB). The browser sets it: a page
// can't see the machine's memory, and a phone's is small.
var defaultSimTableMB = 0

func simTableMB() int {
	if defaultSimTableMB > 0 {
		return defaultSimTableMB
	}
	return config.SimTableMB()
}

// tableMB is the table size the app starts the engine with.
func (e *Engine) tableMB() int {
	if mb := e.cfg.GetInt(config.ConfigEndgameHash); mb > 0 {
		hashMB, _ := e.cfg.EndgameHashMB()
		return hashMB
	}
	// In a browser, the page's, from the engine's memory: a page can't
	// see the machine's.
	if browserTableMB > 0 {
		return defaultTableMB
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

// start starts the engine if it isn't running, or has stopped (crashed):
// e.mu is held.
func (e *Engine) start() (*siuengine.Engine, error) {
	if e.eng != nil && !e.eng.Gone() {
		return e.eng, nil
	}
	if e.eng != nil {
		e.eng.Close()
		e.eng = nil
	}
	hashMB := e.tableMB()
	eng, path, err := launchEngine(e.cfg, siuengine.Options{
		DataPath:      e.cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: e.cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       engineThreads(),
		HashMB:        hashMB,
		Other:         append([][2]string{{"FullRacks", "true"}}, engineOptions...),
	})
	if err != nil {
		return nil, err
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
	// WordMaps are the word maps of the lexica the engine has had a
	// position in, by lexicon: a word map makes finding moves, and so
	// sims, several times faster.
	WordMaps []WordMapInfo `json:"wordMaps"`
	// WordMapsOff says the app told the engine to make none (a browser on
	// a device with little memory).
	WordMapsOff bool `json:"wordMapsOff"`
}

// WordMapInfo is a lexicon's word map: whether the engine has it, and what
// it said of it (how it got it, or why it plays on the word graph).
type WordMapInfo struct {
	Lexicon string `json:"lexicon"`
	On      bool   `json:"on"`
	Detail  string `json:"detail"`
}

// wordMapInfos reads the engine's word map news (siuengine's WordMaps),
// sorted by lexicon.
func wordMapInfos(news map[string]string) []WordMapInfo {
	out := make([]WordMapInfo, 0, len(news))
	for lex, text := range news {
		on := strings.HasPrefix(text, "read ") || strings.HasPrefix(text, "made ")
		out = append(out, WordMapInfo{Lexicon: lex, On: on, Detail: strings.TrimSuffix(text, "; played on the word graph")})
	}
	slices.SortFunc(out, func(a, b WordMapInfo) int { return strings.Compare(a.Lexicon, b.Lexicon) })
	return out
}

func (e *Engine) info() EngineInfo {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := EngineInfo{App: GitVersion, WordMapsOff: slices.Contains(engineOptions, [2]string{"WordMaps", "false"})}
	if e.eng == nil {
		return out
	}
	out.Running = true
	out.Name, out.Author, out.Protocol = e.eng.Name, e.eng.Author, e.eng.Protocol
	out.Capabilities = e.eng.Capabilities
	out.Path, out.Pid = e.path, e.eng.Pid()
	out.Threads = engineThreads()
	out.TableMB = e.hashMB
	out.Started = e.started.UnixMilli()
	out.WordMaps = wordMapInfos(e.eng.WordMaps())
	if e.held != nil {
		out.Busy = e.held.Error()
	}
	return out
}

// EngineInfo is what the app knows of its engine, running or not: its
// searches' threads are the app's engine settings'.
func (s *GameService) EngineInfo() EngineInfo {
	out := s.engine.info()
	if t := s.engineSettings().Threads; t > 0 && out.Running {
		out.Threads = t
	}
	return out
}
