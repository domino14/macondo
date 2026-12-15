//go:build js

// The app in a browser (GOOS=js): the same GameService as the desktop's,
// its frontend's calls coming through JavaScript instead of Wails, and its
// engine macondo-zig.wasm in Web Workers (zigcore/web) instead of a child
// process. The page (frontend/src/web) loads this module after giving it
// globalThis.macondoHost:
//
//	sendEngine(line)              a line to the engine
//	emit(name, json)              an event to the frontend
//	pickFiles(title, accept, multiple, done(paths)): files the user picks,
//	                              written into the page's file system
//	download(path)                hand a file written there to the user
//	clipboard(text)
//	limits: {threads, defaultThreads, memoryMB, tableMB, simTableMB, mobile}
//
// and it sets globalThis.macondoBridge:
//
//	call(methodID, argsJSON) -> Promise<resultJSON>
//	engineLine(line)              a line from the engine
//	engineEnd()                   the engine crashed: its output ends
//	ready: true
//
// Files are Go's os calls on the page's file system (wasm_exec's fs, which
// the page replaces with one reading the data over HTTP).
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"os"
	"reflect"
	"strings"
	"sync"
	"syscall/js"

	"github.com/rs/zerolog"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/siuengine"
)

// GitVersion is set at build time.
var GitVersion = "web"

// DataPath is where the page's file system has Macondo's data (read over
// HTTP), and ConfigDir where the settings go (kept in the browser).
const (
	DataPath  = "/data"
	ConfigDir = "/config"
)

var hostObj js.Value

func main() {
	zerolog.SetGlobalLevel(zerolog.InfoLevel)
	hostObj = js.Global().Get("macondoHost")
	if hostObj.IsUndefined() {
		panic("macondoHost is not set")
	}
	limits := hostObj.Get("limits")
	browserThreads = max(1, limits.Get("threads").Int())
	defaultTableMB = max(16, limits.Get("tableMB").Int())
	defaultSimTableMB = max(16, limits.Get("simTableMB").Int())
	browserTableMB = max(32, limits.Get("memoryMB").Int()/2)
	// A word map (120 to 170 MB for English) makes sims five times
	// faster. The engine reads one where the site serves it
	// (lexica/<name>.wmp.zst, a sixth of that, beside the lexica; the page
	// lists those that fit, web/boot.ts), which takes little more than the
	// map; else it makes one (a second or so) where that fits the memory
	// it was given, which takes about six times the map at its peak. A
	// phone only reads one (making NWL23's takes some 720 MB, about all
	// it has); the smallest devices (384 MB) go without, to keep that
	// memory for the rest. No rack tables anywhere.
	switch {
	case limits.Get("memoryMB").Int() < 512:
		engineOptions = append(engineOptions, [2]string{"WordMaps", "false"})
	case limits.Get("mobile").Truthy():
		engineOptions = append(engineOptions, [2]string{"WordMaps", "read"})
	}
	engineOptions = append(engineOptions, [2]string{"RackTables", "false"})

	// The data is the page's: nothing to check for or download (the
	// engine reads the same files over HTTP).
	os.Setenv(lexicon.LexiconAutoUpdateEnv, "false")
	os.Setenv("HOME", ConfigDir)
	cfg := &config.Config{}
	if err := cfg.Load(); err != nil {
		log.Warn().Err(err).Msg("config")
	}
	cfg.Set(config.ConfigDataPath, DataPath)
	if lex := hostObj.Get("lexicon"); lex.Type() == js.TypeString && lex.String() != "" {
		cfg.Set(config.ConfigDefaultLexicon, lex.String())
	}
	engine := &Engine{cfg: cfg}
	games := &GameService{cfg: cfg, engine: engine, settingsPath: ConfigDir + "/macondo/" + SettingsFileName}

	if api := hostObj.Get("wooglesApi"); api.Type() == js.TypeString && api.String() != "" {
		gamesource.SetWooglesAPI(api.String())
		// cross-tables lets no other site's pages read it: Woogles reads it
		// for the board.
		gamesource.SetCrossTablesAPI(api.String())
	}
	// On Woogles the board looks as Woogles' does until another style is
	// chosen (and saved, in the browser).
	if w := hostObj.Get("woogles"); w.Type() == js.TypeBoolean && w.Bool() {
		defaultStyle = "woogles"
	}
	if g := hostObj.Get("initialGame"); g.Type() == js.TypeString {
		games.initial = g.String()
	}

	methods := bindMethods(games)
	bridge := js.Global().Get("Object").New()
	bridge.Set("call", js.FuncOf(func(_ js.Value, args []js.Value) any {
		id := uint32(args[0].Int())
		argsJSON := args[1].String()
		return newPromise(func() (string, error) {
			m, ok := methods[id]
			if !ok {
				return "", fmt.Errorf("no method with id %d", id)
			}
			return m.call(argsJSON)
		})
	}))
	bridge.Set("engineLine", js.FuncOf(func(_ js.Value, args []js.Value) any {
		engineOut.push(args[0].String())
		return nil
	}))
	// The engine crashed (a thread trapped): its output ends, as a
	// process's does when it dies, and the next search starts another.
	bridge.Set("engineEnd", js.FuncOf(func(_ js.Value, _ []js.Value) any {
		engineOut.end()
		return nil
	}))
	bridge.Set("ready", true)
	js.Global().Set("macondoBridge", bridge)
	if cb := hostObj.Get("onBridgeReady"); cb.Type() == js.TypeFunction {
		cb.Invoke()
	}
	select {}
}

// browserThreads is what the page says the engine may use.
var browserThreads = 1

// engineOptions are options the app sets on its engine besides its own.
var engineOptions [][2]string

func engineThreads() int { return browserThreads }

// lineQueue is the engine's output, from JavaScript's callbacks (which
// mustn't block) to the session's reader.
type lineQueue struct {
	mu    sync.Mutex
	cond  *sync.Cond
	lines []string
	buf   []byte
	ended bool
}

var engineOut = newLineQueue()

func newLineQueue() *lineQueue {
	q := &lineQueue{}
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (q *lineQueue) push(l string) {
	q.mu.Lock()
	q.lines = append(q.lines, l)
	q.mu.Unlock()
	q.cond.Signal()
}

// end ends the output: Read returns io.EOF once the lines before are read.
func (q *lineQueue) end() {
	q.mu.Lock()
	q.ended = true
	q.mu.Unlock()
	q.cond.Broadcast()
}

func (q *lineQueue) Read(p []byte) (int, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for len(q.buf) == 0 {
		for len(q.lines) == 0 {
			if q.ended {
				return 0, io.EOF
			}
			q.cond.Wait()
		}
		q.buf = append(q.buf, q.lines[0]...)
		q.buf = append(q.buf, '\n')
		q.lines = q.lines[1:]
	}
	n := copy(p, q.buf)
	q.buf = q.buf[n:]
	return n, nil
}

// engineIn sends each line written to the engine.
type engineIn struct{ pending []byte }

func (w *engineIn) Write(p []byte) (int, error) {
	w.pending = append(w.pending, p...)
	for {
		i := strings.IndexByte(string(w.pending), '\n')
		if i < 0 {
			break
		}
		hostObj.Call("sendEngine", string(w.pending[:i]))
		w.pending = w.pending[i+1:]
	}
	return len(p), nil
}

func (w *engineIn) Close() error { return nil }

var engineStarted bool

// launchEngine starts a session with the page's engine. It runs from page
// load to page close: a "restart" is a new session with it.
func launchEngine(cfg *config.Config, opts siuengine.Options) (*siuengine.Engine, string, error) {
	// A fresh output for each session: the one before may have ended.
	engineOut = newLineQueue()
	if engineStarted {
		// The session before was closed with quit: the page starts its
		// engine again.
		hostObj.Call("restartEngine")
	}
	engineStarted = true
	eng, err := siuengine.StartPipes(&engineIn{}, engineOut, opts)
	if err != nil {
		return nil, "", fmt.Errorf("starting the engine: %w", err)
	}
	return eng, "macondo-zig.wasm", nil
}

// method is a GameService method the frontend calls by id (Wails' ids:
// FNV-1a of main.GameService.<Name>, as the generated bindings have them).
type method struct {
	fn reflect.Value
	in []reflect.Type
}

func bindMethods(s *GameService) map[uint32]method {
	out := map[uint32]method{}
	v := reflect.ValueOf(s)
	t := v.Type()
	for i := range t.NumMethod() {
		m := t.Method(i)
		h := fnv.New32a()
		h.Write([]byte("main.GameService." + m.Name))
		fn := v.Method(i)
		var in []reflect.Type
		for j := range fn.Type().NumIn() {
			in = append(in, fn.Type().In(j))
		}
		out[h.Sum32()] = method{fn: fn, in: in}
	}
	return out
}

var errorType = reflect.TypeFor[error]()

func (m method) call(argsJSON string) (res string, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("panic: %v", r)
			log.Error().Interface("panic", r).Msg("bound method")
		}
	}()
	var raw []json.RawMessage
	if argsJSON != "" {
		if err := json.Unmarshal([]byte(argsJSON), &raw); err != nil {
			return "", err
		}
	}
	if len(raw) != len(m.in) {
		return "", fmt.Errorf("expects %d arguments, got %d", len(m.in), len(raw))
	}
	args := make([]reflect.Value, len(raw))
	for i, r := range raw {
		p := reflect.New(m.in[i])
		if err := json.Unmarshal(r, p.Interface()); err != nil {
			return "", fmt.Errorf("argument %d: %w", i, err)
		}
		args[i] = p.Elem()
	}
	var results []any
	var errs []error
	for _, r := range m.fn.Call(args) {
		if r.Type() == errorType {
			if !r.IsNil() {
				errs = append(errs, r.Interface().(error))
			}
			continue
		}
		results = append(results, r.Interface())
	}
	if len(errs) > 0 {
		return "", errors.Join(errs...)
	}
	var b []byte
	switch len(results) {
	case 0:
		b = []byte("null")
	case 1:
		b, err = json.Marshal(results[0])
	default:
		b, err = json.Marshal(results)
	}
	return string(b), err
}

// newPromise runs f on its own goroutine (it may block: on the engine, on
// files fetched) and settles a JavaScript promise with its result.
func newPromise(f func() (string, error)) js.Value {
	var handler js.Func
	handler = js.FuncOf(func(_ js.Value, args []js.Value) any {
		resolve, reject := args[0], args[1]
		go func() {
			defer handler.Release()
			res, err := f()
			if err != nil {
				reject.Invoke(js.Global().Get("Error").New(err.Error()))
				return
			}
			resolve.Invoke(res)
		}()
		return nil
	})
	return js.Global().Get("Promise").New(handler)
}

var _ io.Reader = engineOut
