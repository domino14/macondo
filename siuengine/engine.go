// Package siuengine drives an engine that speaks SIU (woogles-io/open-protocols,
// siu/siu.md) as a child process: the Zig engine core (zigcore/), for the bot
// Lambda. It keeps one session open, sets a position from a CGP, runs a search
// within a time limit and reads the engine's move as a Go move.
package siuengine

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/domino14/macondo/internal/nowindow"
)

// Options are the engine options set when it starts. Zero values leave the
// engine's defaults.
type Options struct {
	// DataPath is the data directory, laid out as Macondo's data/.
	DataPath string
	// KWGPathPrefix is the folder under lexica/gaddag/ with the word graphs
	// and leaves (Macondo's kwg path prefix).
	KWGPathPrefix string
	Threads       int
	// HashMB sizes the endgame searches' table.
	HashMB int
	// Other options, as name and value, set last in order.
	Other [][2]string
}

// StartTimeout bounds the handshake and each option's acknowledgement.
const StartTimeout = 30 * time.Second

// DefaultStopGrace is how long a search may run past its time limit before
// it is stopped, and then how long it has to answer the stop.
const DefaultStopGrace = 15 * time.Second

// Gone says whether the engine's output has ended (its process exited or
// crashed): the session can do nothing more.
func (e *Engine) Gone() bool { return e.gone.Load() }

// ErrEngineGone is returned once the engine process has ended.
var ErrEngineGone = errors.New("siuengine: the engine is gone")

// ErrBusy is returned by a call made while another is still reading the
// engine's answers (a search running in the background): it is refused at
// once, and the session goes on.
var ErrBusy = errors.New("siuengine: the engine is busy with another command")

// Engine is an SIU session with a child engine process.
type Engine struct {
	cmd   *exec.Cmd
	stdin io.WriteCloser
	lines chan string
	gone  atomic.Bool
	// Name is the engine's `id name` (its name and version), Author its
	// `id author`, Protocol its `id protocol` (siu and the version), and
	// Capabilities the words of its `capability` line.
	Name         string
	Author       string
	Protocol     string
	Capabilities []string
	// StopGrace: see DefaultStopGrace.
	StopGrace time.Duration
	// SyncTimeout is how long the engine has to take a position, an option
	// or another command it answers at once (StartTimeout unless set).
	SyncTimeout time.Duration
	// calls is held by the call reading the engine's answers: one at a
	// time, or the answers would go to the wrong caller.
	calls sync.Mutex
	// wordMaps is the engine's last word on each lexicon's word map, from
	// its `info string wordmap <lexicon> <text>` lines.
	wordMapsMu sync.Mutex
	wordMaps   map[string]string
}

// WordMaps is what the engine last said of each lexicon's word map (the
// text after `info string wordmap <lexicon> `): read or made, or why it
// plays on the word graph. Lexica it has set no position in are missing.
func (e *Engine) WordMaps() map[string]string {
	e.wordMapsMu.Lock()
	defer e.wordMapsMu.Unlock()
	out := make(map[string]string, len(e.wordMaps))
	for k, v := range e.wordMaps {
		out[k] = v
	}
	return out
}

// noteWordMap keeps a word map line's news, if l is one.
func (e *Engine) noteWordMap(l string) {
	rest, ok := strings.CutPrefix(l, "info string wordmap ")
	if !ok {
		return
	}
	lex, text, ok := strings.Cut(rest, " ")
	if !ok {
		return
	}
	e.wordMapsMu.Lock()
	defer e.wordMapsMu.Unlock()
	if e.wordMaps == nil {
		e.wordMaps = map[string]string{}
	}
	e.wordMaps[lex] = text
}

// begin takes the session for a call, or is ErrBusy.
func (e *Engine) begin() error {
	if !e.calls.TryLock() {
		return ErrBusy
	}
	return nil
}

// Start launches the engine at path, shakes hands and sets the options.
func Start(path string, opts Options) (*Engine, error) {
	cmd := exec.Command(path)
	nowindow.Hide(cmd)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return startSession(&Engine{cmd: cmd, stdin: stdin}, stdout, opts)
}

// StartPipes starts a session with an engine that isn't a child process
// (the browser's, in Web Workers): lines are written to in and read from
// out. Close closes in, and the engine is the caller's to end.
func StartPipes(in io.WriteCloser, out io.Reader, opts Options) (*Engine, error) {
	return startSession(&Engine{stdin: in}, out, opts)
}

func startSession(e *Engine, stdout io.Reader, opts Options) (*Engine, error) {
	e.lines = make(chan string, 4096)
	e.StopGrace = DefaultStopGrace
	e.SyncTimeout = StartTimeout
	go func() {
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
		for sc.Scan() {
			e.trace("<", sc.Text())
			e.noteWordMap(sc.Text())
			e.lines <- sc.Text()
		}
		e.gone.Store(true)
		close(e.lines)
	}()
	if err := e.handshake(opts); err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}

func (e *Engine) handshake(opts Options) error {
	if err := e.send("siu"); err != nil {
		return err
	}
	lines, err := e.readUntil(time.Now().Add(StartTimeout), "siuok")
	if err != nil {
		return err
	}
	for _, l := range lines {
		if name, ok := strings.CutPrefix(l, "id name "); ok {
			e.Name = name
		} else if author, ok := strings.CutPrefix(l, "id author "); ok {
			e.Author = author
		} else if protocol, ok := strings.CutPrefix(l, "id protocol "); ok {
			e.Protocol = protocol
		} else if caps, ok := strings.CutPrefix(l, "capability "); ok {
			e.Capabilities = strings.Fields(caps)
		}
	}
	set := func(name, value string) error {
		return e.send("setoption name " + name + " value " + value)
	}
	if opts.DataPath != "" {
		if err := set("DataPath", opts.DataPath); err != nil {
			return err
		}
	}
	if opts.KWGPathPrefix != "" {
		if err := set("KWGPathPrefix", opts.KWGPathPrefix); err != nil {
			return err
		}
	}
	if opts.Threads > 0 {
		if err := set("Threads", strconv.Itoa(opts.Threads)); err != nil {
			return err
		}
	}
	if opts.HashMB > 0 {
		if err := set("EndgameHash", strconv.Itoa(opts.HashMB)); err != nil {
			return err
		}
	}
	for _, o := range opts.Other {
		if err := set(o[0], o[1]); err != nil {
			return err
		}
	}
	if err := e.send("isready"); err != nil {
		return err
	}
	// A bad option is answered with an error line before readyok.
	_, err = e.readUntil(time.Now().Add(StartTimeout), "readyok")
	return err
}

func (e *Engine) send(line string) error {
	e.trace(">", line)
	if _, err := io.WriteString(e.stdin, line+"\n"); err != nil {
		return fmt.Errorf("siuengine: %w", err)
	}
	return nil
}

// TraceEnv names a file that, when set, gets every line sent to an engine
// (">") and every line it answers ("<"), with the time and the engine's
// process id: to see what a program asks the engine.
const TraceEnv = "MACONDO_SIU_LOG"

var traceFile = sync.OnceValue(func() *os.File {
	path := os.Getenv(TraceEnv)
	if path == "" {
		return nil
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "siuengine: %s: %v\n", TraceEnv, err)
		return nil
	}
	return f
})

var traceMu sync.Mutex

func (e *Engine) trace(dir, line string) {
	f := traceFile()
	if f == nil {
		return
	}
	traceMu.Lock()
	defer traceMu.Unlock()
	fmt.Fprintf(f, "%s %d %s %s\n", time.Now().Format("15:04:05.000"), e.Pid(), dir, line)
}

// RefusedError is an engine's error line (`info string error <Msg>`): a
// command it refused, such as a position whose data files are missing. The
// engine is fine and the session can go on.
type RefusedError struct{ Msg string }

func (e *RefusedError) Error() string { return "siuengine: the engine refused: " + e.Msg }

// errTimeout is readUntil's error when the deadline passes.
var errTimeout = errors.New("siuengine: timed out")

// next is the engine's next line.
func (e *Engine) next(deadline time.Time) (string, error) {
	timer := time.NewTimer(time.Until(deadline))
	defer timer.Stop()
	select {
	case l, ok := <-e.lines:
		if !ok {
			return "", ErrEngineGone
		}
		return l, nil
	case <-timer.C:
		return "", errTimeout
	}
}

// readUntil reads lines up to and including the first whose first token is
// final. An error line (`info string error ...`) ends it with a
// RefusedError.
func (e *Engine) readUntil(deadline time.Time, final string) ([]string, error) {
	var got []string
	for {
		l, err := e.next(deadline)
		if err != nil {
			return got, err
		}
		got = append(got, l)
		if first, _, _ := strings.Cut(l, " "); first == final {
			return got, nil
		}
		if msg, ok := strings.CutPrefix(l, "info string error "); ok {
			return got, &RefusedError{Msg: msg}
		}
	}
}

// sync sends isready and reads up to its readyok, returning the first error
// line before it (as a RefusedError): the commands sent before it are done.
func (e *Engine) sync() ([]string, error) {
	if err := e.send("isready"); err != nil {
		return nil, err
	}
	var got []string
	var refused error
	for {
		l, err := e.next(time.Now().Add(e.SyncTimeout))
		if err != nil {
			return got, err
		}
		got = append(got, l)
		if l == "readyok" {
			return got, refused
		}
		if msg, ok := strings.CutPrefix(l, "info string error "); ok && refused == nil {
			refused = &RefusedError{Msg: msg}
		}
	}
}

// SetPosition sets the position from a CGP, its data loaded (the engine's
// lines about it returned): before a search, or to load a lexicon ahead of
// time.
func (e *Engine) SetPosition(cgp string) ([]string, error) {
	if err := e.begin(); err != nil {
		return nil, err
	}
	defer e.calls.Unlock()
	return e.setPosition(cgp)
}

func (e *Engine) setPosition(cgp string) ([]string, error) {
	if err := e.send("position cgp " + cgp); err != nil {
		return nil, err
	}
	return e.sync()
}

// Search sets the position from a CGP and runs `go <args>`, whose own limit
// (movetime) should be limit. It returns the best move in SIU's notation and
// the engine's lines. A search still running e.StopGrace past limit is
// stopped; one that doesn't answer the stop in that time is an error,
// after which the engine should be closed (as after any error but a
// RefusedError).
func (e *Engine) Search(cgp, args string, limit time.Duration) (string, []string, error) {
	if err := e.begin(); err != nil {
		return "", nil, err
	}
	defer e.calls.Unlock()
	lines, err := e.setPosition(cgp)
	if err != nil {
		return "", lines, err
	}
	// isready right after go: a go refused writes its error before the
	// readyok, and writes no bestmove; one under way answers it at once.
	if err := e.send("go " + args); err != nil {
		return "", lines, err
	}
	if err := e.send("isready"); err != nil {
		return "", lines, err
	}
	ready := false
	var refused error
	best := ""
	deadline := time.Now().Add(limit + e.StopGrace)
	stopped := false
	for best == "" || !ready {
		l, err := e.next(deadline)
		if errors.Is(err, errTimeout) && !stopped {
			if err := e.send("stop"); err != nil {
				return "", lines, err
			}
			stopped = true
			deadline = time.Now().Add(e.StopGrace)
			continue
		}
		if err != nil {
			return "", lines, err
		}
		lines = append(lines, l)
		switch {
		case l == "readyok":
			ready = true
			if refused != nil {
				return "", lines, refused
			}
		case strings.HasPrefix(l, "bestmove "):
			best = strings.TrimPrefix(l, "bestmove ")
		case strings.HasPrefix(l, "info string error ") && refused == nil:
			refused = &RefusedError{Msg: strings.TrimPrefix(l, "info string error ")}
		}
	}
	return best, lines, nil
}

// Command sends a command the engine answers at once (an option, an
// `autoplayer`) and waits for it to be taken: a refused one is a
// RefusedError.
func (e *Engine) Command(line string) ([]string, error) {
	if err := e.begin(); err != nil {
		return nil, err
	}
	defer e.calls.Unlock()
	if err := e.send(line); err != nil {
		return nil, err
	}
	return e.sync()
}

// Stream sends a command that runs in the background (`autoplay ... log`)
// and passes each line the engine writes to onLine, up to and including
// the first whose first token is final. When ctx is done the engine is
// told to stop, and the lines up to final still come. A command refused
// is a RefusedError (and writes no final line); an error line during the
// run is returned as one once final comes.
func (e *Engine) Stream(ctx context.Context, line, final string, onLine func(string)) error {
	if err := e.begin(); err != nil {
		return err
	}
	defer e.calls.Unlock()
	if err := e.send(line); err != nil {
		return err
	}
	// isready right after: a refused command writes its error before the
	// readyok; one under way answers it at once.
	if err := e.send("isready"); err != nil {
		return err
	}
	var refused error
	ready, finished := false, false
	done := ctx.Done()
	for !finished || !ready {
		select {
		case l, ok := <-e.lines:
			if !ok {
				return ErrEngineGone
			}
			switch first, _, _ := strings.Cut(l, " "); {
			case l == "readyok":
				ready = true
				if refused != nil && !finished {
					return refused
				}
				continue
			case first == final:
				finished = true
			}
			if msg, ok := strings.CutPrefix(l, "info string error "); ok && refused == nil {
				refused = &RefusedError{Msg: msg}
			}
			onLine(l)
		case <-done:
			if err := e.send("stop"); err != nil {
				return err
			}
			done = nil
		}
	}
	return refused
}

// Pid is the engine process's id (0 for an engine started with
// StartPipes).
func (e *Engine) Pid() int {
	if e.cmd == nil {
		return 0
	}
	return e.cmd.Process.Pid
}

// Close ends the session: quit, and the process killed if it hasn't exited
// within a few seconds.
func (e *Engine) Close() error {
	_ = e.send("quit")
	_ = e.stdin.Close()
	if e.cmd == nil {
		return nil
	}
	done := make(chan error, 1)
	go func() { done <- e.cmd.Wait() }()
	select {
	case err := <-done:
		return err
	case <-time.After(5 * time.Second):
		_ = e.cmd.Process.Kill()
		return <-done
	}
}

// Kill ends the session at once, without asking: for an engine that has
// stopped answering.
func (e *Engine) Kill() error {
	if e.cmd != nil {
		_ = e.cmd.Process.Kill()
	}
	return e.Close()
}
