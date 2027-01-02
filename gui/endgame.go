package main

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// The engine solves a position's endgame (the bag empty) in the background,
// depth by depth, and the app is told how it stands at each of the
// engine's progress reports (once a second) and each depth it finishes,
// by an "endgame" event.

// EndgameSettings are what an endgame search does: each number as it says
// (0 none or no limit); the defaults are DefaultSettings'.
type EndgameSettings struct {
	// Plies are the most moves the search looks ahead; it stops sooner
	// once its answer is exact.
	Plies int `yaml:"plies" json:"plies"`
	// MaxTime stops it after this many seconds, with the best it found.
	MaxTime float64 `yaml:"max-time" json:"maxTime"`
	// Threads are the threads it runs on (0: every core), from the app's
	// engine settings (settings.go).
	Threads int `yaml:"-" json:"-"`
	// Top finds the best n first moves, each from a search of its own.
	Top int `yaml:"top" json:"top"`
	// FirstWin looks only for a win, not the best spread.
	FirstWin bool `yaml:"first-win" json:"firstWin"`
	// Estimate values lines past the depth with a greedy playout to the
	// end (the engine's heuristics).
	Estimate bool `yaml:"estimate" json:"estimate"`
	// NoID searches only at Plies, rather than deepening a ply at a time
	// (each depth ordering the moves for the next, and an answer when
	// stopped): the engine's `id`, sent unless NoID.
	NoID bool `yaml:"no-id" json:"noID"`
	// SolvePlayed solves the move made here in the game too (the engine's
	// `also`), to compare with the best, as a game's analysis does.
	SolvePlayed bool `yaml:"solve-played" json:"solvePlayed"`
	// TableMB is the memory for the search's table, in MB (0: the app's
	// default), from the app's engine settings. A bigger one helps a hard
	// endgame, and costs time to clear before each search.
	TableMB int `yaml:"-" json:"-"`
}

// EndgameStep is a move of an endgame's line, and whose it is (0 the
// player on turn, 1 the opponent).
type EndgameStep struct {
	Move   GenMove `json:"move"`
	Player int     `json:"player"`
	// Searched: the search looked at it; past those, the line is its
	// estimate of how the game finishes.
	Searched bool `json:"searched"`
}

// EndgameLine is a line the search found: its first move's value (the
// spread it makes for the player on turn, from here to the end), whether
// it's exact, the depth it was found at, and its moves.
type EndgameLine struct {
	Spread int           `json:"spread"`
	Exact  bool          `json:"exact"`
	Depth  int           `json:"depth"`
	Steps  []EndgameStep `json:"steps"`
	// Played: its first move is the one made here in the game.
	Played bool `json:"played"`
}

// EndgameUpdate is how an endgame search stands: of which position, whether
// it's running, its time and nodes, the depth it has finished, the best
// line so far, and (with Top) the other first moves' lines, best first.
// Spread is the spread now, for the player on turn (the line's value added
// to it is the final spread).
type EndgameUpdate struct {
	ID      int           `json:"id"`
	Line    int           `json:"line"`
	Turn    int           `json:"turn"`
	Running bool          `json:"running"`
	Error   string        `json:"error"`
	Ms      int           `json:"ms"`
	Nodes   int           `json:"nodes"`
	Spread  int           `json:"spread"`
	Best    *EndgameLine  `json:"best"`
	Others  []EndgameLine `json:"others"`
	// Plies are the plies asked for: a search that ends at a smaller
	// depth was stopped (by its time limit, or Stop).
	Plies int `json:"plies"`
	// FirstWin: the search looked only for a win (EndgameSettings). Its
	// spreads are then bounds, not values: a line's final spread says only
	// whether it wins, ties or loses.
	FirstWin bool `json:"firstWin"`
}

// endgame is the endgame search running, or the last one.
type endgame struct {
	mu sync.Mutex
	u  EndgameUpdate
	g  *game.Game
	// The move made here in the game, solved too (SolvePlayed); nil if
	// none.
	played *move.Move
	lines  []string
	cancel context.CancelFunc
	done   chan struct{}
}

// Endgame starts an endgame search of the position after turns of the
// line shown: the bag empty, the rack on turn known. A sim or endgame
// running stops first.
func (s *GameService) Endgame(turns int, st EndgameSettings) (*EndgameUpdate, error) {
	g, sess, err := s.at(lookEndgame, turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	if g.Bag().TilesRemaining() > 0 {
		return nil, errors.New("there are tiles in the bag: an endgame is a position with none")
	}
	es := s.engineSettings()
	st.Threads, st.TableMB = own(st.Threads, es.Threads), own(st.TableMB, es.EndgameTableMB)
	s.StopSim()
	s.StopEndgame()
	s.StopInfer()
	s.StopPeg()
	s.usedEngine()
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	args, err := endgameArgs(st)
	if err != nil {
		return nil, err
	}
	if err := s.engine.setTableMB(e, st.TableMB); err != nil {
		return nil, err
	}
	eg := &endgame{g: g, done: make(chan struct{})}
	if st.SolvePlayed {
		if m := playedAt(g, sess, turns); m != nil {
			eg.played = m
			args += " also " + siuengine.MoveToSIU(m, g.Board(), g.Alphabet())
		}
	}
	// The position first: one the engine refuses leaves no search running.
	// The opponent's rack is what's unseen, the bag being empty.
	if _, err := e.SetPosition(g.ToCGP(false)); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	eg.cancel = cancel
	s.mu.Lock()
	s.simID++
	eg.u = EndgameUpdate{ID: s.simID, Line: sess.Line().ID, Turn: turns, Running: true, Spread: g.CurrentSpread(), Plies: st.Plies, FirstWin: st.FirstWin}
	s.endgame = eg
	s.mu.Unlock()
	go func() {
		defer close(eg.done)
		err := e.Stream(ctx, "go endgame"+args, "bestmove", func(l string) {
			if u, ok := eg.read(l); ok {
				s.emitEndgame(u)
			}
		})
		eg.mu.Lock()
		eg.u.Running = false
		eg.result()
		if err != nil {
			eg.u.Error = err.Error()
		}
		u := eg.update()
		eg.mu.Unlock()
		s.emitEndgame(u)
	}()
	eg.mu.Lock()
	defer eg.mu.Unlock()
	u := eg.update()
	return &u, nil
}

// StopEndgame stops the endgame search running, if any, and waits for it
// to end: it answers with the best it found.
func (s *GameService) StopEndgame() {
	s.mu.Lock()
	eg := s.endgame
	s.mu.Unlock()
	if eg == nil || eg.cancel == nil {
		return
	}
	eg.cancel()
	<-eg.done
}

// EndgameState is the last endgame search's state, nil if there was none.
func (s *GameService) EndgameState() *EndgameUpdate {
	s.mu.Lock()
	eg := s.endgame
	s.mu.Unlock()
	if eg == nil {
		return nil
	}
	eg.mu.Lock()
	defer eg.mu.Unlock()
	u := eg.update()
	return &u
}

func (s *GameService) solving() bool {
	u := s.EndgameState()
	return u != nil && u.Running
}

func (s *GameService) emitEndgame(u EndgameUpdate) {
	if s.onEndgame != nil {
		s.onEndgame(u)
		return
	}
	hostEmit("endgame", u)
}

// read takes one of the engine's lines; at a progress report or a depth
// finished, the update to send.
func (eg *endgame) read(l string) (EndgameUpdate, bool) {
	eg.mu.Lock()
	defer eg.mu.Unlock()
	f := strings.Fields(l)
	switch {
	case len(f) >= 2 && f[0] == "info" && f[1] == "progress":
		if ms, err := strconv.Atoi(field(f, "time")); err == nil && ms > eg.u.Ms {
			eg.u.Ms = ms
		}
		if n, err := strconv.Atoi(field(f, "nodes")); err == nil && n > eg.u.Nodes {
			eg.u.Nodes = n
		}
		return eg.update(), true
	case len(f) >= 2 && f[0] == "info" && f[1] == "endgame":
		eg.lines = append(eg.lines, l)
		// A depth's line has its nodes and time too (progress reports
		// may count none until the search is under way).
		if n, err := strconv.Atoi(field(f, "nodes")); err == nil && n > eg.u.Nodes {
			eg.u.Nodes = n
		}
		if ms, err := strconv.Atoi(field(f, "time")); err == nil && ms > eg.u.Ms {
			eg.u.Ms = ms
		}
		eg.result()
		return eg.update(), true
	}
	return EndgameUpdate{}, false
}

// result reads the lines so far: the best line, the others ranked; eg.mu
// is held.
func (eg *endgame) result() {
	best, ranked := siuengine.EndgameResult(eg.lines)
	if best == nil {
		return
	}
	if l, ok := eg.line(*best); ok {
		eg.u.Best = &l
	}
	eg.u.Others = nil
	if len(ranked) > 1 {
		for _, r := range ranked[1:] {
			if l, ok := eg.line(r); ok {
				eg.u.Others = append(eg.u.Others, l)
			}
		}
	}
}

// line is an engine's line as the app shows it: each move read on the
// board as it stands then.
func (eg *endgame) line(el siuengine.EndgameLine) (EndgameLine, bool) {
	l, ok := endgameLine(eg.g, el, 0)
	if ok && eg.played != nil && len(el.Line) > 0 {
		if m, err := siuengine.MoveFromSIU(eg.g, el.Line[0]); err == nil && m.Equals(eg.played, false, true) {
			l.Played = true
		}
	}
	return l, ok
}

// endgameLine is an engine's endgame line from g's position, each move read
// on the board as it stands then; first is whose the first move is (0 or
// 1), the players alternating.
func endgameLine(g *game.Game, el siuengine.EndgameLine, first int) (EndgameLine, bool) {
	c := g.Copy()
	ld := c.Rules().LetterDistribution()
	out := EndgameLine{Spread: el.Spread, Exact: el.Exact, Depth: el.Depth}
	for i, text := range el.Line {
		m, err := siuengine.MoveFromSIU(c, text)
		if err != nil {
			return out, len(out.Steps) > 0
		}
		out.Steps = append(out.Steps, EndgameStep{Move: genMove(m, c.Board(), ld), Player: (first + i) % 2, Searched: i < el.Searched})
		if err := c.PlayMove(m, false, 0); err != nil {
			break
		}
	}
	return out, true
}

func (eg *endgame) update() EndgameUpdate {
	u := eg.u
	u.Others = append([]EndgameLine(nil), eg.u.Others...)
	return u
}

// endgameArgs are the parameters of an endgame search's go line.
func endgameArgs(st EndgameSettings) (string, error) {
	var b strings.Builder
	plies := st.Plies
	if plies < 1 {
		return "", errors.New("solving an endgame needs at least one ply")
	}
	if plies > 100 {
		return "", fmt.Errorf("%d plies is too deep", plies)
	}
	fmt.Fprintf(&b, " depth %d", plies)
	if st.MaxTime > 0 {
		fmt.Fprintf(&b, " movetime %d", int64(st.MaxTime*1000))
	}
	if st.Threads > 0 {
		fmt.Fprintf(&b, " threads %d", st.Threads)
	}
	if st.Top < 1 {
		return "", errors.New("solving an endgame finds at least one first move")
	}
	if st.Top > 1 {
		fmt.Fprintf(&b, " top %d", st.Top)
	}
	if st.FirstWin {
		b.WriteString(" firstwin")
	}
	if !st.Estimate {
		b.WriteString(" noheur")
	}
	// The engine doesn't deepen unless asked.
	if !st.NoID {
		b.WriteString(" id")
	}
	return b.String(), nil
}

// TableSizes are the sizes the endgame search's table can have, in MB
// (powers of two from 256 MB to a quarter of the machine's memory), and
// the app's default.
type TableSizes struct {
	Sizes   []int `json:"sizes"`
	Default int   `json:"default"`
}

// browserTableMB is, in a browser, the biggest table a search may have:
// half the memory the engine was given (a page can't see the machine's).
// 0 elsewhere.
var browserTableMB = 0

// browserTableSizes are the sizes a table can have in a browser: from
// 32 MB to half the engine's memory.
func browserTableSizes(def int) TableSizes {
	out := TableSizes{Default: def}
	for mb := 32; mb <= browserTableMB; mb *= 2 {
		out.Sizes = append(out.Sizes, mb)
	}
	return out
}

// SimTableSizes are the sizes the table a sim's endgames share can have:
// from 64 MB to a quarter of the machine's memory (at least 1 GB), the
// default by the machine's memory.
func (s *GameService) SimTableSizes() TableSizes {
	if browserTableMB > 0 {
		return browserTableSizes(simTableMB())
	}
	quarter, _ := s.cfg.EndgameHashMB()
	out := TableSizes{Default: simTableMB()}
	for mb := 64; mb <= max(quarter, 1024); mb *= 2 {
		out.Sizes = append(out.Sizes, mb)
	}
	return out
}

// EndgameTableSizes are the sizes the endgame search's table can have.
func (s *GameService) EndgameTableSizes() TableSizes {
	if browserTableMB > 0 {
		return browserTableSizes(s.engine.tableMB())
	}
	quarter, _ := s.cfg.EndgameHashMB()
	if mb := s.cfg.GetInt(config.ConfigEndgameHash); mb > 0 {
		quarter = max(quarter, mb)
	}
	out := TableSizes{Default: s.engine.tableMB()}
	for mb := 256; mb <= max(quarter, 256); mb *= 2 {
		out.Sizes = append(out.Sizes, mb)
	}
	return out
}
