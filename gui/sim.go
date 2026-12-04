package main

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/wailsapp/wails/v3/pkg/application"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// The engine sims a position's best plays in the background, and the app
// is told how the sim stands at each of the engine's progress reports
// (once a second) by a "sim" event.

func init() {
	application.RegisterEvent[SimUpdate]("sim")
}

// SimSettings are what a sim does. Zero values are the engine's defaults
// (or none) where not said.
type SimSettings struct {
	// Plies are the moves each rollout plays after the play.
	Plies int `yaml:"plies" json:"plies"`
	// Candidates are how many plays are simmed: the best by static
	// equity (0: 100). The move the record makes there is simmed too.
	Candidates int `yaml:"candidates" json:"candidates"`
	// Stop is the confidence a best-arm sim stops at, once the best play
	// is told apart: 90, 95, 98, 99 or 99.9. "" sims until stopped.
	Stop string `yaml:"stop" json:"stop"`
	// Cap stops a best-arm sim once it has made this many rollouts per
	// play, on average; BestCap once the leading play has this many.
	Cap     int `yaml:"cap" json:"cap"`
	BestCap int `yaml:"best-cap" json:"bestCap"`
	// Cycle has each of a best-arm sim's samples deal the opponent every
	// unseen tile in turn (the app always asks for it, and doesn't keep it).
	Cycle bool `yaml:"-" json:"cycle"`
	// MaxTime stops the sim after this many seconds.
	MaxTime float64 `yaml:"max-time" json:"maxTime"`
	// Threads are the threads it runs on; 0 is every core.
	Threads int `yaml:"threads" json:"threads"`
	// EndgameLeaves searches the endgames rollouts reach with two tiles or
	// fewer in the bag.
	EndgameLeaves bool `yaml:"endgame-leaves" json:"endgameLeaves"`
	// Infer reads the opponent's leave from their last play first, with
	// InferBudget mini-sims (0: the engine's 200) or for InferTime
	// seconds, and deals their racks from the read; Carry weighs the read
	// by the read of their play before (a two-turn read, 0 none, 1 at its
	// word).
	Infer       bool    `yaml:"infer" json:"infer"`
	InferBudget int     `yaml:"infer-budget" json:"inferBudget"`
	InferTime   float64 `yaml:"infer-time" json:"inferTime"`
	Carry       float64 `yaml:"carry" json:"carry"`
	// OppRack are tiles known to be on the opponent's rack (for a sim, not
	// kept).
	OppRack string `yaml:"-" json:"oppRack"`
}

// SimPlay is a play as the sim last reported it: its win % and equity,
// with their standard errors, and its rollouts.
type SimPlay struct {
	Move     GenMove `json:"move"`
	Win      float64 `json:"win"`
	WinSE    float64 `json:"winSE"`
	Equity   float64 `json:"equity"`
	EquitySE float64 `json:"equitySE"`
	Iters    int     `json:"iters"`
}

// SimUpdate is how a sim stands: of which position (a line of the game,
// at a turn), whether it's running and why it stopped, its time, nodes
// (moves made) and their rate, and its plays, best first.
type SimUpdate struct {
	ID      int       `json:"id"`
	Line    int       `json:"line"`
	Turn    int       `json:"turn"`
	Running bool      `json:"running"`
	Status  string    `json:"status"`
	Error   string    `json:"error"`
	BAI     bool      `json:"bai"`
	Stop    string    `json:"stop"`
	Ms      int       `json:"ms"`
	Nodes   int       `json:"nodes"`
	Plays   []SimPlay `json:"plays"`
}

// sim is the sim running, or the last one.
type sim struct {
	mu     sync.Mutex
	u      SimUpdate
	batch  []SimPlay
	moves  map[string]GenMove
	cancel context.CancelFunc
	done   chan struct{}
}

// Cores is the number of cores, which a sim uses all of by default.
func (s *GameService) Cores() int { return runtime.NumCPU() }

// Sim starts a sim of the position after turns of the line shown, which
// must know the rack on turn; a sim running stops first.
func (s *GameService) Sim(turns int, st SimSettings) (*SimUpdate, error) {
	g, sess, err := s.at(turns)
	if err != nil {
		return nil, err
	}
	if sess.RecordedRack(turns, g.PlayerOnTurn()) == "" {
		return nil, errors.New("the record doesn't say what the player on turn holds: set their rack")
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	s.StopSim()
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	var made *move.Move
	if evts := sess.History().Events; turns < len(evts) && int(evts[turns].PlayerIndex) == g.PlayerOnTurn() {
		switch evts[turns].Type {
		case pb.GameEvent_TILE_PLACEMENT_MOVE, pb.GameEvent_EXCHANGE, pb.GameEvent_PASS:
			if m, err := game.MoveFromEvent(evts[turns], g.Alphabet(), g.Board()); err == nil {
				made = m
			}
		}
	}
	all, err := e.ListMoves(g, made)
	if err != nil {
		return nil, err
	}
	n := st.Candidates
	if n <= 0 {
		n = 100
	}
	plays := all[:min(n, len(all))]
	if made != nil && !slicesContainsMove(plays, made) {
		plays = append(plays, made)
	}
	cgp, args, err := simLine(g, st)
	if err != nil {
		return nil, err
	}
	ld := g.Rules().LetterDistribution()
	sm := &sim{moves: map[string]GenMove{}, done: make(chan struct{})}
	only := make([]string, len(plays))
	for i, m := range plays {
		only[i] = siuengine.MoveToSIU(m, g.Board(), g.Alphabet())
		sm.moves[only[i]] = genMove(m, g.Board(), ld)
	}
	s.mu.Lock()
	s.simID++
	sm.u = SimUpdate{ID: s.simID, Line: sess.Line().ID, Turn: turns, Running: true, BAI: st.Stop != "", Stop: st.Stop}
	s.sim = sm
	s.mu.Unlock()
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, err
	}
	line := fmt.Sprintf("go sim seed %d top %d%s only %s", frand.Uint64n(1<<62), len(only), args, strings.Join(only, " "))
	ctx, cancel := context.WithCancel(context.Background())
	sm.cancel = cancel
	go func() {
		defer close(sm.done)
		err := e.Stream(ctx, line, "bestmove", func(l string) {
			if u, ok := sm.read(l); ok {
				s.emit(u)
			}
		})
		sm.mu.Lock()
		sm.flush()
		sm.u.Running = false
		if err != nil {
			sm.u.Error = err.Error()
		}
		u := sm.update()
		sm.mu.Unlock()
		s.emit(u)
	}()
	u := sm.update()
	return &u, nil
}

// StopSim stops the sim running, if any, and waits for it to end.
func (s *GameService) StopSim() {
	s.mu.Lock()
	sm := s.sim
	s.mu.Unlock()
	if sm == nil || sm.cancel == nil {
		return
	}
	sm.cancel()
	<-sm.done
}

// SimState is the last sim's state, nil if there was none.
func (s *GameService) SimState() *SimUpdate {
	s.mu.Lock()
	sm := s.sim
	s.mu.Unlock()
	if sm == nil {
		return nil
	}
	sm.mu.Lock()
	defer sm.mu.Unlock()
	u := sm.update()
	return &u
}

// simming is whether a sim is running (the engine does one thing at a
// time).
func (s *GameService) simming() bool {
	u := s.SimState()
	return u != nil && u.Running
}

func (s *GameService) emit(u SimUpdate) {
	if s.onSim != nil {
		s.onSim(u)
		return
	}
	if app := application.Get(); app != nil {
		app.Event.Emit("sim", u)
	}
}

// read takes one of the engine's lines; at the end of a progress report
// (its plays), the update to send.
func (sm *sim) read(l string) (SimUpdate, bool) {
	sm.mu.Lock()
	defer sm.mu.Unlock()
	f := strings.Fields(l)
	switch {
	case len(f) >= 2 && f[0] == "info" && f[1] == "progress":
		// A progress report starts; its plays follow.
		sm.flush()
		sm.u.Ms, _ = strconv.Atoi(field(f, "time"))
		sm.u.Nodes, _ = strconv.Atoi(field(f, "nodes"))
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "status":
		sm.flush()
		sm.u.Status = f[3]
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "move":
		if p, ok := siuengine.ParseSimPlay(l); ok {
			if gm, ok := sm.moves[p.Move]; ok {
				sm.batch = append(sm.batch, SimPlay{Move: gm, Win: p.WinPct, WinSE: p.WinPctSE, Equity: p.Equity, EquitySE: p.EquitySE, Iters: p.Iters})
			}
			// A report lists every play: the last one ends it.
			if len(sm.batch) == len(sm.moves) {
				sm.flush()
				return sm.update(), true
			}
		}
	}
	return SimUpdate{}, false
}

func (sm *sim) flush() {
	if len(sm.batch) > 0 {
		sm.u.Plays = sm.batch
		sm.batch = nil
	}
}

// update is a copy of the sim's state; sm.mu is held.
func (sm *sim) update() SimUpdate {
	u := sm.u
	u.Plays = append([]SimPlay(nil), sm.u.Plays...)
	return u
}

// field is the value after key in an engine line's fields.
func field(f []string, key string) string {
	for i := 0; i+1 < len(f); i++ {
		if f[i] == key {
			return f[i+1]
		}
	}
	return ""
}

// simLine is a sim's position and the parameters of its go line.
func simLine(g *game.Game, st SimSettings) (string, string, error) {
	cgp := g.ToCGP(true)
	if opp := strings.ToUpper(strings.TrimSpace(st.OppRack)); opp != "" {
		if _, err := tilemapping.ToMachineLetters(opp, g.Alphabet()); err != nil {
			return "", "", fmt.Errorf("the opponent's tiles %q: %w", opp, err)
		}
		var err error
		if cgp, err = siuengine.SetRackField(cgp, opp); err != nil {
			return "", "", err
		}
	}
	var b strings.Builder
	plies := st.Plies
	if plies <= 0 {
		plies = 2
	}
	fmt.Fprintf(&b, " depth %d", plies)
	switch st.Stop {
	case "":
	case "90", "95", "98", "99", "99.9":
		fmt.Fprintf(&b, " stopcondition %s", st.Stop)
		if st.Cap > 0 {
			fmt.Fprintf(&b, " cap %d", st.Cap)
		}
		fmt.Fprintf(&b, " bestcap %d", max(st.BestCap, 0))
		fmt.Fprintf(&b, " cycle %d", b01(st.Cycle))
	default:
		return "", "", fmt.Errorf("no stopping confidence %q: 90, 95, 98, 99 or 99.9", st.Stop)
	}
	if st.MaxTime > 0 {
		fmt.Fprintf(&b, " movetime %d", int64(st.MaxTime*1000))
	}
	if st.Threads > 0 {
		fmt.Fprintf(&b, " threads %d", st.Threads)
	}
	fmt.Fprintf(&b, " leaves %d", b01(st.EndgameLeaves))
	if st.Infer {
		b.WriteString(" useinference")
		if st.InferBudget > 0 {
			fmt.Fprintf(&b, " inferbudget %d", st.InferBudget)
		}
		if st.InferTime > 0 {
			fmt.Fprintf(&b, " infertime %d", int64(st.InferTime*1000))
		}
		if st.Carry > 0 {
			fmt.Fprintf(&b, " carry %g", st.Carry)
			earlier, err := g.EarlierReadCGP()
			if err != nil {
				return "", "", err
			}
			if earlier != "" {
				cgp += " earlier " + earlier
			}
		}
	}
	return cgp, b.String(), nil
}

func b01(v bool) int {
	if v {
		return 1
	}
	return 0
}

func slicesContainsMove(ms []*move.Move, m *move.Move) bool {
	for _, x := range ms {
		if x.Equals(m, false, true) {
			return true
		}
	}
	return false
}
