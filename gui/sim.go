package main

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/wailsapp/wails/v3/pkg/application"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/simstats"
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
	// Threads are the threads it runs on (0: every core), from the app's
	// engine settings (settings.go).
	Threads int `yaml:"-" json:"-"`
	// EndgameLeaves searches the endgames rollouts reach, from positions
	// with EndgameLeavesBag tiles or fewer in the bag (0: 7; below 0: none,
	// as EndgameLeaves off) rather than
	// playing them out statically: much slower with more in the bag (a
	// sim takes about 17 times as long from 3 to 7), and right about 99
	// times in 100 against exact solves.
	EndgameLeaves    bool `yaml:"endgame-leaves" json:"endgameLeaves"`
	EndgameLeavesBag int  `yaml:"endgame-leaves-bag,omitempty" json:"endgameLeavesBag"`
	// TableMB is the memory for the table those endgames share, in MB
	// (0: by the machine's memory, config.SimTableMB), from the app's
	// engine settings.
	TableMB int `yaml:"-" json:"-"`
	// Infer reads the opponent's leave from their last play first, with
	// InferBudget mini-sims (0: 1,000; with InferTime alone, as many as
	// fit in it), InferTime a cap on it, and deals their racks from the
	// read; Carry weighs the read by the read of their play before (a
	// two-turn read, 0 none, 1 at its word), with at least CarryBag tiles
	// in the bag. InferTau pins the read's temperature (0: by the bag),
	// InferTauCap caps it (nil: the engine's), InferIterations are a
	// mini-sim's (0: 200): a read made on its own, simmed from.
	Infer           bool     `yaml:"infer" json:"infer"`
	InferBudget     int      `yaml:"infer-budget" json:"inferBudget"`
	InferTime       float64  `yaml:"infer-time" json:"inferTime"`
	Carry           float64  `yaml:"carry" json:"carry"`
	CarryBag        int      `yaml:"carry-bag,omitempty" json:"carryBag"`
	InferTau        float64  `yaml:"infer-tau,omitempty" json:"inferTau"`
	InferTauCap     *float64 `yaml:"infer-tau-cap,omitempty" json:"inferTauCap"`
	InferIterations int      `yaml:"infer-iterations,omitempty" json:"inferIterations"`
	// MatchPlayed sims the move the record makes there as much as the
	// leader, on the same luck, as a play matched (SimExtra) is; nil (as
	// settings saved before it say) is yes.
	MatchPlayed *bool `yaml:"match-played,omitempty" json:"matchPlayed"`
	// OppRack are tiles known to be on the opponent's rack (for a sim, not
	// kept).
	OppRack string `yaml:"-" json:"oppRack"`
	// LastRead deals the opponent's racks from the Inference panel's read
	// of the position (the engine's last `go infer`), not reading again;
	// the read's settings above are then its, and OppRack is ignored.
	LastRead bool `yaml:"-" json:"lastRead"`
}

// SimPlay is a play as the sim last reported it: its win % and equity,
// with their standard errors, its rollouts, and by ply after it (the
// opponent's reply first) what the rollouts' moves scored and how often
// they were bingos.
type SimPlay struct {
	Move     GenMove  `json:"move"`
	Win      float64  `json:"win"`
	WinSE    float64  `json:"winSE"`
	Equity   float64  `json:"equity"`
	EquitySE float64  `json:"equitySE"`
	Iters    int      `json:"iters"`
	Plies    []SimPly `json:"plies"`
	// Matched: simmed as much as the leader, on the same luck (the
	// engine's `also`).
	Matched bool `json:"matched"`
	// Endgames are the rollouts that reached an empty bag and were scored
	// by an endgame search, EndgameWin their win %; RolloutMs the time
	// the play's rollouts took, added up over threads. 0 where the engine
	// doesn't say.
	Endgames   int     `json:"endgames"`
	EndgameWin float64 `json:"endgameWin"`
	RolloutMs  float64 `json:"rolloutMs"`
	// Exact: the play empties the bag and is scored by every endgame it
	// can lead to, so its win % and equity have no sampling error. Of
	// those endgames: how many, how many it loses and ties, and the
	// chance (%) the deal leads to a loss or a tie.
	Exact         bool    `json:"exact"`
	ExactEndgames int     `json:"exactEndgames"`
	ExactLost     int     `json:"exactLost"`
	ExactTied     int     `json:"exactTied"`
	ExactLostPct  float64 `json:"exactLostPct"`
	ExactTiedPct  float64 `json:"exactTiedPct"`
}

// SimExtra is a play of the user's to sim besides the best (in the
// engine's notation, as GenMove.Siu names it); Match sims it as much as
// the leader, on the same luck (the engine's `also`: topped up to the
// most sampled play's rollouts when the sim ends, but for a stop).
type SimExtra struct {
	Siu   string `json:"siu"`
	Match bool   `json:"match"`
}

// SimPly is what the rollouts' moves at a ply after a play scored, on
// average and their standard deviation, and how often they were bingos
// (a %).
type SimPly struct {
	Score float64 `json:"score"`
	Stdev float64 `json:"stdev"`
	Bingo float64 `json:"bingo"`
	// Iters are the rollouts that reached the ply (0: the engine doesn't
	// say): fewer than the play's when rollouts end early, at the game's
	// end or past an endgame search's line. Searched: those that reached
	// it along such a line, the moves the search found after the bag
	// emptied.
	Iters    int `json:"iters"`
	Searched int `json:"searched"`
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
	// After a first round of rollouts, the sim searches every endgame of
	// the plays that empty the bag still in the running (EnumJobs /
	// EnumPerPlay of the EnumEmptying that empty it): EnumSearched of
	// EnumJobs so far (0 of 0 when it doesn't), EnumPerPlay endgames for
	// each of those plays; EnumRunning while it does, the rollouts
	// waiting.
	EnumSearched int  `json:"enumSearched"`
	EnumJobs     int  `json:"enumJobs"`
	EnumPerPlay  int  `json:"enumPerPlay"`
	EnumEmptying int  `json:"enumEmptying"`
	EnumRunning  bool `json:"enumRunning"`
	// RolloutMs is the time since the rollouts started (after a read or an
	// enumeration of endgames), which their speed (Nodes) is measured over;
	// 0 before, or from an engine that doesn't say.
	RolloutMs int `json:"rolloutMs"`
	// Rollouts are every play's rollouts, and Threads the threads the sim
	// ran on, once it's done (0: the engine doesn't say).
	Rollouts int `json:"rollouts"`
	Threads  int `json:"threads"`
	// A sim that reads the opponent's leave first: Infer, and Reading
	// while it does; then what it read (Read), or why it didn't (NoRead),
	// its racks then dealt at random.
	Infer   bool         `json:"infer"`
	Reading bool         `json:"reading"`
	Read    *ReadSummary `json:"read"`
	NoRead  string       `json:"noRead"`
}

// sim is the sim running, or the last one: the position it simmed, and
// the engine's searches before it (its results last until the next).
type sim struct {
	mu     sync.Mutex
	u      SimUpdate
	batch  []SimPlay
	moves  map[string]GenMove
	cancel context.CancelFunc
	done   chan struct{}
	g      *game.Game
	plies  map[string][]siuengine.SimPly
	uses   int
	// matched are the plays simmed as much as the leader.
	matched map[string]bool
	// readLines are the read's lines, if it read first.
	readLines []string
}

// Cores is the number of cores, which a sim uses all of by default.
func (s *GameService) Cores() int { return runtime.NumCPU() }

// Sim starts a sim of the position after turns of the line shown, which
// must know the rack on turn; a sim running stops first.
func (s *GameService) Sim(turns int, st SimSettings, extra []SimExtra) (*SimUpdate, error) {
	g, sess, err := s.at(turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	es := s.engineSettings()
	st.Threads, st.TableMB = own(st.Threads, es.Threads), own(st.TableMB, es.SimTableMB)
	s.StopSim()
	s.StopEndgame()
	s.StopInfer()
	s.StopPeg()
	s.usedEngine()
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	if st.searchesEndgames() {
		mb := st.TableMB
		if mb <= 0 {
			mb = config.SimTableMB()
		}
		if err := s.engine.setTableMB(e, mb); err != nil {
			return nil, err
		}
	}
	made := playedMove(sess.History().Events, g, turns)
	all, err := e.ListMoves(g, made)
	if err != nil {
		return nil, err
	}
	n := st.Candidates
	if n <= 0 {
		n = 100
	}
	var readCGP string
	if st.LastRead {
		if readCGP, err = s.readToSim(turns, sess.Line().ID, readPosition(g, sess, turns)); err != nil {
			return nil, err
		}
		if u := s.InferState(); u != nil {
			s.emitInfer(*u)
		}
		st.Infer, st.OppRack = false, ""
	}
	cgp, args, err := simLine(g, st)
	if err != nil {
		return nil, err
	}
	if st.LastRead {
		// The read's position, word for word, as the engine keeps the read
		// for.
		cgp = readCGP
		args += " lastread"
	}
	ld := g.Rules().LetterDistribution()
	sm := &sim{moves: map[string]GenMove{}, done: make(chan struct{}), g: g, plies: map[string][]siuengine.SimPly{}, matched: map[string]bool{}}
	// The best by static equity, then the move played and the user's
	// plays; those matched to the leader are the engine's `also`.
	var only, also []string
	add := func(m *move.Move, match bool) {
		siu := siuengine.MoveToSIU(m, g.Board(), g.Alphabet())
		if _, ok := sm.moves[siu]; !ok {
			sm.moves[siu] = genMove(m, g.Board(), ld)
			if !match {
				only = append(only, siu)
			}
		}
		if match && !sm.matched[siu] {
			sm.matched[siu] = true
			also = append(also, siu)
			only = slices.DeleteFunc(only, func(o string) bool { return o == siu })
		}
	}
	for _, m := range all[:min(n, len(all))] {
		add(m, false)
	}
	if made != nil {
		add(made, st.MatchPlayed == nil || *st.MatchPlayed)
	}
	for _, x := range extra {
		m, err := siuengine.MoveFromSIU(g, x.Siu)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", x.Siu, err)
		}
		add(m, x.Match)
	}
	s.mu.Lock()
	s.simID++
	sm.uses = s.engineUses
	sm.u = SimUpdate{ID: s.simID, Line: sess.Line().ID, Turn: turns, Running: true, BAI: st.Stop != "", Stop: st.Stop, Infer: st.Infer || st.LastRead, Reading: st.Infer}
	s.sim = sm
	s.mu.Unlock()
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, err
	}
	line := fmt.Sprintf("go sim seed %d top %d%s", frand.Uint64n(1<<62), len(sm.moves), args)
	if len(only) > 0 {
		line += " only " + strings.Join(only, " ")
	}
	if len(also) > 0 {
		line += " also " + strings.Join(also, " ")
	}
	ctx, cancel := context.WithCancel(context.Background())
	sm.cancel = cancel
	if st.Infer {
		// The engine says nothing while it reads: the time, once a second,
		// until the read's lines come.
		start := time.Now()
		go func() {
			tick := time.NewTicker(time.Second)
			defer tick.Stop()
			for {
				select {
				case <-sm.done:
					return
				case <-tick.C:
					sm.mu.Lock()
					reading := sm.u.Reading
					if reading {
						sm.u.Ms = int(time.Since(start).Milliseconds())
					}
					u := sm.update()
					sm.mu.Unlock()
					if !reading {
						return
					}
					s.emit(u)
				}
			}
		}()
	}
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
		sm.u.Reading = false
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
		sm.u.EnumSearched, _ = strconv.Atoi(field(f, "enumsearches"))
		sm.u.EnumJobs, _ = strconv.Atoi(field(f, "enumjobs"))
		sm.u.EnumPerPlay, _ = strconv.Atoi(field(f, "enumendgames"))
		sm.u.EnumEmptying, _ = strconv.Atoi(field(f, "enumemptying"))
		sm.u.EnumRunning = field(f, "enumrunning") == "1"
		sm.u.RolloutMs, _ = strconv.Atoi(field(f, "rolloutms"))
	case len(f) >= 3 && f[0] == "info" && (f[1] == "infer" || f[1] == "infer-carry"):
		// The read's lines come once it's done, the sim starting.
		sm.readLines = append(sm.readLines, l)
		r := siuengine.ReadInfer(sm.readLines, sm.g.Alphabet(), nil)
		sm.u.Reading = false
		sm.u.Read = summarize(r)
		sm.u.NoRead = ""
		if sm.u.Read == nil && r.Skipped != "" {
			sm.u.NoRead = noRead(r.Skipped)
		}
		return sm.update(), true
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "status":
		sm.flush()
		sm.u.Reading = false
		sm.u.Status = f[3]
		if st, ok := siuengine.FinalSimStatus([]string{l}); ok {
			sm.u.Rollouts, sm.u.Threads = int(st.Rollouts), st.Threads
			if st.TimeMs > 0 {
				sm.u.Ms = int(st.TimeMs)
			}
			if st.Nodes > 0 {
				sm.u.Nodes = int(st.Nodes)
			}
			if st.RolloutMs > 0 {
				sm.u.RolloutMs = int(st.RolloutMs)
			}
		}
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "move":
		if p, ok := siuengine.ParseSimPlay(l); ok {
			if gm, ok := sm.moves[p.Move]; ok {
				sp := SimPlay{Move: gm, Win: p.WinPct, WinSE: p.WinPctSE, Equity: p.Equity, EquitySE: p.EquitySE, Iters: p.Iters, Matched: sm.matched[p.Move],
					Endgames: p.EndgameRollouts, EndgameWin: p.EndgameWinPct, RolloutMs: p.RolloutMs, Exact: p.Exact,
					ExactEndgames: p.ExactEndgames, ExactLost: p.ExactLost, ExactTied: p.ExactTied, ExactLostPct: p.ExactLostPct, ExactTiedPct: p.ExactTiedPct}
				for _, pl := range p.Plies {
					sp.Plies = append(sp.Plies, SimPly{Score: pl.Score, Stdev: pl.Stdev, Bingo: pl.BingoPct, Iters: pl.Iters, Searched: pl.Searched})
				}
				sm.batch = append(sm.batch, sp)
				sm.plies[p.Move] = p.Plies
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
	fmt.Fprintf(&b, " leaves %d", b01(st.searchesEndgames()))
	if st.searchesEndgames() {
		fmt.Fprintf(&b, " leafbag %d leafenum %d", leafBag(st.EndgameLeavesBag), defaultLeafEnum)
	}
	if st.Infer {
		b.WriteString(" useinference")
		// A budget, else a time alone (as many mini-sims as fit), else
		// the app's 1,000.
		switch {
		case st.InferBudget > 0:
			fmt.Fprintf(&b, " inferbudget %d", st.InferBudget)
		case st.InferTime <= 0:
			fmt.Fprintf(&b, " inferbudget %d", defaultInferBudget)
		}
		if st.InferTime > 0 {
			fmt.Fprintf(&b, " infertime %d", int64(st.InferTime*1000))
		}
		if st.InferTau > 0 {
			fmt.Fprintf(&b, " infertau %g", st.InferTau)
		}
		if st.InferTauCap != nil {
			fmt.Fprintf(&b, " infertaucap %g", max(*st.InferTauCap, 0))
		}
		if st.InferIterations > 0 {
			fmt.Fprintf(&b, " inferiterations %d", st.InferIterations)
		}
		if st.Carry > 0 {
			fmt.Fprintf(&b, " carry %g", st.Carry)
			if st.CarryBag > 0 {
				fmt.Fprintf(&b, " carrybag %d", st.CarryBag)
			}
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

// usedEngine counts a search of the engine's, which ends the last sim's
// results.
func (s *GameService) usedEngine() {
	s.mu.Lock()
	s.engineUses++
	s.mu.Unlock()
}

// simResults reads the last sim's results, which the engine keeps until
// its next search, once the sim is over.
func (s *GameService) simResults() (*simstats.SimStats, *sim, error) {
	r, sm, err := s.engineResults()
	if err != nil {
		return nil, nil, err
	}
	return simstats.NewEngineSimStats(r, sm.g), sm, nil
}

// engineResults are the last sim's results as the engine answers them.
func (s *GameService) engineResults() (*siuengine.SimResults, *sim, error) {
	s.mu.Lock()
	sm, uses := s.sim, s.engineUses
	s.mu.Unlock()
	if sm == nil {
		return nil, nil, errors.New("there's no sim")
	}
	sm.mu.Lock()
	running := sm.u.Running
	sm.mu.Unlock()
	if running {
		return nil, nil, errors.New("the sim is still running: its details come once it stops")
	}
	if sm.uses != uses {
		return nil, nil, errors.New("the engine has searched since the sim, so its details are gone: sim again")
	}
	e, err := s.engine.get()
	if err != nil {
		return nil, nil, err
	}
	r := &siuengine.SimResults{Engine: e, Game: sm.g, Plies: func(m *move.Move) ([]siuengine.SimPly, bool) {
		sm.mu.Lock()
		defer sm.mu.Unlock()
		p, ok := sm.plies[siuengine.MoveToSIU(m, sm.g.Board(), sm.g.Alphabet())]
		return p, ok
	}}
	return r, sm, nil
}

// ScoreCount is how many of a ply's moves scored Score.
type ScoreCount struct {
	Score int `json:"score"`
	Count int `json:"count"`
}

// SimScores are the scores of the rollouts' moves at a ply after a play
// (named in the engine's notation; 0 the opponent's reply, 1 the
// player's next move), lowest first, and the bingos among them.
func (s *GameService) SimScores(siu string, ply int) ([]ScoreCount, error) {
	r, _, err := s.engineResults()
	if err != nil {
		return nil, err
	}
	counts, err := r.Scores(siuengine.ShellDescription(siu), ply)
	if err != nil {
		return nil, err
	}
	out := make([]ScoreCount, 0, len(counts))
	for sc, n := range counts {
		out = append(out, ScoreCount{Score: sc, Count: n})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Score < out[j].Score })
	return out, nil
}

// SimLanes are the rows and columns the rollouts' moves at a ply after a
// play were made in, most first.
func (s *GameService) SimLanes(siu string, ply int) (*simstats.LaneStats, error) {
	st, _, err := s.simResults()
	if err != nil {
		return nil, err
	}
	return st.CalculateLaneStats(siuengine.ShellDescription(siu), ply)
}

// TileChance is the chance a tile is on the opponent's rack (at least
// one, as a percentage), and how many they hold on average.
type TileChance struct {
	Letter   string  `json:"letter"`
	Chance   float64 `json:"chance"`
	Expected float64 `json:"expected"`
}

// SimTiles are the chances of the tiles on the opponent's rack, in the
// alphabet's order, over the racks the sim drew for them (after a read,
// drawn as the read weighs their leave), and how many racks.
func (s *GameService) SimTiles() ([]TileChance, int, error) {
	r, sm, err := s.engineResults()
	if err != nil {
		return nil, 0, err
	}
	present, count, racks, err := r.Tiles()
	if err != nil {
		return nil, 0, err
	}
	if racks == 0 {
		return nil, 0, nil
	}
	var out []TileChance
	for ml := range tilemapping.MaxAlphabetSize {
		l := tilemapping.MachineLetter(ml)
		n, ok := present[l]
		if !ok {
			continue
		}
		out = append(out, TileChance{
			Letter:   l.UserVisible(sm.g.Alphabet(), false),
			Chance:   100 * float64(n) / float64(racks),
			Expected: float64(count[l]) / float64(racks),
		})
	}
	return out, racks, nil
}

// SimHeat is where the rollouts' moves at a ply after a play put tiles:
// row by row, how many put one on each square, and the most on one.
type SimHeat struct {
	Dim    int   `json:"dim"`
	Counts []int `json:"counts"`
	Max    int   `json:"max"`
}

// SimHeatmap is the last sim's heat map of the moves at a ply after a play
// (named in the engine's notation): 0 the opponent's reply, 1 the
// player's next move.
func (s *GameService) SimHeatmap(siu string, ply int) (*SimHeat, error) {
	if ply != 0 && ply != 1 {
		return nil, errors.New("the heat maps are of the reply and the next move")
	}
	st, sm, err := s.simResults()
	if err != nil {
		return nil, err
	}
	h, err := st.CalculateHeatmap(siuengine.ShellDescription(siu), ply)
	if err != nil {
		return nil, err
	}
	dim := sm.g.Board().Dim()
	out := &SimHeat{Dim: dim}
	for _, row := range h.Squares() {
		for _, sq := range row {
			out.Counts = append(out.Counts, sq.Hits())
			out.Max = max(out.Max, sq.Hits())
		}
	}
	return out, nil
}

// SimPlayStats are the last sim's stats of what follows a play (named in
// the engine's notation): the opponent's likeliest and best-scoring
// replies, the player's likeliest next moves with the tiles they need,
// and how often each bingos.
func (s *GameService) SimPlayStats(siu string) (*simstats.PlayStats, error) {
	st, _, err := s.simResults()
	if err != nil {
		return nil, err
	}
	return st.CalculatePlayStatsData(siuengine.ShellDescription(siu))
}

// MoveAt is a move of the player on turn after turns of the line shown, as
// a listed move is (its notation, score, leave and tiles), to sim: a play
// at coords ("8D" across, "D8" down) of word ("." for a tile on the
// board, a blank in lower case), an exchange of tiles, or a pass. The
// rack on turn (its known tiles topped up at random) must hold it.
func (s *GameService) MoveAt(turns int, kind, coords, word, tiles string) (*GenMove, error) {
	g, _, err := s.at(turns)
	if err != nil {
		return nil, err
	}
	m, err := makeMove(g, kind, coords, word, tiles)
	if err != nil {
		return nil, err
	}
	gm := genMove(m, g.Board(), g.Rules().LetterDistribution())
	return &gm, nil
}

// makeMove is a move of the player on turn in g, from their rack: a play
// at coords of word, an exchange of tiles, or a pass (as MoveAt's).
func makeMove(g *game.Game, kind, coords, word, tiles string) (*move.Move, error) {
	p := g.PlayerOnTurn()
	rack := g.RackFor(p)
	switch kind {
	case "play":
		return g.CreateAndScorePlacementMove(strings.ToUpper(coords), word, g.RackLettersFor(p), false)
	case "exchange":
		mw, err := tilemapping.ToMachineWord(strings.ToUpper(tiles), g.Alphabet())
		if err != nil {
			return nil, err
		}
		leave, err := tilemapping.Leave(rack.TilesOn(), mw, false)
		if err != nil {
			return nil, fmt.Errorf("the rack doesn't hold %s", strings.ToUpper(tiles))
		}
		return move.NewExchangeMove(mw, leave, g.Alphabet()), nil
	case "pass":
		return move.NewPassMove(rack.TilesOn(), g.Alphabet()), nil
	}
	return nil, fmt.Errorf("no kind of move %q", kind)
}

// searchesEndgames: the rollouts search the endgames they reach.
func (st SimSettings) searchesEndgames() bool {
	return st.EndgameLeaves && leafBag(st.EndgameLeavesBag) > 0
}

// defaultLeafBag is how full the bag may be, by default, for a sim's
// rollouts to search the endgames they reach: 7, as the game analyzer's.
const defaultLeafBag = 7

// defaultLeafEnum: a play that empties the bag is scored by every endgame
// it can lead to, when there are at most this many (the engine's
// leafenum, as the game analyzer's; zigcore/DECISIONS.md).
const defaultLeafEnum = 1000

// leafBag is a setting's bag for endgame searches: 0 the default's, below
// 0 (the app's 0) none, -1.
func leafBag(n int) int {
	switch {
	case n < 0:
		return -1
	case n == 0:
		return defaultLeafBag
	}
	return n
}
