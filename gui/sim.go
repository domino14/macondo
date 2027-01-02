package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/simstats"
	"github.com/domino14/macondo/siuengine"
)

// The engine sims a position's best plays in the background, and the app
// is told how the sim stands at each of the engine's progress reports
// (once a second) by a "sim" event.

// SimSettings are what a sim does: each number as it says (0 none or no
// limit); the defaults are DefaultSettings'.
type SimSettings struct {
	// Plies are the moves each rollout plays after the play.
	Plies int `yaml:"plies" json:"plies"`
	// Candidates are how many plays are simmed (at least 1): the best by
	// static equity. The move the record makes there is simmed too.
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
	// EndgameLeavesBag searches the endgames rollouts reach, from
	// positions with this many tiles or fewer in the bag (0: none),
	// rather than playing them out statically: much slower with more in
	// the bag (a sim takes about 17 times as long from 3 to 7), and right
	// about 99 times in 100 against exact solves.
	EndgameLeavesBag int `yaml:"endgame-leaves-bag" json:"endgameLeavesBag"`
	// TableMB is the memory for the table those endgames share, in MB
	// (0: by the machine's memory, config.SimTableMB), from the app's
	// engine settings.
	TableMB int `yaml:"-" json:"-"`
	// Infer reads the opponent's leave from their last play first, and
	// deals their racks from the read: InferBudget mini-sims (0: no limit,
	// as many as fit in InferTime), InferTime a cap on it in seconds (0:
	// none; a read needs one or the other). Carry weighs the read by the
	// read of their play before (a two-turn read, 0 none, 1 at its word),
	// with at least CarryBag tiles in the bag. InferTau pins the read's
	// temperature (0: by the tiles in the bag, as the engine has it),
	// InferTauCap caps it (0: no cap), InferIterations are a mini-sim's (at
	// least 1).
	Infer           bool    `yaml:"infer" json:"infer"`
	InferBudget     int     `yaml:"infer-budget" json:"inferBudget"`
	InferTime       float64 `yaml:"infer-time" json:"inferTime"`
	Carry           float64 `yaml:"carry" json:"carry"`
	CarryBag        int     `yaml:"carry-bag" json:"carryBag"`
	InferTau        float64 `yaml:"infer-tau" json:"inferTau"`
	InferTauCap     float64 `yaml:"infer-tau-cap" json:"inferTauCap"`
	InferIterations int     `yaml:"infer-iterations" json:"inferIterations"`
	// UseInferSettings has a sim that reads (Infer) read as the Inference
	// panel does, with its settings in place of those above. The app sends
	// them as Read, for the sim, not kept with its settings.
	UseInferSettings bool           `yaml:"use-infer-settings" json:"useInferSettings"`
	Read             *InferSettings `yaml:"-" json:"read"`
	// MatchPlayed sims the move the record makes there as much as the
	// leader, on the same luck, as a play matched (SimExtra) is.
	MatchPlayed bool `yaml:"match-played" json:"matchPlayed"`
	// OppRack are tiles known to be on the opponent's rack (for a sim, not
	// kept).
	OppRack string `yaml:"-" json:"oppRack"`
	// LastRead deals the opponent's racks from the Inference panel's read
	// of the position (the engine's last `go infer`), not reading again;
	// the read's settings above are then its, and OppRack is ignored.
	LastRead bool `yaml:"-" json:"lastRead"`
	// Compare, in a sim that reads (Infer or LastRead), sims the same
	// plays first with the opponent's racks at random, to show what the
	// read changes (SimUpdate.Baseline).
	Compare bool `yaml:"compare" json:"compare"`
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
	// Baseline, in a sim that compares (SimSettings.Compare), is the sim
	// of the same plays with the opponent's racks at random, run first:
	// Phase is "baseline" while it runs, "" once the sim with the read
	// does.
	Baseline *SimBaseline `json:"baseline"`
	Phase    string       `json:"phase"`
	// Tiles, in a sim that compares, are the chances of the tiles on the
	// opponent's rack over the racks it dealt from the read, once done.
	Tiles []TileChance `json:"tiles"`
}

// SimBaseline is the sim without the read that a sim comparing runs
// first: its plays, how long it took, its rollouts, why it stopped.
type SimBaseline struct {
	Plays    []SimPlay `json:"plays"`
	Ms       int       `json:"ms"`
	Nodes    int       `json:"nodes"`
	Rollouts int       `json:"rollouts"`
	Threads  int       `json:"threads"`
	Status   string    `json:"status"`
	// Tiles are the chances of the tiles on the opponent's rack over the
	// racks it dealt them, once done.
	Tiles []TileChance `json:"tiles"`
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

// reads are the settings of a sim's read: the Inference panel's
// (UseInferSettings), or the sim's own, a mini-sim's plays and plies and
// the refinement rounds then the defaults.
func (st SimSettings) reads() (InferSettings, error) {
	if st.UseInferSettings {
		if st.Read == nil {
			return InferSettings{}, errors.New("a sim that reads as the Inference panel does needs its settings")
		}
		r := *st.Read
		if r.ByTime {
			r.Budget = 0
		}
		return r, nil
	}
	r := *DefaultSettings().Infer
	r.Budget, r.MaxTime = st.InferBudget, st.InferTime
	r.Tau, r.TauCap, r.Iterations = st.InferTau, st.InferTauCap, st.InferIterations
	r.Carry, r.CarryBag = st.Carry, st.CarryBag
	return r, nil
}

// unreadable is whether a sim's read is sure to find nothing to read at g,
// after evts (as the engine's rangefinder check finds): the opponent hasn't
// moved, the bag is empty, their whole rack is known, they played all
// seven tiles (which says nothing of what they kept), or their last move
// was a pass or a phony taken back with no carry to hold an earlier read
// over. A sim that compares with no read then sims once, and says why
// there was no read.
//
// start is the move that led to the position the game starts from, nil if
// it's none known.
func unreadable(g *game.Game, evts []*pb.GameEvent, start *siuengine.LastMove, st SimSettings) bool {
	if g.Bag().TilesRemaining() == 0 {
		return true
	}
	if known, err := tilemapping.ToRackLetters(strings.ToUpper(st.OppRack), g.Alphabet()); err == nil && len(known) >= g.RackSize() {
		return true
	}
	opp := 1 - g.PlayerOnTurn()
	for i := len(evts) - 1; i >= 0; i-- {
		e := evts[i]
		if int(e.PlayerIndex) != opp {
			continue
		}
		switch e.Type {
		case pb.GameEvent_PASS, pb.GameEvent_PHONY_TILES_RETURNED, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
			r, err := st.reads()
			return err == nil && r.Carry <= 0
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			tiles, err := tilemapping.ToMachineLetters(e.PlayedTiles, g.Alphabet())
			if err != nil {
				return false
			}
			played := 0
			for _, t := range tiles {
				if t != 0 {
					played++
				}
			}
			return played >= g.RackSize()
		case pb.GameEvent_EXCHANGE:
			return false
		}
		// A challenge's bonus, a time penalty: the move is before it.
	}
	// They haven't moved since the start: the move that led there is
	// theirs, if the player to move first there is on turn.
	if len(evts) == 0 && start != nil {
		if strings.HasPrefix(start.Move, "ex.") {
			return false
		}
		// None placed: a pass or a phony, with no earlier read to hold over.
		return len(start.Placed) == 0 || len(start.Placed) >= g.RackSize()
	}
	return true // they haven't moved
}

// Cores is the number of cores, which a sim uses all of by default.
func (s *GameService) Cores() int { return engineThreads() }

// Sim starts a sim of the position after turns of the line shown, which
// must know the rack on turn; a sim running stops first.
func (s *GameService) Sim(turns int, st SimSettings, extra []SimExtra) (*SimUpdate, error) {
	g, sess, err := s.at(lookSim, turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	if g.Rules().Variant() == game.VarOMGNums {
		// No reads or endgame searches in OMGNums yet: the opponent's
		// racks are dealt at random, and rollouts play their endgames
		// out.
		st.Infer, st.LastRead, st.Compare, st.EndgameLeavesBag = false, false, false, 0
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
			mb = simTableMB()
		}
		if err := s.engine.setTableMB(e, mb); err != nil {
			return nil, err
		}
	}
	n := st.Candidates
	if n < 1 {
		return nil, errors.New("a sim needs at least one play to sim")
	}
	made := playedMove(sess.History().Events, g, turns)
	all, err := e.ListTopMoves(g, made, n)
	if err != nil {
		return nil, err
	}
	// The sim without the read, run first to compare: its position and
	// its go line's parameters, with no read (the tiles known on the
	// opponent's rack are known, not read).
	compare := st.Compare && (st.LastRead || st.Infer && !unreadable(g, sess.History().Events[:turns], sess.StartMove(), st))
	var baseCGP, baseArgs string
	if compare {
		nr := st
		nr.Infer, nr.LastRead = false, false
		if baseCGP, baseArgs, err = simLine(g, nr); err != nil {
			return nil, err
		}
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
		add(made, st.MatchPlayed)
	}
	for _, x := range extra {
		m, err := siuengine.MoveFromSIU(g, x.Siu)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", x.Siu, err)
		}
		add(m, x.Match)
	}
	// The position of the sim with the read, set once the sim without it
	// (if any) is done; the first one's now, before the sim counts as
	// running: one the engine refuses leaves none.
	setMain := func() error {
		_, err := e.SetPosition(cgp)
		return err
	}
	if !compare {
		err = setMain()
	} else {
		_, err = e.SetPosition(baseCGP)
	}
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	sm.cancel = cancel
	s.mu.Lock()
	s.simID++
	sm.uses = s.engineUses
	sm.u = SimUpdate{ID: s.simID, Line: sess.Line().ID, Turn: turns, Running: true, BAI: st.Stop != "", Stop: st.Stop, Infer: st.Infer || st.LastRead, Reading: st.Infer && !compare}
	if compare {
		sm.u.Phase = "baseline"
		sm.u.Baseline = &SimBaseline{}
	}
	s.sim = sm
	s.mu.Unlock()
	goLine := func(args string) string {
		line := fmt.Sprintf("go sim seed %d top %d%s", frand.Uint64n(1<<62), len(sm.moves), args)
		if len(only) > 0 {
			line += " only " + strings.Join(only, " ")
		}
		if len(also) > 0 {
			line += " also " + strings.Join(also, " ")
		}
		return line
	}
	line := goLine(args)
	// The engine says nothing while it reads: the time, once a second,
	// until the read's lines come.
	ticking := func() {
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
	if !compare && st.Infer {
		ticking()
	}
	go func() {
		defer close(sm.done)
		var err error
		if compare {
			err = s.simBaseline(ctx, e, sm, goLine(baseArgs))
			sm.mu.Lock()
			stopped := ctx.Err() != nil || err != nil
			if !stopped {
				sm.u.Phase = ""
				sm.u.Reading = st.Infer
				sm.u.Ms, sm.u.Nodes, sm.u.RolloutMs = 0, 0, 0
			}
			sm.mu.Unlock()
			if !stopped {
				if err = setMain(); err == nil {
					if st.Infer {
						ticking()
					}
					sm.mu.Lock()
					u := sm.update()
					sm.mu.Unlock()
					s.emit(u)
				}
			}
		}
		if err == nil && ctx.Err() == nil {
			err = e.Stream(ctx, line, "bestmove", func(l string) {
				if u, ok := sm.read(l); ok {
					s.emit(u)
				}
			})
			if compare && err == nil {
				if t, _, terr := dealtTiles(&siuengine.SimResults{Engine: e, Game: g}, g); terr == nil {
					sm.mu.Lock()
					sm.u.Tiles = t
					sm.mu.Unlock()
				}
			}
		}
		sm.mu.Lock()
		sm.flush()
		sm.u.Running = false
		sm.u.Reading = false
		if sm.u.Phase != "" {
			// Stopped before the sim with the read.
			sm.u.Status = "stop"
		}
		if err != nil {
			sm.u.Error = err.Error()
		}
		u := sm.update()
		sm.mu.Unlock()
		s.emit(u)
	}()
	sm.mu.Lock()
	defer sm.mu.Unlock()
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
	hostEmit("sim", u)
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
	if b := sm.u.Baseline; b != nil {
		c := *b
		c.Plays = append([]SimPlay(nil), b.Plays...)
		u.Baseline = &c
	}
	return u
}

// simBaseline runs the sim without the read of a sim comparing (its
// position set), its reports going to sm's Baseline.
func (s *GameService) simBaseline(ctx context.Context, e *siuengine.Engine, sm *sim, line string) error {
	// The same plays, read by a sim of their own.
	bs := &sim{moves: sm.moves, matched: sm.matched, g: sm.g, plies: map[string][]siuengine.SimPly{}}
	copyOut := func() SimUpdate {
		sm.mu.Lock()
		defer sm.mu.Unlock()
		bs.mu.Lock()
		b := bs.u
		bs.mu.Unlock()
		sm.u.Baseline = &SimBaseline{Plays: b.Plays, Ms: b.Ms, Nodes: b.Nodes, Rollouts: b.Rollouts, Threads: b.Threads, Status: b.Status}
		// The sim's status bar counts the sim running.
		sm.u.Ms, sm.u.Nodes, sm.u.RolloutMs = b.Ms, b.Nodes, b.RolloutMs
		return sm.update()
	}
	err := e.Stream(ctx, line, "bestmove", func(l string) {
		if _, ok := bs.read(l); ok {
			s.emit(copyOut())
		}
	})
	bs.mu.Lock()
	bs.flush()
	bs.mu.Unlock()
	copyOut()
	if err != nil {
		return err
	}
	if ctx.Err() == nil {
		// The racks it dealt, before the sim with the read replaces its
		// results.
		if t, _, terr := dealtTiles(&siuengine.SimResults{Engine: e, Game: sm.g}, sm.g); terr == nil {
			sm.mu.Lock()
			sm.u.Baseline.Tiles = t
			sm.mu.Unlock()
		}
	}
	sm.mu.Lock()
	u := sm.update()
	sm.mu.Unlock()
	s.emit(u)
	return nil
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
	if st.Plies < 1 {
		return "", "", errors.New("a sim's rollouts need at least one ply")
	}
	fmt.Fprintf(&b, " depth %d", st.Plies)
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
		fmt.Fprintf(&b, " leafbag %d leafenum %d", st.EndgameLeavesBag, defaultLeafEnum)
	}
	if st.Infer {
		r, err := st.reads()
		if err != nil {
			return "", "", err
		}
		b.WriteString(" useinference")
		// A budget, a time, or both (a budget stopped by the time).
		if r.Budget <= 0 && r.MaxTime <= 0 {
			return "", "", errors.New("a read needs mini-sims or a time limit")
		}
		if r.Budget > 0 {
			fmt.Fprintf(&b, " inferbudget %d", r.Budget)
		}
		if r.MaxTime > 0 {
			fmt.Fprintf(&b, " infertime %d", int64(r.MaxTime*1000))
		}
		if r.Tau < 0 || r.TauCap < 0 {
			return "", "", errors.New("a read's temperature and its cap can't be negative")
		}
		if r.Tau > 0 {
			fmt.Fprintf(&b, " infertau %g", r.Tau)
		}
		fmt.Fprintf(&b, " infertaucap %g", r.TauCap)
		if r.Iterations < 1 || r.Plays < 1 || r.Plies < 1 {
			return "", "", errors.New("a read's mini-sims need at least one iteration, play and ply")
		}
		fmt.Fprintf(&b, " inferiterations %d inferplays %d inferplies %d inferrounds %d", r.Iterations, r.Plays, r.Plies, max(r.Rounds, 0))
		if r.Carry > 0 {
			fmt.Fprintf(&b, " carry %g", r.Carry)
			if r.CarryBag > 0 {
				fmt.Fprintf(&b, " carrybag %d", r.CarryBag)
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
	return dealtTiles(r, sm.g)
}

// dealtTiles are the chances of the tiles on the opponent's rack over the
// racks the engine's last sim dealt them, and how many racks.
func dealtTiles(r *siuengine.SimResults, g *game.Game) ([]TileChance, int, error) {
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
			Letter:   l.UserVisible(g.Alphabet(), false),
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
// and how often each bingos. The lists hold every such move the engine
// kept; the frontend shows a part at a time.
func (s *GameService) SimPlayStats(siu string) (*simstats.PlayStats, error) {
	st, _, err := s.simResults()
	if err != nil {
		return nil, err
	}
	return st.CalculateFullPlayStats(siuengine.ShellDescription(siu))
}

// MoveAt is a move of the player on turn after turns of the line shown, as
// a listed move is (its notation, score, leave and tiles), to sim: a play
// at coords ("8D" across, "D8" down) of word ("." for a tile on the
// board, a blank in lower case), an exchange of tiles, or a pass. The
// rack on turn (its known tiles topped up at random) must hold it.
func (s *GameService) MoveAt(turns int, kind, coords, word, tiles string) (*GenMove, error) {
	g, _, err := s.at(lookMoves, turns)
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
func (st SimSettings) searchesEndgames() bool { return st.EndgameLeavesBag > 0 }

// defaultLeafEnum: a play that empties the bag is scored by every endgame
// it can lead to, when there are at most this many (the engine's
// leafenum, as the game analyzer's; zigcore/DECISIONS.md).
const defaultLeafEnum = 1000

// analyzerLeafBag is a setting's bag for a game analysis's endgame
// searches, as gameanalysis has it: 0, none, is below 0 there (its 0 is
// the engine's default).
func analyzerLeafBag(n int) int {
	if n <= 0 {
		return -1
	}
	return n
}
