package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/word-golib/tilemapping"
)

// The pre-endgame: with a few tiles in the bag, the engine values each play
// over every order the bag's tiles could come out in, solving the endgame
// each leads to. The app is told how the search stands once a second and
// at each depth it finishes, by a "peg" event, and gets each play's
// orderings at the end. An eventuality explains one play and one ordering.

// The bag sizes the pre-endgame is offered for (it is slow past a few), and
// those it is offered first for, before a sim.
const (
	pegMaxBag      = 6
	pegPromotedBag = 2
)

// PegSettings are what a pre-endgame search does: each number as it says;
// the defaults are DefaultSettings'.
type PegSettings struct {
	// Model is how the turns after a play are played: "" or pessimistic
	// (the opponent knows the bag, and replies as badly for us as they
	// can), or practical (both sides solve the pre-endgame from what they
	// can see; their tied plays are each as likely).
	Model string `yaml:"model" json:"model"`
	// Plies are how deep each endgame is searched (at least 1); past them
	// it is played out greedily.
	Plies int `yaml:"plies" json:"plies"`
	// MaxTime stops it after this many seconds, with the best it found.
	MaxTime float64 `yaml:"max-time" json:"maxTime"`
	// Threads are the threads it runs on (0: every core), from the app's
	// engine settings (settings.go).
	Threads int `yaml:"-" json:"-"`
	// MaxTilesLeft: only plays leaving at most this many tiles in the bag
	// (0: only plays that empty it; -1: all).
	MaxTilesLeft int `yaml:"max-tiles-left" json:"maxTilesLeft"`
	// Nested: how many of our later turns with tiles still in the bag are
	// solved (-1: all). The practical model solves them all.
	Nested int `yaml:"nested" json:"nested"`
	// SkipDeepPass: at those later turns, our pass (and the opponent's,
	// practical) is tried only right after the opponent's (or when it's our only move): faster where plays
	// leave tiles in the bag, and it can miss a pass that wins.
	SkipDeepPass bool `yaml:"skip-deep-pass" json:"skipDeepPass"`
	// Cutoff stops a play once it can't be the best (the plays it doesn't
	// stop have the same results); SkipLoss at its first loss; NoTiebreak
	// skips the spread tiebreak between plays that win as often.
	Cutoff     bool `yaml:"early-cutoff" json:"cutoff"`
	SkipLoss   bool `yaml:"skip-loss" json:"skipLoss"`
	NoTiebreak bool `yaml:"no-tiebreak" json:"noTiebreak"`
	// NoID solves only at Plies, rather than at 1, 2, ... Plies plies (each
	// depth ranking the plays for the next's cutoffs, and an answer when
	// stopped): the engine's `id`, sent unless NoID. One play's one order
	// of the bag is always solved so.
	NoID bool `yaml:"no-id" json:"noID"`
	// EndgameID searches each endgame inside at 1, 2, ... Plies plies
	// (the engine's `endgameid`), rather than at Plies alone, as Macondo's
	// Go solver did. The results are the same; the time isn't.
	EndgameID bool `yaml:"endgame-id" json:"endgameID"`
	// TableMB is the memory for the endgames' table, in MB (0: the app's
	// default), from the app's engine settings.
	TableMB int `yaml:"-" json:"-"`
	// OnlyPinned solves only the user's pinned plays (and the one played).
	OnlyPinned bool `yaml:"-" json:"onlyPinned"`
	// OppRack are tiles known to be on the opponent's rack (for a search,
	// not saved).
	OppRack string `yaml:"-" json:"oppRack"`
	// Eventuality, for a search of one play (OnlyPinned, one pinned or
	// played): only this order of the bag (its tiles in the order they are
	// drawn) is solved and explained (PegExplainOne; for a search, not
	// saved).
	Eventuality string `yaml:"-" json:"eventuality"`
	// SkipPlayed leaves out the move played here, solved otherwise with
	// the user's plays (for a search, not saved).
	SkipPlayed bool `yaml:"-" json:"skipPlayed"`
}

// PegOutcome is the result of a play for one order of the bag: Ours are
// the tiles the play draws (any order: they all go to our rack), Then the
// tiles left in the bag after them, in the order they come out. Count is
// how many orderings it stands for (the bag's duplicate tiles, our draws'
// orders, and tiles nobody draws), Draw one of them in full, to explain.
// Result is win, draw or loss, or mixed where it depends on which of their
// tied plays the players make (the practical model); Win, Tie and Loss are
// the chances of each.
type PegOutcome struct {
	Ours   string  `json:"ours"`
	Then   string  `json:"then"`
	Result string  `json:"result"`
	Win    float64 `json:"win"`
	Tie    float64 `json:"tie"`
	Loss   float64 `json:"loss"`
	Count  int     `json:"count"`
	Draw   string  `json:"draw"`
}

// PegTile is how a play does when it draws a tile: the orderings in which
// it draws one won, drawn and lost.
type PegTile struct {
	Tile   string  `json:"tile"`
	Wins   float64 `json:"wins"`
	Draws  float64 `json:"draws"`
	Losses float64 `json:"losses"`
}

// PegPlay is a play's result: its points over the orderings (a win 1, a
// draw half), the orderings it won, drew and lost (sums of chances, with
// the practical model), its average spread
// (when tiebroken), or that it was cut off. Pinned: the user's, or the
// one played.
type PegPlay struct {
	Move      GenMove      `json:"move"`
	Points    float64      `json:"points"`
	Wins      float64      `json:"wins"`
	Draws     float64      `json:"draws"`
	Losses    float64      `json:"losses"`
	Spread    float64      `json:"spread"`
	HasSpread bool         `json:"hasSpread"`
	Cut       bool         `json:"cut"`
	Pinned    bool         `json:"pinned"`
	Outcomes  []PegOutcome `json:"outcomes"`
	Tiles     []PegTile    `json:"tiles"`
}

// PegUpdate is how a pre-endgame search stands: of which position, whether
// it's running, its time, the endgames solved, the depth finished and the
// best play then, and every play's results, best first: at the end, and
// while it runs those of the last depth finished (Prelim, without their
// orderings).
type PegUpdate struct {
	ID      int    `json:"id"`
	Line    int    `json:"line"`
	Turn    int    `json:"turn"`
	Running bool   `json:"running"`
	Error   string `json:"error"`
	Ms      int    `json:"ms"`
	// Endgames solved so far.
	Endgames int `json:"endgames"`
	// Depth is the depth last finished, Best its best play and Points
	// its points; Plies the depth asked for.
	Depth  int     `json:"depth"`
	Best   string  `json:"best"`
	Points float64 `json:"points"`
	Plies  int     `json:"plies"`
	// Status is done, movetime or stopped once it ends; Orderings the
	// orderings of the bag each play is valued over.
	Status string `json:"status"`
	// Model is the model solved with (PegSettings.Model).
	Model     string    `json:"model"`
	Orderings int       `json:"orderings"`
	InBag     int       `json:"inBag"`
	Plays     []PegPlay `json:"plays"`
	// While it runs, from the engine's progress reports: Searching is the
	// depth being solved, Stage its solve or the tiebreak after it, and
	// of the stage's jobs (Unit: plays, orderings or replies, each a
	// different share of the work), Done are done of Total (0: none
	// shared out yet).
	Searching int    `json:"searching"`
	Stage     string `json:"stage"`
	Done      int    `json:"done"`
	Total     int    `json:"total"`
	Unit      string `json:"unit"`
	// Prelim: the plays are a depth's before the last, the search running.
	Prelim bool `json:"prelim"`
	// Same: a progress report, without the plays, which are those last
	// sent (thousands of them, at times: sent once a depth, not each
	// second).
	Same bool `json:"same"`
}

// pegSearch is the pre-endgame running, or the last one.
type pegSearch struct {
	mu     sync.Mutex
	u      PegUpdate
	g      *game.Game
	cgp    string
	st     PegSettings
	plays  []PegPlay
	byMove map[string]int
	// The plays of the depth being read, and of the last depth finished
	// (shown while the search runs).
	pending, prelim []PegPlay
	pinned          map[string]bool
	cancel          context.CancelFunc
	done            chan struct{}
}

// Peg starts a pre-endgame search of the position after turns of the line
// shown: 1 to 6 tiles in the bag, the rack on turn known. pins are the
// user's plays (the engine's notation): always solved and shown, never cut
// off. A search running stops first.
func (s *GameService) Peg(turns int, st PegSettings, pins []string) (*PegUpdate, error) {
	g, sess, err := s.at(lookPeg, turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	inBag := g.Bag().TilesRemaining()
	if inBag == 0 {
		return nil, errors.New("the bag is empty: solve the endgame instead")
	}
	if inBag > pegMaxBag {
		return nil, fmt.Errorf("%d tiles in the bag: a pre-endgame is for %d or fewer", inBag, pegMaxBag)
	}
	es := s.engineSettings()
	st.Threads, st.TableMB = own(st.Threads, es.Threads), own(st.TableMB, es.PegTableMB)
	cgp, args, err := pegLine(g, st)
	if err != nil {
		return nil, err
	}
	// The user's plays and the one played here: solved whatever they leave
	// in the bag, never cut off, always reported.
	ps := &pegSearch{g: g, cgp: cgp, st: st, pinned: map[string]bool{}, done: make(chan struct{})}
	also, err := yourPegPlays(g, sess, turns, pins, st.SkipPlayed)
	if err != nil {
		return nil, err
	}
	for _, siu := range also {
		ps.pinned[siu] = true
	}
	if st.OnlyPinned {
		if len(also) == 0 {
			return nil, errors.New("there are no plays of yours to solve: pin some, or solve them all")
		}
		args += " only " + strings.Join(also, " ")
	} else if len(also) > 0 {
		args += " also " + strings.Join(also, " ")
	}
	s.StopSim()
	s.StopEndgame()
	s.StopInfer()
	s.StopPeg()
	s.usedEngine()
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	if err := s.engine.setTableMB(e, st.TableMB); err != nil {
		return nil, err
	}
	// The position first: one the engine refuses leaves no search running.
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	ps.cancel = cancel
	s.mu.Lock()
	s.simID++
	ps.u = PegUpdate{ID: s.simID, Line: sess.Line().ID, Turn: turns, Running: true, Plies: st.Plies, InBag: inBag, Model: pegModel(st)}
	s.peg = ps
	s.mu.Unlock()
	go func() {
		defer close(ps.done)
		err := e.Stream(ctx, "go peg outcomes"+args, "bestmove", func(l string) {
			if u, ok := ps.read(l); ok {
				s.emitPeg(u)
			}
		})
		ps.mu.Lock()
		ps.u.Running = false
		if err != nil {
			ps.u.Error = err.Error()
		}
		ps.finish()
		u := ps.update()
		ps.mu.Unlock()
		s.emitPeg(u)
	}()
	ps.mu.Lock()
	defer ps.mu.Unlock()
	u := ps.update()
	return &u, nil
}

// playedAt is the move the player on turn made in the position after turns
// (g), as the record has it: nil if the record has none there. A challenge
// that cost the turn is the pass it amounts to.
func playedAt(g *game.Game, sess *session.Session, turns int) *move.Move {
	evts := sess.History().Events
	if turns >= len(evts) || int(evts[turns].PlayerIndex) != g.PlayerOnTurn() {
		return nil
	}
	switch evts[turns].Type {
	case pb.GameEvent_TILE_PLACEMENT_MOVE, pb.GameEvent_EXCHANGE, pb.GameEvent_PASS:
		if m, err := game.MoveFromEvent(evts[turns], g.Alphabet(), g.Board()); err == nil {
			return m
		}
	case pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
		return move.NewPassMove(g.RackFor(g.PlayerOnTurn()).TilesOn(), g.Alphabet())
	}
	return nil
}

// yourPegPlays are the plays of the position after turns that are the
// user's (the engine's notation, each once): the one played there, if the
// player on turn made it (and skipPlayed doesn't leave it out), and the
// pinned ones (pins).
func yourPegPlays(g *game.Game, sess *session.Session, turns int, pins []string, skipPlayed bool) ([]string, error) {
	var out []string
	seen := map[string]bool{}
	add := func(m *move.Move) {
		siu := siuengine.MoveToSIU(m, g.Board(), g.Alphabet())
		if !seen[siu] {
			seen[siu] = true
			out = append(out, siu)
		}
	}
	if m := playedAt(g, sess, turns); m != nil && !skipPlayed {
		add(m)
	}
	for _, p := range pins {
		m, err := siuengine.MoveFromSIU(g, p)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		add(m)
	}
	return out, nil
}

// StopPeg stops the pre-endgame running (or an eventuality being
// explained), if any, and waits for it to end: it answers with what it
// solved.
func (s *GameService) StopPeg() {
	s.mu.Lock()
	ps, ev := s.peg, s.pegExplain
	s.mu.Unlock()
	if ev != nil {
		ev()
	}
	if ps == nil || ps.cancel == nil {
		return
	}
	ps.cancel()
	<-ps.done
}

// PegState is the last pre-endgame search's state, nil if there was none.
func (s *GameService) PegState() *PegUpdate {
	s.mu.Lock()
	ps := s.peg
	s.mu.Unlock()
	if ps == nil {
		return nil
	}
	ps.mu.Lock()
	defer ps.mu.Unlock()
	u := ps.update()
	return &u
}

func (s *GameService) pegging() bool {
	u := s.PegState()
	return u != nil && u.Running
}

func (s *GameService) emitPeg(u PegUpdate) {
	if s.onPeg != nil {
		s.onPeg(u)
		return
	}
	hostEmit("peg", u)
}

// PegOrderProgress is how an order of the bag being explained stands, at
// the engine's progress reports (once a second): the order, the time so
// far, the endgames solved, and how far through the depth (Searching of
// Plies) and its work (Done of Total, in Unit, as PegUpdate's); then, once
// the order has emptied the bag, the endgame that decides it (Endgame) and
// the positions it has searched (Nodes).
type PegOrderProgress struct {
	Draw      string `json:"draw"`
	Ms        int    `json:"ms"`
	Endgames  int    `json:"endgames"`
	Searching int    `json:"searching"`
	Plies     int    `json:"plies"`
	Stage     string `json:"stage"`
	Done      int    `json:"done"`
	Total     int    `json:"total"`
	Unit      string `json:"unit"`
	Endgame   bool   `json:"endgame"`
	Nodes     int    `json:"nodes"`
}

func (s *GameService) emitPegOrder(p PegOrderProgress) {
	if s.onPegOrder != nil {
		s.onPegOrder(p)
		return
	}
	hostEmit("peg-order", p)
}

// The models a pre-endgame is solved with (PegSettings.Model).
const (
	pegPessimistic = "pessimistic"
	pegPractical   = "practical"
)

func pegModel(st PegSettings) string {
	if st.Model == "" {
		return pegPessimistic
	}
	return st.Model
}

// pegLine is a pre-endgame's position (the opponent's known tiles on
// their rack) and the parameters of its go line.
func pegLine(g *game.Game, st PegSettings) (string, string, error) {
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
	switch m := pegModel(st); m {
	case pegPessimistic:
	case pegPractical:
		b.WriteString(" model " + m)
	default:
		return "", "", fmt.Errorf("no such way to play the pre-endgame: %q", m)
	}
	plies := st.Plies
	if plies < 1 {
		return "", "", errors.New("a pre-endgame's endgames need at least one ply")
	}
	if plies > 25 {
		return "", "", fmt.Errorf("%d plies is too deep for each endgame", plies)
	}
	fmt.Fprintf(&b, " depth %d", plies)
	if st.MaxTime > 0 {
		fmt.Fprintf(&b, " movetime %d", int64(st.MaxTime*1000))
	}
	if st.Threads > 0 {
		fmt.Fprintf(&b, " threads %d", st.Threads)
	}
	if st.MaxTilesLeft < -1 {
		return "", "", errors.New("plays leaving at most -1 (all) or more tiles in the bag")
	}
	fmt.Fprintf(&b, " maxtilesleft %d", st.MaxTilesLeft)
	if st.Nested < -1 {
		return "", "", errors.New("nested turns: -1 (all) or more")
	}
	if pegModel(st) == pegPessimistic {
		fmt.Fprintf(&b, " nested %d", st.Nested)
	}
	if st.SkipDeepPass {
		b.WriteString(" skipdeeppass")
	}
	if st.Cutoff {
		b.WriteString(" cutoff")
	}
	if st.SkipLoss {
		b.WriteString(" skiploss")
	}
	if st.NoTiebreak {
		b.WriteString(" notiebreak")
	}
	// The engine deepens neither unless asked.
	if !st.NoID {
		b.WriteString(" id")
	}
	if st.EndgameID {
		b.WriteString(" endgameid")
	}
	return cgp, b.String(), nil
}

// read takes one of the engine's lines; at a progress report or a depth
// finished, the update to send.
func (ps *pegSearch) read(l string) (PegUpdate, bool) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	f := strings.Fields(l)
	if len(f) < 3 || f[0] != "info" {
		return PegUpdate{}, false
	}
	atoi := func(k string) int {
		n, _ := strconv.Atoi(field(f, k))
		return n
	}
	switch f[1] {
	case "progress":
		ps.u.Ms = max(ps.u.Ms, atoi("time"))
		ps.u.Endgames = max(ps.u.Endgames, atoi("endgames"))
		if field(f, "total") != "" {
			ps.u.Searching, ps.u.Stage, ps.u.Unit = atoi("searching"), field(f, "stage"), field(f, "unit")
			ps.u.Done, ps.u.Total = atoi("done"), atoi("total")
		}
		// The plays shown change only at a depth's line, which sends them.
		u := ps.u
		u.Prelim, u.Same = len(ps.prelim) > 0, true
		return u, true
	case "peg":
		switch f[2] {
		case "depth":
			// The depth's plays came first: now they're the ones shown.
			ps.prelim, ps.pending = ps.pending, nil
			ps.u.Depth = atoi("depth")
			ps.u.Endgames = max(ps.u.Endgames, atoi("endgames"))
			ps.u.Ms = max(ps.u.Ms, atoi("time"))
			ps.u.Best = ps.describe(field(f, "best"))
			ps.u.Points, _ = strconv.ParseFloat(field(f, "points"), 64)
			return ps.update(), true
		case "status":
			ps.u.Status = f[3]
			ps.u.Depth = atoi("depth")
			ps.u.Endgames = max(ps.u.Endgames, atoi("endgames"))
			ps.u.Ms = max(ps.u.Ms, atoi("time"))
			ps.u.Orderings = atoi("orderings")
		case "move":
			ps.addPlay(f)
		}
	case "outcome":
		ps.addOutcome(f)
	case "pegplay":
		// `info pegplay depth <d> move <m> ...`: as `info peg move <m> ...`.
		if len(f) > 5 && f[2] == "depth" && f[4] == "move" {
			if p, _, ok := ps.play(append([]string{"info", "peg", "move"}, f[5:]...)); ok {
				ps.pending = append(ps.pending, p)
			}
		}
	}
	return PegUpdate{}, false
}

// describe is a move in the engine's notation as the app shows it.
func (ps *pegSearch) describe(siu string) string {
	if ps.g == nil {
		return siu
	}
	m, err := siuengine.MoveFromSIU(ps.g, siu)
	if err != nil {
		return siu
	}
	return describe(m, ps.g.Board())
}

// addPlay reads an `info peg move` line; ps.mu is held.
func (ps *pegSearch) addPlay(f []string) {
	pp, siu, ok := ps.play(f)
	if !ok {
		return
	}
	if ps.byMove == nil {
		ps.byMove = map[string]int{}
	}
	ps.byMove[siu] = len(ps.plays)
	ps.plays = append(ps.plays, pp)
}

// play is the play of an `info peg move` line, and its move as the line
// writes it.
func (ps *pegSearch) play(f []string) (PegPlay, string, bool) {
	p := siuengine.PegPlays([]string{strings.Join(f, " ")})
	if len(p) != 1 {
		return PegPlay{}, "", false
	}
	r := p[0]
	gm := GenMove{Move: r.Move, Siu: r.Move}
	if ps.g != nil {
		if m, err := siuengine.MoveFromSIU(ps.g, r.Move); err == nil {
			gm = genMove(m, ps.g.Board(), ps.g.Rules().LetterDistribution())
		}
	}
	pp := PegPlay{Move: gm, Points: r.Points, Wins: r.Wins, Draws: r.Draws, Losses: r.Losses, HasSpread: r.HasSpread, Cut: r.Cut, Pinned: ps.pinned[r.Move]}
	if n := r.Orderings(); r.HasSpread && n > 0 {
		pp.Spread = float64(r.Spread) / float64(n)
	}
	return pp, r.Move, true
}

// addOutcome reads an `info outcome` line: one ordering's result for a
// play; ps.mu is held. Orderings that differ only in the order the play
// draws its tiles are one: those tiles all go to our rack.
func (ps *pegSearch) addOutcome(f []string) {
	// Past `info outcome`, which names a key too.
	f = f[2:]
	i, ok := ps.byMove[field(f, "move")]
	if !ok {
		return
	}
	parsed := siuengine.PegOutcomes([]string{"info outcome " + strings.Join(f, " ")})
	if len(parsed) != 1 {
		return
	}
	r := parsed[0]
	p := &ps.plays[i]
	p.Outcomes = addPegOutcome(p.Outcomes, pegOutcome(p.Move, field(f, "bag"), r, ps.g))
}

// pegOutcome is an ordering's result for play m, the ordering's tiles in
// the order drawn (bag, "-" for none) read with g's alphabet: those the
// play draws (sorted, as they go to our rack) and those it leaves.
func pegOutcome(m GenMove, bag string, r siuengine.PegOutcome, g *game.Game) PegOutcome {
	draw := bag
	if draw == "-" {
		draw = ""
	}
	tiles := bagTiles(draw, g)
	n := min(pegDrawn(m), len(tiles))
	ours := slices.Clone(tiles[:n])
	slices.Sort(ours)
	return PegOutcome{Ours: strings.Join(ours, ""), Then: strings.Join(tiles[n:], ""), Result: r.Outcome, Win: r.Win, Tie: r.Draw, Loss: r.Loss, Count: r.Count, Draw: draw}
}

// addPegOutcome adds o to a play's outcomes: orderings that differ only in
// the order the play draws its tiles are one, their counts added.
func addPegOutcome(outs []PegOutcome, o PegOutcome) []PegOutcome {
	for k := range outs {
		if q := &outs[k]; q.Ours == o.Ours && q.Then == o.Then {
			q.Count += o.Count
			return outs
		}
	}
	return append(outs, o)
}

// bagTiles is an order of the bag's tiles, a tile each: read with g's
// alphabet, whose tiles of several letters (Catalan's QU) are one; a
// letter each without a game.
func bagTiles(draw string, g *game.Game) []string {
	if g != nil {
		if mls, err := tilemapping.ToMachineLetters(draw, g.Alphabet()); err == nil {
			out := make([]string, len(mls))
			for i, ml := range mls {
				out[i] = ml.UserVisible(g.Alphabet(), false)
			}
			return out
		}
	}
	return strings.Split(draw, "")
}

// pegDrawn is how many tiles a play draws from the bag: the tiles it
// places (an exchange draws as many as it throws back, but a pre-endgame
// has too few in the bag to exchange).
func pegDrawn(m GenMove) int {
	if m.Kind != "play" {
		return 0
	}
	n := 0
	for _, r := range m.Word {
		if r != '.' {
			n++
		}
	}
	return n
}

// finish is the plays' tile summaries once every outcome is in; ps.mu is
// held.
func (ps *pegSearch) finish() {
	for i := range ps.plays {
		p := &ps.plays[i]
		p.Tiles = pegTiles(p.Outcomes)
	}
}

// pegTiles is how a play does by each tile it draws, from its outcomes:
// the orderings in which it draws one won, drawn and lost.
func pegTiles(outs []PegOutcome) []PegTile {
	counts := map[rune]*PegTile{}
	var order []rune
	for _, o := range outs {
		seen := map[rune]bool{}
		for _, t := range o.Ours {
			if seen[t] {
				continue
			}
			seen[t] = true
			c := counts[t]
			if c == nil {
				c = &PegTile{Tile: string(t)}
				counts[t] = c
				order = append(order, t)
			}
			c.Wins += o.Win * float64(o.Count)
			c.Draws += o.Tie * float64(o.Count)
			c.Losses += o.Loss * float64(o.Count)
		}
	}
	slices.Sort(order)
	var tiles []PegTile
	for _, t := range order {
		tiles = append(tiles, *counts[t])
	}
	return tiles
}

func (ps *pegSearch) update() PegUpdate {
	u := ps.u
	if !ps.u.Running {
		u.Plays = slices.Clone(ps.plays)
	} else if len(ps.prelim) > 0 {
		u.Plays = slices.Clone(ps.prelim)
		u.Prelim = true
	}
	return u
}

// PegStep is a move of an eventuality's explanation, and whose it is (0
// the player on turn, 1 the opponent).
type PegStep struct {
	Move   GenMove `json:"move"`
	Player int     `json:"player"`
}

// PegLater is a later turn of ours with tiles still in the bag, in an
// eventuality's explanation: the racks and the bag as they stand, the tiles
// we can't see, the play chosen across the orderings we can't tell apart
// (Verdict: its result over them), each of those orderings' results, and
// the opponent's reply.
type PegLater struct {
	Depth     int               `json:"depth"`
	Rack      string            `json:"rack"`
	OppRack   string            `json:"oppRack"`
	Bag       string            `json:"bag"`
	Unseen    string            `json:"unseen"`
	Best      PegStep           `json:"best"`
	Verdict   string            `json:"verdict"`
	Orderings []PegLaterOutcome `json:"orderings"`
	Reply     *PegStep          `json:"reply"`
}

// PegLaterOutcome is one of the orderings a later turn can't tell apart,
// and its result; Actual: the eventuality's own.
type PegLaterOutcome struct {
	Bag    string `json:"bag"`
	Count  int    `json:"count"`
	Result string `json:"result"`
	Actual bool   `json:"actual"`
}

// PegTurn is a turn with tiles still in the bag, in a practical
// eventuality's explanation: whose it is (0 the player solved for), the
// racks and the bag as they stand, the tiles they can't see, their best
// plays' points over every ordering of those (out of Total), and the plays
// tied for it (Tied in all; the first of them listed). From is the turn and
// the choice that led here, nil right after the play.
type PegTurn struct {
	Player  int         `json:"player"`
	From    []int       `json:"from"`
	Rack    string      `json:"rack"`
	OppRack string      `json:"oppRack"`
	Bag     string      `json:"bag"`
	Unseen  string      `json:"unseen"`
	Points  float64     `json:"points"`
	Total   float64     `json:"total"`
	Tied    int         `json:"tied"`
	Choices []PegChoice `json:"choices"`
}

// PegChoice is one of a turn's tied plays, and the solved player's chances
// after it when the bag is in the order explained. Ends: it empties the bag
// (PegEndgame solves the endgame after it).
type PegChoice struct {
	Step PegStep `json:"step"`
	Win  float64 `json:"win"`
	Draw float64 `json:"draw"`
	Loss float64 `json:"loss"`
	Ends bool    `json:"ends"`
}

// PegExplanation is how a play's eventuality plays out: our play and its
// result, our rack, the opponent's and the bag before it; what we draw;
// the opponent's reply that decides it (Reply nil: none was needed) and
// how many replies were tried to find it; and our later turns with tiles
// in the bag.
type PegExplanation struct {
	Draw        string     `json:"draw"`
	Play        PegStep    `json:"play"`
	Result      string     `json:"result"`
	Rack        string     `json:"rack"`
	OppRack     string     `json:"oppRack"`
	Bag         string     `json:"bag"`
	Drawn       string     `json:"drawn"`
	BagAfter    string     `json:"bagAfter"`
	Reply       *PegStep   `json:"reply"`
	Tried       int        `json:"tried"`
	OppRackThen string     `json:"oppRackThen"`
	BagThen     string     `json:"bagThen"`
	Later       []PegLater `json:"later"`
	// Practical: the practical model's, whose result is chances (Win, Tie,
	// Loss), and whose Turns take the place of Reply and Later.
	Practical bool      `json:"practical"`
	Win       float64   `json:"win"`
	Tie       float64   `json:"tie"`
	Loss      float64   `json:"loss"`
	Turns     []PegTurn `json:"turns"`
	// Endgame: when our play, or the opponent's reply, empties the bag,
	// the endgame that follows, searched as deep as the pre-endgame
	// searched it; EndgameFirst who moves first in it (0 us, 1 the
	// opponent); the spread it ends with for us, and Final the final
	// score, ours first (nil if its line doesn't reach the game's end).
	Endgame      *EndgameLine `json:"endgame"`
	EndgameFirst int          `json:"endgameFirst"`
	EndSpread    int          `json:"endSpread"`
	Final        []int        `json:"final"`
}

// PegEventuality explains how a play of the last pre-endgame does when the
// bag's tiles come out in the order draw: the engine solves that one
// ordering, with the search's settings. It waits for the answer; StopPeg
// stops it.
func (s *GameService) PegEventuality(siu, draw string) (*PegExplanation, error) {
	s.mu.Lock()
	ps := s.peg
	s.mu.Unlock()
	if ps == nil {
		return nil, errors.New("no pre-endgame has been solved")
	}
	ps.mu.Lock()
	running, cgp, st, g := ps.u.Running, ps.cgp, ps.st, ps.g
	ps.mu.Unlock()
	if running {
		return nil, errors.New("the pre-endgame is still running: stop it first")
	}
	if s.simming() || s.solving() || s.reading() {
		return nil, errors.New("the engine is busy: stop its search first")
	}
	return s.explainOrdering(g, cgp, st, siu, draw)
}

// PegExplainOne explains, without solving the pre-endgame first, how the
// one play the search would solve (st.OnlyPinned: the one pinned, or
// played, in the position after turns of the line shown) does when the
// bag's tiles come out in the order st.Eventuality: the engine solves that
// one ordering with st's settings. Searches running stop first; it waits
// for the answer, and StopPeg stops it.
func (s *GameService) PegExplainOne(turns int, st PegSettings, pins []string) (*PegExplanation, error) {
	g, sess, err := s.at(lookPeg, turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	inBag := g.Bag().TilesRemaining()
	if inBag == 0 {
		return nil, errors.New("the bag is empty: solve the endgame instead")
	}
	if inBag > pegMaxBag {
		return nil, fmt.Errorf("%d tiles in the bag: a pre-endgame is for %d or fewer", inBag, pegMaxBag)
	}
	es := s.engineSettings()
	st.Threads, st.TableMB = own(st.Threads, es.Threads), own(st.TableMB, es.PegTableMB)
	draw := strings.ToUpper(strings.TrimSpace(st.Eventuality))
	if !st.OnlyPinned {
		return nil, errors.New("an order of the bag is explained for one play: pick only that play to solve")
	}
	plays, err := yourPegPlays(g, sess, turns, pins, st.SkipPlayed)
	if err != nil {
		return nil, err
	}
	if len(plays) != 1 {
		return nil, fmt.Errorf("an order of the bag is explained for one play, and %d are yours here (the move played here counts, unless left out): pin just one", len(plays))
	}
	cgp, _, err := pegLine(g, st)
	if err != nil {
		return nil, err
	}
	s.StopSim()
	s.StopEndgame()
	s.StopInfer()
	s.StopPeg()
	return s.explainOrdering(g, cgp, st, plays[0], draw)
}

// explainOrdering explains play siu of g (the position cgp, with settings
// st) when the bag's tiles come out in the order draw.
func (s *GameService) explainOrdering(g *game.Game, cgp string, st PegSettings, siu, draw string) (*PegExplanation, error) {
	if n := g.Bag().TilesRemaining(); len(bagTiles(draw, g)) != n {
		return nil, fmt.Errorf("an ordering of the bag is %d tiles, not %q", n, draw)
	}
	// One order of the bag has nothing for shallower passes to rank:
	// solved at the depth alone. (The play is the engine's `also`, solved
	// whatever the cutoff and the tiles it leaves.)
	_, args, err := pegLine(g, PegSettings{Model: st.Model, Plies: st.Plies, Threads: st.Threads, MaxTilesLeft: 1, Nested: st.Nested,
		SkipDeepPass: st.SkipDeepPass, Cutoff: true, NoID: true, EndgameID: st.EndgameID})
	if err != nil {
		return nil, err
	}
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	if err := s.engine.setTableMB(e, st.TableMB); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s.mu.Lock()
	if s.pegExplain != nil {
		s.mu.Unlock()
		return nil, errors.New("an eventuality is being explained already")
	}
	s.pegExplain = cancel
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.pegExplain = nil
		s.mu.Unlock()
	}()
	s.usedEngine()
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, err
	}
	var lines []string
	var failed string
	start := time.Now()
	pr := PegOrderProgress{Draw: draw, Plies: st.Plies}
	err = e.Stream(ctx, fmt.Sprintf("go peg only %s eventuality %s%s", siu, draw, args), "bestmove", func(l string) {
		if rest, ok := strings.CutPrefix(l, "info peg-eventuality step "); ok {
			lines = append(lines, rest)
		} else if rest, ok := strings.CutPrefix(l, "info string error "); ok {
			failed = rest
		} else if f := strings.Fields(l); len(f) > 2 && f[1] == "progress" {
			atoi := func(k string) int {
				n, _ := strconv.Atoi(field(f, k))
				return n
			}
			pr.Ms = int(time.Since(start).Milliseconds())
			pr.Endgames = max(pr.Endgames, atoi("endgames"))
			if field(f, "total") != "" {
				pr.Searching, pr.Stage, pr.Unit = atoi("searching"), field(f, "stage"), field(f, "unit")
				pr.Done, pr.Total = atoi("done"), atoi("total")
			}
			s.emitPegOrder(pr)
		}
	})
	if err != nil {
		return nil, err
	}
	if ctx.Err() != nil {
		return nil, errors.New("stopped")
	}
	if len(lines) == 0 {
		if failed != "" {
			return nil, fmt.Errorf("the engine couldn't explain it: %s", failed)
		}
		return nil, errors.New("the engine couldn't explain it")
	}
	x, after, end := explainPeg(g, draw, lines)
	us := g.PlayerOnTurn()
	s.mu.Lock()
	s.pegLast = &pegExplained{g: after, us: us, turns: siuengine.ParsePegExplanation(lines).Turns, st: st}
	s.mu.Unlock()
	switch {
	case end == nil:
	case end.Playing() == pb.PlayState_PLAYING:
		// The endgame that decides it.
		pr.Endgame, pr.Ms = true, int(time.Since(start).Milliseconds())
		s.emitPegOrder(pr)
		if err := s.explainEndgame(ctx, e, x, end, us, st, func(nodes int) {
			pr.Nodes, pr.Ms = max(pr.Nodes, nodes), int(time.Since(start).Milliseconds())
			s.emitPegOrder(pr)
		}); err != nil {
			return nil, err
		}
	case end.Playing() == pb.PlayState_GAME_OVER:
		// A reply went out.
		x.Final = []int{end.PointsFor(us), end.PointsFor(1 - us)}
		x.EndSpread = x.Final[0] - x.Final[1]
	}
	return x, nil
}

// explainEndgame solves the endgame once the bag is empty, for an
// eventuality's explanation: us the player whose pre-endgame it is;
// progress takes the positions searched at each of the engine's progress
// reports.
func (s *GameService) explainEndgame(ctx context.Context, e *siuengine.Engine, x *PegExplanation, after *game.Game, us int, st PegSettings, progress func(nodes int)) error {
	if _, err := e.SetPosition(after.ToCGP(false)); err != nil {
		return err
	}
	line := fmt.Sprintf("go endgame depth %d", st.Plies)
	// Deepened as the pre-endgame's own endgames are.
	if st.EndgameID {
		line += " id"
	}
	if st.Threads > 0 {
		line += fmt.Sprintf(" threads %d", st.Threads)
	}
	var lines []string
	err := e.Stream(ctx, line, "bestmove", func(l string) {
		if strings.HasPrefix(l, "info endgame ") {
			lines = append(lines, l)
		} else if f := strings.Fields(l); len(f) > 2 && f[1] == "progress" {
			n, _ := strconv.Atoi(field(f, "nodes"))
			progress(n)
		}
	})
	if err != nil {
		return err
	}
	if ctx.Err() != nil {
		return errors.New("stopped")
	}
	best, _ := siuengine.EndgameResult(lines)
	if best == nil {
		return nil
	}
	first := 0
	if after.PlayerOnTurn() != us {
		first = 1
	}
	if el, ok := endgameLine(after, *best, first); ok {
		x.Endgame = &el
		x.EndgameFirst = first
		// The line's spread is for the player on turn.
		x.EndSpread = after.PointsFor(us) - after.PointsFor(1-us)
		if first == 0 {
			x.EndSpread += best.Spread
		} else {
			x.EndSpread -= best.Spread
		}
		if f, ok := finalScores(after, *best); ok {
			x.Final = []int{f[us], f[1-us]}
		}
	}
	return nil
}

// finalScores plays an endgame's line out on a copy of the game: the
// players' final scores, by player; false if the line doesn't end the game.
func finalScores(g *game.Game, el siuengine.EndgameLine) ([2]int, bool) {
	c := g.Copy()
	for _, text := range el.Line {
		m, err := siuengine.MoveFromSIU(c, text)
		if err != nil {
			return [2]int{}, false
		}
		if err := c.PlayMove(m, false, 0); err != nil {
			return [2]int{}, false
		}
	}
	if c.Playing() != pb.PlayState_GAME_OVER {
		return [2]int{}, false
	}
	return [2]int{c.PointsFor(0), c.PointsFor(1)}, true
}

// explainPeg reads an explanation's lines, each move shown on the board
// it's made on; and the game after our play and its draw, and where the
// line empties the bag: the game then, the racks known (nil if it doesn't,
// or it's not known).
func explainPeg(g *game.Game, draw string, lines []string) (*PegExplanation, *game.Game, *game.Game) {
	x := &PegExplanation{Draw: draw}
	// The position after our play and its draw, the racks known.
	var after, afterReply *game.Game
	c := g.Copy()
	ld := c.Rules().LetterDistribution()
	us := c.PlayerOnTurn()
	rack := func(s string) *tilemapping.Rack {
		if s == "-" {
			s = ""
		}
		return tilemapping.RackFromString(s, c.Alphabet())
	}
	// play plays a move for the player given (0 us, 1 the opponent) on the
	// copy, our rack and theirs set first; the move, nil if it can't be.
	play := func(siu string, player int, ours, theirs string) (PegStep, *move.Move) {
		st := PegStep{Move: GenMove{Move: siu, Siu: siu}, Player: player}
		racks := make([]*tilemapping.Rack, 2)
		racks[us], racks[1-us] = rack(ours), rack(theirs)
		if err := c.SetRacksForBoth(racks); err != nil {
			return st, nil
		}
		c.SetPlayerOnTurn((us + player) % 2)
		m, err := siuengine.MoveFromSIU(c, siu)
		if err != nil {
			return st, nil
		}
		st.Move = genMove(m, c.Board(), ld)
		if c.PlayMove(m, false, 0) != nil {
			return st, nil
		}
		return st, m
	}
	step := func(siu string, player int, ours, theirs string) PegStep {
		st, _ := play(siu, player, ours, theirs)
		return st
	}
	// settle sets the racks after a move on the copy, once the game goes
	// on: the copy then, nil if they can't be set.
	settle := func(ours, theirs string) *game.Game {
		if c.Playing() == pb.PlayState_PLAYING {
			racks := make([]*tilemapping.Rack, 2)
			racks[us], racks[1-us] = rack(ours), rack(theirs)
			if c.SetRacksForBoth(racks) != nil {
				return nil
			}
		}
		return c.Copy()
	}
	e := siuengine.ParsePegExplanation(lines)
	if e == nil {
		return x, nil, nil
	}
	x.Result, x.Rack, x.OppRack, x.Bag = e.Outcome, e.Rack, e.OppRack, e.Bag
	x.Win, x.Tie, x.Loss = e.Win, e.Draw, e.Loss
	x.Play = step(e.Play, 0, x.Rack, x.OppRack)
	x.Drawn, x.BagAfter = e.Drawn, e.BagAfter
	racks := make([]*tilemapping.Rack, 2)
	racks[us], racks[1-us] = rack(x.Drawn), rack(x.OppRack)
	if c.SetRacksForBoth(racks) == nil {
		after = c.Copy()
	}
	if e.Practical {
		x.Practical = true
		x.Turns, _ = explainTurns(c, us, e.Turns)
		if x.BagAfter == "" && len(x.Turns) == 0 {
			// Our play emptied the bag.
			return x, after, after
		}
		return x, after, nil
	}
	x.Tried = e.Replies
	if e.Reply != "" {
		x.OppRackThen, x.BagThen = e.OppRackThen, e.BagThen
		r := step(e.Reply, 1, x.Drawn, x.OppRack)
		x.Reply = &r
		// The racks after it, as the engine says.
		afterReply = settle(x.Drawn, x.OppRackThen)
	}
	if x.Reply == nil {
		if x.BagAfter == "" {
			// Our play emptied the bag.
			return x, after, after
		}
		return x, after, nil
	}
	if x.BagThen == "" {
		// Their reply did.
		return x, after, afterReply
	}
	// Our later turns, each with the reply that decides it, played with
	// the draws the bag holds, until the line empties the bag (or stops
	// short of it: none of their replies decides it, or the nested limit).
	var end *game.Game
	for _, n := range e.Nested {
		later := PegLater{Depth: n.Depth, Rack: n.Rack, OppRack: n.OppRack, Bag: n.Bag, Unseen: n.Unseen, Verdict: n.Verdict}
		for _, o := range n.Orderings {
			later.Orderings = append(later.Orderings, PegLaterOutcome{Bag: o.Bag, Count: o.Count, Result: o.Outcome, Actual: o.Actual})
		}
		end = nil
		var m *move.Move
		later.Best, m = play(n.Best, 0, n.Rack, n.OppRack)
		bag := bagTiles(n.Bag, c)
		ours := n.Rack
		if m != nil {
			k := min(m.TilesPlayed(), len(bag))
			ours, bag = m.LeaveString()+strings.Join(bag[:k], ""), bag[k:]
			if settled := settle(ours, n.OppRack); settled != nil && len(bag) == 0 {
				end = settled
			}
		}
		if n.Reply != "" {
			var r PegStep
			r, m = play(n.Reply, 1, ours, n.OppRack)
			later.Reply = &r
			end = nil
			if m != nil {
				k := min(m.TilesPlayed(), len(bag))
				theirs := m.LeaveString() + strings.Join(bag[:k], "")
				if settled := settle(ours, theirs); settled != nil && len(bag) == k {
					end = settled
				}
			}
		}
		x.Later = append(x.Later, later)
	}
	return x, after, end
}

// explainTurns are the turns of a practical explanation, each move shown on
// the board it's made on: g the game after the play explained, us whose it
// was. And the game after each turn's choices, the racks as they are once
// the mover has drawn (nil where a move couldn't be read).
func explainTurns(g *game.Game, us int, turns []siuengine.PegTurn) ([]PegTurn, [][]*game.Game) {
	after := make([][]*game.Game, len(turns))
	ld := g.Rules().LetterDistribution()
	var out []PegTurn
	for i, t := range turns {
		pt := PegTurn{Rack: t.Rack, OppRack: t.OppRack, Bag: t.Bag, Unseen: t.Unseen, Points: t.Points, Total: t.Total, Tied: t.Tied}
		at := g
		if t.From != nil {
			pt.From = []int{t.From.Turn, t.From.Choice}
			if t.From.Turn < i && t.From.Choice < len(after[t.From.Turn]) && after[t.From.Turn][t.From.Choice] != nil {
				at = after[t.From.Turn][t.From.Choice]
			}
		}
		mover := us
		if !t.Us {
			pt.Player, mover = 1, 1-us
		}
		bag := bagTiles(t.Bag, g)
		for _, ch := range t.Choices {
			pc := PegChoice{Step: PegStep{Move: GenMove{Move: ch.Move, Siu: ch.Move}, Player: pt.Player}, Win: ch.Win, Draw: ch.Draw, Loss: ch.Loss}
			c := at.Copy()
			// The game keeps the racks it is given: new ones each time.
			racks := func(theirs string) []*tilemapping.Rack {
				r := make([]*tilemapping.Rack, 2)
				r[mover] = tilemapping.RackFromString(theirs, g.Alphabet())
				r[1-mover] = tilemapping.RackFromString(t.OppRack, g.Alphabet())
				return r
			}
			c.SetPlayerOnTurn(mover)
			if m, err := moveWith(c, racks(t.Rack), ch.Move); err != nil {
				c = nil
			} else {
				pc.Step.Move = genMove(m, c.Board(), ld)
				pc.Ends = m.TilesPlayed() >= len(bag)
				if c.PlayMove(m, false, 0) != nil {
					c = nil
				} else if c.Playing() == pb.PlayState_PLAYING {
					drawn := bag[:min(m.TilesPlayed(), len(bag))]
					if c.SetRacksForBoth(racks(m.LeaveString()+strings.Join(drawn, ""))) != nil {
						c = nil
					}
				}
			}
			after[i] = append(after[i], c)
			pt.Choices = append(pt.Choices, pc)
		}
		out = append(out, pt)
	}
	return out, after
}

// moveWith is a move in the engine's notation as the player on turn in c
// makes it, the players holding racks.
func moveWith(c *game.Game, racks []*tilemapping.Rack, siu string) (*move.Move, error) {
	if err := c.SetRacksForBoth(racks); err != nil {
		return nil, err
	}
	return siuengine.MoveFromSIU(c, siu)
}

// pegExplained is the last eventuality explained: the game after its play,
// whose play it was, and, practical, its turns.
type pegExplained struct {
	g     *game.Game
	us    int
	turns []siuengine.PegTurn
	st    PegSettings
}

// PegEnding is the endgame after a choice that empties the bag, as
// PegExplanation has it for a play that does.
type PegEnding struct {
	Endgame      *EndgameLine `json:"endgame"`
	EndgameFirst int          `json:"endgameFirst"`
	EndSpread    int          `json:"endSpread"`
	Final        []int        `json:"final"`
}

// PegEndgame solves the endgame after a choice that empties the bag, in
// the last eventuality explained (practical): PegExplanation.Turns[turn]'s
// choice'th, searched as deep as the pre-endgame searched it.
func (s *GameService) PegEndgame(turn, choice int) (*PegEnding, error) {
	s.mu.Lock()
	last := s.pegLast
	s.mu.Unlock()
	if last == nil || last.g == nil {
		return nil, errors.New("no eventuality has been explained")
	}
	if s.simming() || s.solving() || s.reading() || s.pegging() {
		return nil, errors.New("the engine is busy: stop its search first")
	}
	_, after := explainTurns(last.g, last.us, last.turns)
	if turn < 0 || turn >= len(after) || choice < 0 || choice >= len(after[turn]) || after[turn][choice] == nil {
		return nil, errors.New("no such turn to look at")
	}
	end := after[turn][choice]
	if end.Bag().TilesRemaining() > 0 {
		return nil, errors.New("there are still tiles in the bag")
	}
	x := &PegExplanation{}
	if end.Playing() != pb.PlayState_PLAYING {
		x.Final = []int{end.PointsFor(last.us), end.PointsFor(1 - last.us)}
		x.EndSpread = x.Final[0] - x.Final[1]
	} else {
		e, err := s.engine.get()
		if err != nil {
			return nil, err
		}
		s.usedEngine()
		if err := s.explainEndgame(context.Background(), e, x, end, last.us, last.st, func(int) {}); err != nil {
			return nil, err
		}
	}
	return &PegEnding{Endgame: x.Endgame, EndgameFirst: x.EndgameFirst, EndSpread: x.EndSpread, Final: x.Final}, nil
}

// ExportPeg saves the last pre-endgame's results in full where the user
// says, as JSON (siuengine.PegExport): every play's, and how each order of
// the bag plays out for play siu. It waits for those to be explained;
// StopPeg stops it. "" if the user picks no file.
func (s *GameService) ExportPeg(siu string) (string, error) {
	s.mu.Lock()
	ps := s.peg
	s.mu.Unlock()
	if ps == nil || s.pegging() {
		return "", errors.New("no pre-endgame has been solved")
	}
	path, err := hostSaveFile("pre-endgame.json", "", [2]string{"Pre-endgames (*.json)", "*.json"})
	if err != nil || path == "" {
		return "", err
	}
	if !strings.HasSuffix(strings.ToLower(path), ".json") {
		path += ".json"
	}
	return path, s.exportPeg(ps, siu, path)
}

func (s *GameService) exportPeg(ps *pegSearch, siu, path string) error {
	if s.simming() || s.solving() || s.reading() || s.pegging() {
		return errors.New("the engine is busy: stop its search first")
	}
	ps.mu.Lock()
	cgp, st, g, plays := ps.cgp, ps.st, ps.g, slices.Clone(ps.plays)
	ps.mu.Unlock()
	_, args, err := pegLine(g, st)
	if err != nil {
		return err
	}
	var results []siuengine.PegPlay
	for _, p := range plays {
		results = append(results, siuengine.PegPlay{Move: p.Move.Siu, Points: p.Points, Wins: p.Wins, Draws: p.Draws, Losses: p.Losses, Cut: p.Cut})
	}
	x, err := siuengine.NewPegExport(cgp, args, results, func(m string) ([]siuengine.PegOutcome, error) {
		i := slices.IndexFunc(plays, func(p PegPlay) bool { return p.Move.Siu == m })
		var out []siuengine.PegOutcome
		for _, o := range plays[i].Outcomes {
			out = append(out, siuengine.PegOutcome{Bag: o.Draw, Outcome: o.Result, Count: o.Count, Win: o.Win, Draw: o.Tie, Loss: o.Loss})
		}
		return out, nil
	})
	if err != nil {
		return err
	}
	e, err := s.engine.get()
	if err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s.mu.Lock()
	if s.pegExplain != nil {
		s.mu.Unlock()
		return errors.New("an eventuality is being explained: wait for it")
	}
	s.pegExplain = cancel
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.pegExplain = nil
		s.mu.Unlock()
	}()
	s.usedEngine()
	if err := x.Explain(ctx, e, []string{siu}); err != nil {
		return err
	}
	return x.WriteFile(path)
}
