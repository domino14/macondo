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

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/cgp/cgpops"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
	"lukechampine.com/frand"
)

// The engine reads what the opponent kept from their last play (`go
// infer`), in the background, as the shell's `infer` does; the app is told
// how it stands once a second and when it ends, by an "infer" event. Its
// leaves can be looked up afterwards, until the engine's next search.

// InferSettings are what a read does: each number as it says (0 none or
// no limit); the defaults are DefaultSettings'.
type InferSettings struct {
	// Budget is the mini-sims it runs (at least 1); with ByTime, as many
	// as fit in MaxTime.
	Budget int  `yaml:"budget" json:"budget"`
	ByTime bool `yaml:"by-time" json:"byTime"`
	// MaxTime stops the read after this many seconds, with what it
	// measured (0: no limit; ByTime needs one).
	MaxTime float64 `yaml:"max-time" json:"maxTime"`
	// Threads: from the app's engine settings (settings.go).
	Threads int `yaml:"-" json:"-"`
	// Tau pins the softmax temperature (0: by the tiles in the bag, as the
	// engine has it), TauCap caps it (0: no cap).
	Tau    float64 `yaml:"tau" json:"tau"`
	TauCap float64 `yaml:"tau-cap" json:"tauCap"`
	// A mini-sim's iterations, plays and plies (each at least 1), and the
	// refinement rounds drawn from the posterior.
	Iterations int `yaml:"iterations" json:"iterations"`
	Plays      int `yaml:"plays" json:"plays"`
	Plies      int `yaml:"plies" json:"plies"`
	Rounds     int `yaml:"rounds" json:"rounds"`
	// Carry makes a two-turn read: the read of the opponent's play before
	// weighs this one, its likelihood to this power (0: none); only with
	// at least CarryBag tiles in the bag.
	Carry    float64 `yaml:"carry" json:"carry"`
	CarryBag int     `yaml:"carry-bag" json:"carryBag"`
}

// inferShown is how many of the likeliest leaves a read lists.
const inferShown = 100

// InferTile is a tile's chance in a read: HoldsPct, the chance they kept
// one at least, against ChancePct for a random rack; SharePct, its share
// of the tiles they kept on average, against PoolPct, its share of those
// unseen; Unseen, how many are unseen; Tiles, how many more than chance
// they kept on average.
type InferTile struct {
	Tile      string  `json:"tile"`
	HoldsPct  float64 `json:"holdsPct"`
	ChancePct float64 `json:"chancePct"`
	SharePct  float64 `json:"sharePct"`
	PoolPct   float64 `json:"poolPct"`
	Unseen    int     `json:"unseen"`
	Tiles     float64 `json:"tiles"`
}

// InferEarlier is a two-turn read's earlier read: of how many leaves of how
// many tiles, and how far it moved from the tile counts.
type InferEarlier struct {
	Leaves int     `json:"leaves"`
	Kept   int     `json:"kept"`
	Bits   float64 `json:"bits"`
}

// InferPairs is how often the read has two tiles kept together: Tiles are
// the tiles they may have kept, Prob[i][j] the chance they kept both (on
// the diagonal, two at least of the tile), Covered the share of the read
// the leaves counted hold.
type InferPairs struct {
	Tiles   []string    `json:"tiles"`
	Prob    [][]float64 `json:"prob"`
	Covered float64     `json:"covered"`
}

// ReadSummary is what a read read: the leaves in it, the tiles kept, the
// temperature, the mini-sims, the leaves measured, whether every leave
// was, the tiles known, and (with HasBits) how far it moved from the tile
// counts, in bits. Mini-sims 0, with leaves, is a read of an exchange,
// from leave values. A two-turn read's: the carry's power, whether the
// earlier read was held over (they passed or a phony came off), and the
// earlier read.
type ReadSummary struct {
	Leaves     int           `json:"leaves"`
	Kept       int           `json:"kept"`
	Tau        float64       `json:"tau"`
	Sims       int           `json:"sims"`
	Measured   int           `json:"measured"`
	Enumerated bool          `json:"enumerated"`
	Known      int           `json:"known"`
	Bits       float64       `json:"bits"`
	HasBits    bool          `json:"hasBits"`
	Carry      float64       `json:"carry"`
	Held       bool          `json:"held"`
	Earlier    *InferEarlier `json:"earlier"`
}

// summarize is a read's summary, nil if it made none.
func summarize(r *siuengine.InferRead) *ReadSummary {
	if len(r.Summary) == 0 {
		return nil
	}
	num := func(m map[string]string, k string) int {
		n, _ := strconv.Atoi(m[k])
		return n
	}
	fl := func(m map[string]string, k string) (float64, bool) {
		x, err := strconv.ParseFloat(m[k], 64)
		return x, err == nil
	}
	sm := r.Summary
	out := &ReadSummary{Leaves: num(sm, "leaves"), Kept: num(sm, "kept"), Sims: num(sm, "sims"),
		Measured: num(sm, "measured"), Known: num(sm, "known"), Enumerated: sm["enumerated"] == "1"}
	out.Tau, _ = fl(sm, "tau")
	out.Bits, out.HasBits = fl(sm, "bits")
	if c := r.Carry; c != nil {
		out.Carry, _ = fl(c, "power")
		out.Held = c["held"] == "1"
	}
	if e := r.Earlier; e != nil && !out.Held {
		bits, _ := fl(e, "bits")
		out.Earlier = &InferEarlier{Leaves: num(e, "leaves"), Kept: num(e, "kept"), Bits: bits}
	}
	return out
}

// InferUpdate is how a read stands: of which position and play, whether
// it's running, how long it has taken, and once done what it found.
type InferUpdate struct {
	ID      int    `json:"id"`
	Line    int    `json:"line"`
	Turn    int    `json:"turn"`
	Running bool   `json:"running"`
	Error   string `json:"error"`
	Ms      int    `json:"ms"`
	// The play read, and whose it was.
	Of string `json:"of"`
	By string `json:"by"`
	// What it read, once done; and whether a sim has dealt from it.
	Read   *ReadSummary `json:"read"`
	Simmed bool         `json:"simmed"`
	// The likeliest leaves, each tile's chance, and the tiles kept
	// together.
	Top   []siuengine.InferLeave `json:"top"`
	Tiles []InferTile            `json:"tiles"`
	Pairs *InferPairs            `json:"pairs"`
	// Known: the tiles known on their rack (a phony of theirs taken back,
	// less what they've played since), as the read and a sim deal them.
	// NothingToRead: their last move says nothing of their rack (a pass,
	// or a phony taken back), and the read wasn't a two-turn one; Earlier,
	// then, their play before, whose read a two-turn read holds over ("" if
	// there's none).
	Known         string `json:"known"`
	NothingToRead bool   `json:"nothingToRead"`
	Earlier       string `json:"earlier"`
}

// inferRead is the read running, or the last one.
type inferRead struct {
	mu   sync.Mutex
	u    InferUpdate
	g    *game.Game
	uses int
	// cgp is the position it read, as the engine was given it (pos, with
	// any earlier position); simmed, whether a sim has dealt from it (the
	// engine's read moving to it).
	cgp    string
	pos    string
	simmed bool
	cancel context.CancelFunc
	done   chan struct{}
}

// Infer starts a read of what the opponent kept from their last play,
// before the move after turns of the line shown. A sim, endgame or read
// running stops first.
func (s *GameService) Infer(turns int, st InferSettings) (*InferUpdate, error) {
	g, sess, err := s.at(lookInfer, turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	st.Threads = own(st.Threads, s.engineSettings().Threads)
	evts := sess.History().Events
	led := sess.StartMove()
	if turns > len(evts) || turns == 0 && led == nil {
		return nil, errors.New("there's no play to read here: the opponent hasn't moved")
	}
	args, err := inferArgs(st)
	if err != nil {
		return nil, err
	}
	pos := readPosition(g, sess, turns)
	cgp := pos
	earlier, err := g.EarlierReadCGP()
	if err != nil {
		return nil, err
	}
	if st.Carry > 0 && earlier != "" {
		cgp += " earlier " + earlier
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
	rd := &inferRead{g: g, done: make(chan struct{}), cgp: cgp, pos: pos}
	rd.u.Known = oppRackField(pos)
	if st.Carry == 0 {
		rd.u.Earlier = earlierPlay(earlier)
	}
	by := 1 - g.PlayerOnTurn()
	if turns == 0 {
		rd.u.Of = startMoveText(led)
	} else {
		last := evts[turns-1]
		by = int(last.PlayerIndex)
		rd.u.Of = turnOf(last).Move
		if before, err := sess.At(turns - 1); err == nil {
			rd.u.Of = eventMove(last, before, rd.u.Of)
		}
	}
	if h := sess.History(); by < len(h.Players) {
		rd.u.By = playerName(h, h.Players[by])
	}
	// The position first: one the engine refuses leaves no read running.
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	rd.cancel = cancel
	s.mu.Lock()
	s.simID++
	rd.uses = s.engineUses
	rd.u.ID, rd.u.Line, rd.u.Turn, rd.u.Running = s.simID, sess.Line().ID, turns, true
	s.infer = rd
	s.mu.Unlock()
	pool := siuengine.UnseenPool(g)
	start := time.Now()
	go func() {
		// The engine says nothing while it reads: the time, once a second.
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-rd.done:
				return
			case <-tick.C:
				rd.mu.Lock()
				rd.u.Ms = int(time.Since(start).Milliseconds())
				u := rd.update()
				rd.mu.Unlock()
				if u.Running {
					s.emitInfer(u)
				}
			}
		}
	}()
	go func() {
		var lines []string
		// Kept (`keep 1`), for a sim to deal from it ("Sim with this read").
		// Seeded afresh, as a sim is: the engine's default seed would give
		// every read of a position the same draws.
		err := e.Stream(ctx, fmt.Sprintf("go infer seed %d top %d keep 1%s", frand.Uint64n(1<<62), inferShown, args), "bestmove", func(l string) {
			lines = append(lines, l)
		})
		if err == nil {
			var tl []string
			if tl, err = e.Command("result leavetiles"); err == nil {
				lines = append(lines, tl...)
			}
		}
		var pairs *InferPairs
		if err == nil {
			pairs = readPairs(e, g.Alphabet(), pool)
		}
		rd.mu.Lock()
		rd.u.Running = false
		rd.u.Ms = int(time.Since(start).Milliseconds())
		if err != nil {
			rd.u.Error = inferError(err)
			var refused *siuengine.RefusedError
			if errors.As(err, &refused) {
				reason, _ := strings.CutPrefix(refused.Msg, "cannot-infer ")
				rd.u.NothingToRead = strings.TrimSpace(reason) == "move-not-supported"
			}
		} else {
			rd.read(siuengine.ReadInfer(lines, g.Alphabet(), pool))
			rd.u.Pairs = pairs
		}
		u := rd.update()
		rd.mu.Unlock()
		close(rd.done)
		s.emitInfer(u)
	}()
	rd.mu.Lock()
	defer rd.mu.Unlock()
	u := rd.update()
	return &u, nil
}

// readPosition is the position a read of the position after turns is
// made of: the game's, but with only the tiles known on the rack on turn
// (the rest are drawn at random to show the position; the read's leaves
// can't hold them).
func readPosition(g *game.Game, sess *session.Session, turns int) string {
	cgp := g.ToCGP(true)
	known := sess.Known(turns, g.PlayerOnTurn())
	if session.Drawn(g.RackLettersFor(g.PlayerOnTurn()), known, g.Alphabet()) == "" {
		return cgp
	}
	f := strings.SplitN(cgp, " ", 3)
	if len(f) < 3 {
		return cgp
	}
	_, theirs, _ := strings.Cut(f[1], "/")
	return f[0] + " " + known + "/" + theirs + " " + f[2]
}

// InferFresh is whether the panel's read is of the position after turns
// of the line shown as it stands (no rack set or changed since).
func (s *GameService) InferFresh(turns int) bool {
	g, sess, err := s.at(lookInfer, turns)
	if err != nil {
		return false
	}
	s.mu.Lock()
	rd := s.infer
	s.mu.Unlock()
	if rd == nil {
		return false
	}
	rd.mu.Lock()
	defer rd.mu.Unlock()
	return rd.u.Turn == turns && rd.u.Line == sess.Line().ID && rd.pos == readPosition(g, sess, turns)
}

// readToSim is the position of the panel's read of the position after
// turns of line, for a sim to deal from it, marked as simmed: an error
// if there's none to deal from. pos is the position as it stands.
func (s *GameService) readToSim(turns, line int, pos string) (string, error) {
	s.mu.Lock()
	rd := s.infer
	s.mu.Unlock()
	if rd == nil {
		return "", errors.New("there's no read to sim from")
	}
	rd.mu.Lock()
	defer rd.mu.Unlock()
	switch {
	case rd.u.Turn != turns || rd.u.Line != line:
		return "", errors.New("the read is of another position: read this one first")
	case rd.pos != pos:
		return "", errors.New("the position has changed since the read (a rack set or changed): read again")
	case rd.u.Running:
		return "", errors.New("the read is still running")
	case rd.u.Read == nil:
		return "", errors.New("the read failed: there's nothing to sim from")
	case rd.simmed:
		return "", errors.New("a sim has dealt from this read already: read again to sim again")
	}
	rd.simmed = true
	rd.u.Simmed = true
	return rd.cgp, nil
}

// oppRackField is a CGP's opponent's rack: the tiles known on it.
func oppRackField(cgp string) string {
	f := strings.Fields(cgp)
	if len(f) < 2 {
		return ""
	}
	_, theirs, _ := strings.Cut(f[1], "/")
	return theirs
}

// earlierPlay is the play an earlier read's position was read after (its
// last move, `lm`), as the app writes moves: "F2 VOX". "" if none.
func earlierPlay(cgp string) string {
	f := strings.SplitN(strings.TrimSpace(cgp), " ", 5)
	if len(f) < 5 {
		return ""
	}
	lm := strings.Fields(cgpops.Operation(f[4], "lm"))
	if len(lm) == 0 {
		return ""
	}
	return strings.TrimSpace(siuengine.ShellDescription(lm[0]))
}

// inferError says why a read failed or was refused.
func inferError(err error) string {
	var refused *siuengine.RefusedError
	if !errors.As(err, &refused) {
		return err.Error()
	}
	reason, ok := strings.CutPrefix(refused.Msg, "cannot-infer ")
	if !ok {
		return refused.Msg
	}
	return noRead(reason)
}

// noRead says why there's no read, for the engine's reason (in kebab case,
// as `cannot-infer` gives it, or as an error's name, as a sim's `info infer
// skipped` does).
func noRead(reason string) string {
	var kebab strings.Builder
	for i, c := range reason {
		if c >= 'A' && c <= 'Z' {
			if i > 0 {
				kebab.WriteByte('-')
			}
			c += 'a' - 'A'
		}
		kebab.WriteRune(c)
	}
	switch kebab.String() {
	case "no-last-move":
		return "There's no play to read: the opponent hasn't moved."
	case "move-not-supported":
		return "There's nothing to read from their last move (a pass, or a phony taken back)."
	case "bag-empty":
		return "The bag is empty: their rack is known."
	case "rack-known":
		return "Their whole rack is known: there's nothing to read."
	case "known-not-kept":
		return "More of their tiles are known than they kept."
	case "no-information":
		return "Their play says nothing about what they kept (they played out, or kept no tiles)."
	case "nothing-to-carry":
		return "They passed or a phony came off, and there was no read of their play before to hold over."
	}
	return "No read: " + reason
}

// read takes the read's results; rd.mu is held.
func (rd *inferRead) read(r *siuengine.InferRead) {
	rd.u.Read = summarize(r)
	if rd.u.Read == nil {
		rd.u.Error = "No read."
		if r.Skipped != "" {
			rd.u.Error = noRead(r.Skipped)
		}
		return
	}
	rd.u.Top = r.Top
	for _, t := range r.Tiles {
		if t.Unseen == 0 && t.FoundPct == 0 {
			continue
		}
		rd.u.Tiles = append(rd.u.Tiles, InferTile{Tile: t.Tile, HoldsPct: t.HoldsPct, ChancePct: t.ChanceHoldsPct,
			SharePct: t.FoundPct, PoolPct: t.ExpectedPct, Unseen: t.Unseen, Tiles: t.Tiles})
	}
}

// pairLeaves is the most leaves the tiles-kept-together map counts.
const pairLeaves = 20000

// readPairs is how often the read has each two tiles kept together, from
// its likeliest leaves; nil if the engine won't say.
func readPairs(e *siuengine.Engine, alph *tilemapping.TileMapping, pool map[tilemapping.MachineLetter]int) *InferPairs {
	lines, err := e.Command(fmt.Sprintf("result leaves top %d", pairLeaves))
	if err != nil {
		return nil
	}
	out := &InferPairs{}
	index := map[tilemapping.MachineLetter]int{}
	for i := range int(alph.NumLetters()) {
		ml := tilemapping.MachineLetter(i)
		if pool[ml] > 0 {
			index[ml] = len(out.Tiles)
			out.Tiles = append(out.Tiles, ml.UserVisible(alph, false))
		}
	}
	n := len(out.Tiles)
	out.Prob = make([][]float64, n)
	for i := range out.Prob {
		out.Prob[i] = make([]float64, n)
	}
	for _, l := range siuengine.InferLeaves(lines) {
		if l.Dropped != "" {
			continue
		}
		mls, err := tilemapping.ToMachineLetters(l.Leave, alph)
		if err != nil {
			continue
		}
		out.Covered += l.Prob
		count := map[int]int{}
		for _, ml := range mls {
			if i, ok := index[ml.IntrinsicTileIdx()]; ok {
				count[i]++
			}
		}
		for i, ci := range count {
			for j := range count {
				if i != j || ci >= 2 {
					out.Prob[i][j] += l.Prob
				}
			}
		}
	}
	return out
}

func (rd *inferRead) update() InferUpdate {
	u := rd.u
	u.Top = slices.Clone(rd.u.Top)
	u.Tiles = slices.Clone(rd.u.Tiles)
	return u
}

// StopInfer stops the read running, if any, and waits for it to end: it
// answers with what it measured.
func (s *GameService) StopInfer() {
	s.mu.Lock()
	rd := s.infer
	s.mu.Unlock()
	if rd == nil || rd.cancel == nil {
		return
	}
	rd.cancel()
	<-rd.done
}

// InferState is the last read's state, nil if there was none.
func (s *GameService) InferState() *InferUpdate {
	s.mu.Lock()
	rd := s.infer
	s.mu.Unlock()
	if rd == nil {
		return nil
	}
	rd.mu.Lock()
	defer rd.mu.Unlock()
	u := rd.update()
	return &u
}

func (s *GameService) reading() bool {
	u := s.InferState()
	return u != nil && u.Running
}

func (s *GameService) emitInfer(u InferUpdate) {
	if s.onInfer != nil {
		s.onInfer(u)
		return
	}
	hostEmit("infer", u)
}

// inferQuery runs `result <args>` on the last read, while the engine
// still has it.
func (s *GameService) inferQuery(args string) ([]string, error) {
	s.mu.Lock()
	rd, uses := s.infer, s.engineUses
	s.mu.Unlock()
	if rd == nil {
		return nil, errors.New("there's no read")
	}
	rd.mu.Lock()
	running, failed := rd.u.Running, rd.u.Error != ""
	rd.mu.Unlock()
	if running {
		return nil, errors.New("the read is still running")
	}
	if failed {
		return nil, errors.New("the read failed")
	}
	if rd.uses != uses {
		return nil, errors.New("the engine has searched since the read, so its leaves are gone: read again")
	}
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	return e.Command("result " + args)
}

// InferRanks are the read's likeliest leaves holding the tiles in contains
// (all of them for ""), n of them (100 for 0), measured or imputed ones
// only for source; with the number of leaves holding those tiles and their
// chance in all.
type InferRanks struct {
	Leaves  []siuengine.InferLeave `json:"leaves"`
	Matched int                    `json:"matched"`
	Prob    float64                `json:"prob"`
}

// InferRanks looks up the read's ranking.
func (s *GameService) InferRanks(contains string, n int, source string) (*InferRanks, error) {
	return ranksOf(s.inferQuery, contains, n, source)
}

// ranksOf is the ranking of the read that query asks the engine of (with
// `result <args>`).
func ranksOf(query func(args string) ([]string, error), contains string, n int, source string) (*InferRanks, error) {
	if n <= 0 {
		n = inferShown
	}
	contains = strings.ToUpper(strings.TrimSpace(contains))
	args := "leaves"
	if contains != "" {
		args += " contains " + contains
	}
	top := n
	if source != "" {
		// Filtered here, from the whole ranking.
		top = 1000000
	}
	lines, err := query(fmt.Sprintf("%s top %d", args, top))
	if err != nil {
		return nil, err
	}
	out := &InferRanks{}
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) >= 4 && f[1] == "infer" && f[2] == "matched" {
			out.Matched, _ = strconv.Atoi(f[3])
			out.Prob, _ = strconv.ParseFloat(field(f, "prob"), 64)
		}
	}
	for _, il := range siuengine.InferLeaves(lines) {
		if source != "" && il.Source != source {
			continue
		}
		out.Leaves = append(out.Leaves, il)
		if len(out.Leaves) >= n {
			break
		}
	}
	return out, nil
}

// InferLeave is the read's view of each leave given (a blank as ?):
// its chance and rank, or why it isn't in the read.
func (s *GameService) InferLeave(leaves string) ([]siuengine.InferLeave, error) {
	return leavesOf(s.inferQuery, leaves)
}

// leavesOf is InferLeave of the read that query asks the engine of.
func leavesOf(query func(args string) ([]string, error), leaves string) ([]siuengine.InferLeave, error) {
	f := strings.Fields(strings.ToUpper(leaves))
	if len(f) == 0 {
		return nil, errors.New("type a leave, such as ERS or ?S")
	}
	lines, err := query("leave " + strings.Join(f, " "))
	if err != nil {
		return nil, err
	}
	return siuengine.InferLeaves(lines), nil
}

// inferArgs are the parameters of a read's go line.
func inferArgs(st InferSettings) (string, error) {
	var b strings.Builder
	switch {
	case st.ByTime && st.MaxTime <= 0:
		return "", errors.New("a read by time needs a time limit")
	case !st.ByTime && st.Budget < 1:
		return "", errors.New("a read needs at least one mini-sim")
	case !st.ByTime:
		fmt.Fprintf(&b, " budget %d", st.Budget)
	}
	if st.MaxTime > 0 {
		fmt.Fprintf(&b, " movetime %d", int64(st.MaxTime*1000))
	}
	if st.Threads > 0 {
		fmt.Fprintf(&b, " threads %d", st.Threads)
	}
	if st.Tau < 0 || st.TauCap < 0 {
		return "", errors.New("the temperature and its cap can't be negative")
	}
	if st.Tau > 0 {
		fmt.Fprintf(&b, " tau %g", st.Tau)
	}
	fmt.Fprintf(&b, " taucap %g", st.TauCap)
	if st.Iterations < 1 || st.Plays < 1 || st.Plies < 1 {
		return "", errors.New("a mini-sim needs at least one iteration, play and ply")
	}
	fmt.Fprintf(&b, " iterations %d plays %d plies %d rounds %d", st.Iterations, st.Plays, st.Plies, max(st.Rounds, 0))
	if st.Carry > 0 {
		fmt.Fprintf(&b, " carry %g", st.Carry)
		if st.CarryBag > 0 {
			fmt.Fprintf(&b, " carrybag %d", st.CarryBag)
		}
	}
	return b.String(), nil
}
