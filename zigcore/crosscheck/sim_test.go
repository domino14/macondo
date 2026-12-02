package crosscheck

import (
	"context"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/move"
)

var (
	simPositions  = flag.Int("crosscheck.sims", 4, "positions per case in the sim cross-check")
	simIterations = flag.Int("crosscheck.simiters", 60, "iterations per sim in the sim cross-check")
)

// simCase is how a position is simmed: a fixed number of iterations, or
// with stop set, best-arm identification (the elite bot's stop rule) with
// a budget of cap rollouts per play.
type simCase struct {
	plies, iters, stop, cap, bestCap int
	seed                             uint64
	// threads is the Zig engine's: a best-arm sim is the same on any
	// number, so it is compared with Go's single-threaded sim too.
	threads int
	// cycle makes each best-arm sample a bag cycle (the elite bot's
	// setting).
	cycle bool
	// classic is the inference's mini-sim: the classic Stop99 rule,
	// checked every 64 iterations, on one thread (Zig's minisim command).
	classic bool
	// leaves has Go's sim search the endgames its rollouts reach (the Zig
	// engine's always does, with two tiles or fewer in the bag).
	leaves bool
	// log, if set, gets Go's rollout log.
	log io.Writer
	// keepLast keeps the last candidate (Go's AvoidPruningMoves, the
	// engine's `also`): a best-arm sim tops it up to the leader's samples.
	keepLast bool
}

func (c simCase) command() string {
	if c.classic {
		return fmt.Sprintf("minisim plies %d plays 10 iterations %d seed %d", c.plies, c.iters, c.seed)
	}
	if c.stop > 0 {
		cmd := fmt.Sprintf("go sim depth %d candidates 10 seed %d stopcondition %s cap %d bestcap %d", c.plies, c.seed, stopCondition(c.stop), c.cap, c.bestCap)
		if c.cycle {
			cmd += " cycle 1"
		}
		return cmd
	}
	return fmt.Sprintf("go sim depth %d iterations %d candidates 10 seed %d", c.plies, c.iters, c.seed)
}

// stopCondition writes a best-arm confidence (90, 95, 98, 99, or 999 for
// 99.9%) as SIU's stopcondition takes it.
func stopCondition(stop int) string {
	if stop == 999 {
		return "99.9"
	}
	return strconv.Itoa(stop)
}

// parseSimLine reads an `info sim move <m> wp <x> ... eq <x> ... iters <n>`
// line: the move and its statistics (win as a %).
func parseSimLine(l string) (string, simResult, bool) {
	f := strings.Fields(l)
	if len(f) < 4 || f[0] != "info" || f[1] != "sim" || f[2] != "move" {
		return "", simResult{}, false
	}
	var r simResult
	have := 0
	for i := 4; i+1 < len(f); i += 2 {
		var err error
		switch f[i] {
		case "wp":
			r.win, err = strconv.ParseFloat(f[i+1], 64)
			have++
		case "eq":
			r.equity, err = strconv.ParseFloat(f[i+1], 64)
			have++
		case "iters":
			r.iters, err = strconv.Atoi(f[i+1])
			have++
		}
		if err != nil {
			return "", simResult{}, false
		}
	}
	return f[3], r, have == 3
}

// simResult is one play's sim statistics as both engines report them.
type simResult struct {
	win, equity float64
	iters       int
}

// TestSimCrossCheck sims positions from seeded static games in both
// engines, single-threaded with the same seed, and compares every play's
// mean win probability and equity exactly: the same seed must deal the
// same opponent racks and draws, and the rollouts must make the same plays.
// Positions with two tiles or fewer in the bag are simmed with endgame
// leaves: the rollouts' endgames are searched, and must be judged alike.
func TestSimCrossCheck(t *testing.T) {
	t.Parallel()
	e := startEngine(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	if err := e.Send("setoption name DataPath value " + dataPath); err != nil {
		t.Fatal(err)
	}
	const master = 20261126
	for _, bc := range boardCases {
		if bc.peg {
			continue
		}
		t.Run(bc.lexicon+"-"+bc.layout, func(t *testing.T) {
			skipLargeBoardInShort(t, bc)
			if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", bc.lexicon+".kwg")); err != nil {
				t.Skipf("no %s word graph", bc.lexicon)
			}
			positions := simPositionsFrom(t, cfg, bc, automatic.DeriveSeed(master, 0), *simPositions)
			sims := 0
			for i, cgpStr := range positions {
				plies := 2 + i%3
				for _, c := range []simCase{
					{plies: plies, iters: *simIterations, seed: uint64(i + 1)},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1)},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), threads: 4},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), cycle: true},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), cycle: true, threads: 4},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), keepLast: true},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), cycle: true, keepLast: true, threads: 4},
					{plies: 2, iters: 200, seed: uint64(i + 1), classic: true},
					{plies: plies, iters: 1000, seed: uint64(i + 1), classic: true},
				} {
					compareSim(t, e, cfg, cgpStr, c)
					sims++
				}
			}
			for i, cgpStr := range lowBagPositions(t, cfg, bc, automatic.DeriveSeed(master, 1), *simPositions) {
				plies := 2 + i%3
				for _, c := range []simCase{
					{plies: plies, iters: *simIterations, seed: uint64(i + 1), leaves: true},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), leaves: true},
					{plies: plies, stop: 99, cap: 3 * *simIterations, bestCap: 2000, seed: uint64(i + 1), threads: 4, leaves: true},
				} {
					compareSim(t, e, cfg, cgpStr, c)
					sims++
				}
			}
			t.Logf("%d sims match", sims)
		})
	}
	t.Logf("%d endgame leaves searched by Go, %d sims skipped for a search Go cut short",
		montecarlo.EndgameLeafSolves.Load(), leafCapSkips)
	if montecarlo.EndgameLeafSolves.Load() == 0 {
		t.Error("no endgame leaf was searched")
	}
	t.Logf("%d best-arm sims sampled adaptively", adaptiveSims)
	t.Logf("%d mini-sims dropped plays or stopped early", classicStops)
	if classicStops == 0 {
		t.Error("the classic rule never acted")
	}
	if adaptiveSims == 0 {
		t.Error("no best-arm sim got past its round-robin phase")
	}
}

// compareSim sims a position in both engines and compares every play's
// statistics, and for a best-arm sim the play picked and why it stopped.
func compareSim(t *testing.T, e *Engine, cfg *config.Config, cgpStr string, c simCase) {
	t.Helper()
	cmd := c.command()
	if c.keepLast {
		cmd += " also " + lastCandidate(t, cfg, cgpStr, 10)
	}
	threads := max(c.threads, 1)
	if err := e.Send(fmt.Sprintf("setoption name Threads value %d", threads)); err != nil {
		t.Fatal(err)
	}
	if err := e.Send("position cgp " + cgpStr); err != nil {
		t.Fatal(err)
	}
	lines, err := e.Command(cmd, "bestmove")
	if err != nil {
		t.Fatal(err)
	}
	zig := map[string]simResult{}
	zigStatus := ""
	for _, l := range lines[:len(lines)-1] {
		if strings.HasPrefix(l, "info time ") || strings.HasPrefix(l, "info string ") {
			// Progress, provenance, a notice.
			continue
		}
		f := strings.Fields(l)
		if len(f) == 6 && f[1] == "sim" && f[2] == "status" {
			zigStatus = f[3]
			continue
		}
		m, r, ok := parseSimLine(l)
		if !ok {
			t.Fatalf("bad sim line %q", l)
		}
		zig[m] = r
	}
	zigBest := strings.TrimPrefix(lines[len(lines)-1], "bestmove ")
	capped := montecarlo.EndgameLeafFallbacks.Load()
	want, best, status := goSim(t, cfg, cgpStr, automatic.DeriveSeed(c.seed, 0), c, 10)
	if montecarlo.EndgameLeafFallbacks.Load() != capped {
		// Go stops a leaf's search after 100 ms, the Zig engine after a
		// number of positions: a sim with a search Go cut short can differ.
		leafCapSkips++
		return
	}
	if len(want) != len(zig) {
		t.Fatalf("%s: Go simmed %d plays, Zig %d", cgpStr, len(want), len(zig))
	}
	for m, w := range want {
		z, ok := zig[m]
		if !ok {
			t.Fatalf("%s (%s): Zig did not sim %s: Go simmed %v, Zig %v; Zig said:\n  %s", cgpStr, cmd, m,
				slices.Sorted(maps.Keys(want)), slices.Sorted(maps.Keys(zig)), strings.Join(lines, "\n  "))
		}
		if w != z {
			t.Fatalf("%s (%s, %d threads): %s: Go %+v, Zig %+v; Zig said:\n  %s", cgpStr, cmd, threads, m, w, z, strings.Join(lines, "\n  "))
		}
	}
	if c.classic {
		if best != zigBest {
			t.Fatalf("%s (%s): Go picked %s, Zig %s", cgpStr, cmd, best, zigBest)
		}
		for _, r := range zig {
			if r.iters < c.iters {
				classicStops++
				break
			}
		}
	}
	if c.stop > 0 && (best != zigBest || status != zigStatus) {
		t.Fatalf("%s (%s, %d threads): Go picked %s (%s), Zig %s (%s)", cgpStr, cmd, threads, best, status, zigBest, zigStatus)
	}
	if c.stop > 0 {
		counts := map[int]bool{}
		for _, r := range zig {
			counts[r.iters] = true
		}
		if len(counts) > 1 {
			adaptiveSims++
		}
	}
}

// lastCandidate is the last of the nplays candidates goSim sims, as the
// engine reads moves.
func lastCandidate(t *testing.T, cfg *config.Config, cgpStr string, nplays int) string {
	t.Helper()
	g := parseCGP(t, cfg, cgpStr)
	plays := staticPlayer(t, cfg, g).GenerateMoves(nplays)
	return ucgiMove(plays[len(plays)-1], g.Alphabet())
}

// adaptiveSims counts the best-arm sims that got past the round-robin
// phase, where every play has the same number of rollouts.
var adaptiveSims int

// leafCapSkips counts the sims not compared because Go cut short an
// endgame leaf's search.
var leafCapSkips int

// classicStops counts mini-sims in which the classic rule dropped a play
// or stopped early.
var classicStops int

// simPositionsFrom plays a seeded static game and returns up to n of its
// positions, as CGPs with the opponent's rack hidden, spread over the turns
// that leave at least three tiles in the bag.
func simPositionsFrom(t *testing.T, cfg *config.Config, bc boardCase, seed [32]byte, n int) []string {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, bc.lexicon, bc.layout, bc.dist, game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "p1", RealName: "p1"}, {Nickname: "p2", RealName: "p2"}}
	g, err := game.NewGame(rules, players)
	if err != nil {
		t.Fatal(err)
	}
	g.SeedBag(seed)
	g.StartGame()
	p := staticPlayer(t, cfg, g)
	var all []string
	for g.Playing() == pb.PlayState_PLAYING && g.Bag().TilesRemaining() >= 3 {
		alph := g.Alphabet()
		me := g.PlayerOnTurn()
		all = append(all, fmt.Sprintf("%s %s/ %d/%d %d lex %s; ld %s; bdn %s;",
			g.Board().ToFEN(alph), g.RackFor(me).TilesOn().UserVisible(alph),
			g.PointsFor(me), g.PointsFor(1-me), g.ScorelessTurns(), bc.lexicon, bc.dist, bc.layout))
		m := turnplayer.GenBestStaticTurn(g, p, me)
		chosen := new(move.Move)
		chosen.CopyFrom(m)
		if err := g.PlayMove(chosen, false, 0); err != nil {
			t.Fatal(err)
		}
	}
	if len(all) <= n {
		return all
	}
	out := make([]string, n)
	for i := range out {
		out[i] = all[i*(len(all)-1)/(n-1+boolInt(n == 1))]
	}
	return out
}

// lowBagPositions plays seeded static games and returns up to n positions
// with one or two tiles in the bag, a game each, as CGPs.
func lowBagPositions(t *testing.T, cfg *config.Config, bc boardCase, seed [32]byte, n int) []string {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, bc.lexicon, bc.layout, bc.dist, game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "p1", RealName: "p1"}, {Nickname: "p2", RealName: "p2"}}
	var out []string
	for gi := 0; len(out) < n && gi < 4*n; gi++ {
		g, err := game.NewGame(rules, players)
		if err != nil {
			t.Fatal(err)
		}
		var s [32]byte
		copy(s[:], seed[:])
		s[0] ^= byte(gi)
		g.SeedBag(s)
		g.StartGame()
		p := staticPlayer(t, cfg, g)
		for g.Playing() == pb.PlayState_PLAYING {
			if bag := g.Bag().TilesRemaining(); bag >= 1 && bag <= 2 {
				alph := g.Alphabet()
				me := g.PlayerOnTurn()
				// Every other position gives three of the opponent's
				// tiles, known to be on their rack (as from a challenged
				// phony): the sim deals them those and four from the bag.
				// The others leave the rack out, its tiles in the bag.
				opp := ""
				if tiles := g.RackFor(1 - me).TilesOn(); len(out)%2 == 0 && len(tiles) >= 3 {
					opp = tilemapping.MachineWord(tiles[:3]).UserVisible(alph)
				}
				out = append(out, fmt.Sprintf("%s %s/%s %d/%d %d lex %s; ld %s; bdn %s;",
					g.Board().ToFEN(alph), g.RackFor(me).TilesOn().UserVisible(alph), opp,
					g.PointsFor(me), g.PointsFor(1-me), g.ScorelessTurns(), bc.lexicon, bc.dist, bc.layout))
				break
			}
			m := turnplayer.GenBestStaticTurn(g, p, g.PlayerOnTurn())
			chosen := new(move.Move)
			chosen.CopyFrom(m)
			if err := g.PlayMove(chosen, false, 0); err != nil {
				t.Fatal(err)
			}
		}
	}
	return out
}

// goSim sims the nplays best plays by static equity of a CGP position in
// Go's engine, single-threaded, seeded with seed at turn 0, and returns each
// play's statistics by move (in the Go engine's notation). The bag is sorted
// first: Go leaves it in whatever order building the game left it, the Zig
// engine in machine letter order, and the sim shuffles that order.
func goSim(t *testing.T, cfg *config.Config, cgpStr string, seed [32]byte, c simCase, nplays int) (map[string]simResult, string, string) {
	t.Helper()
	g := parseCGP(t, cfg, cgpStr)
	// The tiles the CGP gives the opponent are known to be on their rack.
	known := slices.Clone(g.RackFor(1 - g.PlayerOnTurn()).TilesOn())
	slices.Sort(g.Bag().Tiles())
	g.SeedBag(seed)
	p := staticPlayer(t, cfg, g)
	plays := p.GenerateMoves(nplays)
	leavesFile := ""
	if g.Rules().BoardName() == board.SuperCrosswordGameLayout {
		leavesFile = "super-leaves.klv2"
	}
	calc, err := equity.NewCombinedStaticCalculator(g.LexiconName(), cfg, leavesFile, "")
	if err != nil {
		t.Fatal(err)
	}
	s := &montecarlo.Simmer{}
	s.Init(g, []equity.EquityCalculator{calc}, calc, cfg)
	s.SetThreads(1)
	s.SetEndgameLeaves(c.leaves)
	s.SetBAIBagCycle(c.cycle)
	if err := s.PrepareSim(c.plies, plays); err != nil {
		t.Fatal(err)
	}
	// After PrepareSim, which clears it.
	if len(known) > 0 {
		s.SetKnownOppRack(known)
	}
	if c.log != nil {
		s.SetLogStream(c.log)
	}
	if c.keepLast {
		s.AvoidPruningMoves([]*move.Move{plays[len(plays)-1]})
	}
	if c.classic {
		s.SetStoppingCondition(montecarlo.Stop99)
		s.SetAutostopCheckInterval(64)
		s.SimSingleThread(c.iters, c.plies)
	} else if c.stop > 0 {
		if c.stop != 99 {
			t.Fatalf("stop %d not set up", c.stop)
		}
		s.SetStoppingCondition(montecarlo.Stop99)
		s.SetStopRule(montecarlo.StopRuleBAI)
		s.SetStopCapPerPlay(c.cap)
		s.SetBAIBestPlayCap(c.bestCap)
		if err := s.Simulate(context.Background()); err != nil {
			t.Fatal(err)
		}
	} else {
		s.SimSingleThread(c.iters, c.plies)
	}
	out := map[string]simResult{}
	ranked := s.PlaysByWinProb().PlaysNoLock()
	for _, sp := range ranked {
		out[ucgiMove(sp.Move(), g.Alphabet())] = simResult{
			win:    sp.WinProb() * 100,
			equity: sp.EquityMean(),
			iters:  sp.WinProbIterations(),
		}
	}
	return out, ucgiMove(ranked[0].Move(), g.Alphabet()), s.BAIStatus()
}
