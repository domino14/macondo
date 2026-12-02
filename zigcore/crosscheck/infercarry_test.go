package crosscheck

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/rangefinder"
)

// TestInferCarryCrossCheck makes two-turn reads in both engines: the
// opponent's play read, then reweighted by the read of their play before
// (with one move of ours between). Go reads both positions as
// compareInfer does and carries with RangeFinder.CarryFrom; the Zig engine
// is given the later position with the earlier one (`position ...
// earlier`) and reads with `go infer ... carry <power>`. The carried
// posteriors must be the same leaves with the same weights.
func TestInferCarryCrossCheck(t *testing.T) {
	t.Parallel()
	e := startEngine(t)
	e.Timeout = 5 * time.Minute
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	if err := e.Send("setoption name DataPath value " + dataPath); err != nil {
		t.Fatal(err)
	}
	const master = 20261202
	for _, bc := range boardCases {
		if bc.peg {
			continue
		}
		t.Run(bc.lexicon+"-"+bc.layout, func(t *testing.T) {
			skipLargeBoardInShort(t, bc)
			if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", bc.lexicon+".kwg")); err != nil {
				t.Skipf("no %s word graph", bc.lexicon)
			}
			pairs := carryPairsFrom(t, cfg, bc, automatic.DeriveSeed(master, 1), *inferPositions)
			for i, pr := range pairs {
				// Both powers on each pair: at its word, and tempered.
				for _, power := range []float64{1, 0.5} {
					compareCarry(t, e, cfg, pr, uint64(i+1), *inferBudget, power)
				}
			}
			t.Logf("%d two-turn reads match, at powers 1 and 0.5", len(pairs))
		})
	}
}

// carryPair is two plays by the same player read in turn: the earlier and
// the later, with one move of the other player's between.
type carryPair struct{ earlier, later inferCase }

// goReadAfter reads c's move as compareInfer does (the bag seeded from
// seed, one thread, budget mode), returning the read and the position
// after the move as the player on turn sees it, its lm the move.
func goReadAfter(t *testing.T, cfg *config.Config, c inferCase, seed uint64, budget int) (*rangefinder.RangeFinder, string) {
	t.Helper()
	g := parseCGP(t, cfg, c.before)
	g.SeedBag(automatic.DeriveSeed(seed, 0))
	alph := g.Alphabet()
	mover := g.PlayerOnTurn()
	m := new(move.Move)
	m.CopyFrom(c.m)
	lm := lastMoveNotation(m, g.Board(), alph)
	if err := g.PlayMove(m, true, 0); err != nil {
		t.Fatal(err)
	}
	me := g.PlayerOnTurn()
	after := fmt.Sprintf("%s %s/ %d/%d %d lex %s; ld %s; bdn %s; lm %s %d;",
		g.Board().ToFEN(alph), g.RackFor(me).TilesOn().UserVisible(alph),
		g.PointsFor(me), g.PointsFor(mover), g.ScorelessTurns(),
		g.LexiconName(), g.Rules().LetterDistributionName(), g.Rules().BoardName(), lm, m.Score())
	leaves := ""
	if g.Rules().BoardName() == board.SuperCrosswordGameLayout {
		leaves = "super-leaves.klv2"
	}
	calc, err := equity.NewCombinedStaticCalculator(g.LexiconName(), cfg, leaves, equity.PEGAdjustmentFilename)
	if err != nil {
		t.Fatal(err)
	}
	rf := &rangefinder.RangeFinder{}
	rf.Init(g, []equity.EquityCalculator{calc}, cfg)
	rf.SetThreads(1)
	rf.SetTauCap(0.1)
	rf.SetBudget(budget)
	if err := rf.PrepareFinder(g.RackFor(me).TilesOn()); err != nil {
		t.Fatalf("%s: Go: %v", after, err)
	}
	if err := rf.Infer(context.Background()); err != nil {
		t.Fatalf("%s: Go: %v", after, err)
	}
	return rf, after
}

func compareCarry(t *testing.T, e *Engine, cfg *config.Config, pr carryPair, seed uint64, budget int, power float64) {
	t.Helper()
	prev, earlier := goReadAfter(t, cfg, pr.earlier, seed, budget)
	prev = prev.Snapshot()
	cur, later := goReadAfter(t, cfg, pr.later, seed, budget)
	racks, ok := cur.CarryFrom(prev, power)
	if !ok {
		t.Fatalf("%s: Go carried nothing", later)
	}
	alph := parseCGP(t, cfg, pr.later.before).Alphabet()
	maxW := 0.0
	for _, r := range racks {
		maxW = math.Max(maxW, r.Weight)
	}
	want := map[string]float64{}
	for _, r := range racks {
		want[tilemapping.MachineWord(r.Leave).UserVisible(alph)] = r.Weight / maxW
	}

	if err := e.Send("position cgp " + later + " earlier " + earlier); err != nil {
		t.Fatal(err)
	}
	lines, err := e.Command(fmt.Sprintf("go infer budget %d seed %d top 100000000 carry %v", budget, seed, power), "bestmove")
	if err != nil {
		t.Fatalf("%s: %v", later, err)
	}
	var carry string
	got := map[string]float64{}
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case strings.HasPrefix(l, "info infer carry "):
			carry = l
		case len(f) >= 8 && f[2] == "leave" && f[6] == "weight":
			w, _ := strconv.ParseFloat(f[7], 64)
			got[f[3]] = w
		}
	}
	if carry == "" || strings.Contains(carry, " held 1 ") {
		t.Fatalf("%s: Zig carried no read: %q", later, lines)
	}
	if len(got) != len(want) {
		t.Fatalf("%s: Go carried %d leaves, Zig %d", later, len(want), len(got))
	}
	for leave, w := range want {
		z, ok := got[leave]
		if !ok {
			t.Fatalf("%s: Zig has no %s", later, leave)
		}
		// Go's weights are scaled to the heaviest here, Zig's in the
		// engine: the same divisions of the same products.
		if math.Abs(z-w) > 1e-12*math.Max(1, w) {
			t.Fatalf("%s: power %v: %s Go %v, Zig %v", later, power, leave, w, z)
		}
	}
}

// carryPairsFrom plays a static game and keeps up to n pairs of readable
// plays by one player two turns apart (tiles left in the bag after each),
// spread over it.
func carryPairsFrom(t *testing.T, cfg *config.Config, bc boardCase, seed [32]byte, n int) []carryPair {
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
	// Each turn's case, nil when its move can't be read.
	var turns []*inferCase
	for g.Playing() == pb.PlayState_PLAYING {
		alph := g.Alphabet()
		me := g.PlayerOnTurn()
		before := fmt.Sprintf("%s %s/%s %d/%d %d lex %s; ld %s; bdn %s;",
			g.Board().ToFEN(alph), g.RackFor(me).TilesOn().UserVisible(alph),
			g.RackFor(1-me).TilesOn().UserVisible(alph),
			g.PointsFor(me), g.PointsFor(1-me), g.ScorelessTurns(), bc.lexicon, bc.dist, bc.layout)
		m := turnplayer.GenBestStaticTurn(g, p, me)
		chosen := new(move.Move)
		chosen.CopyFrom(m)
		// A tile play of one to six tiles (exchanges carry nothing).
		readable := chosen.Action() == move.MoveTypePlay && chosen.TilesPlayed() < game.RackTileLimit
		if readable && g.Bag().TilesRemaining() > chosen.TilesPlayed() {
			turns = append(turns, &inferCase{before: before, m: chosen})
		} else {
			turns = append(turns, nil)
		}
		if err := g.PlayMove(chosen, false, 0); err != nil {
			t.Fatal(err)
		}
	}
	var all []carryPair
	for i := 0; i+2 < len(turns); i++ {
		if turns[i] != nil && turns[i+2] != nil {
			all = append(all, carryPair{earlier: *turns[i], later: *turns[i+2]})
		}
	}
	if len(all) <= n {
		return all
	}
	out := make([]carryPair, n)
	for i := range out {
		out[i] = all[i*(len(all)-1)/(n-1+boolInt(n == 1))]
	}
	return out
}
