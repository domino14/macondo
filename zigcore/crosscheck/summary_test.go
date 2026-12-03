package crosscheck

import (
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/montecarlo/stats"
)

// TestSimSummaryCrossCheck sims positions in both engines, single-threaded
// with the same seed, and compares what an interface reads after a sim:
// the Zig engine's `result` answers against Macondo's montecarlo/stats
// (heat maps, lanes) and against the Go sim's rollout log read the way its
// play and tile stats read it (follow-ups, the opponent's racks). The
// rollouts are the same, so every count must be.
func TestSimSummaryCrossCheck(t *testing.T) {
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
	const master = 20261129
	for _, bc := range boardCases {
		if bc.peg {
			continue
		}
		t.Run(bc.lexicon+"-"+bc.layout, func(t *testing.T) {
			skipLargeBoardInShort(t, bc)
			if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", bc.lexicon+".kwg")); err != nil {
				t.Skipf("no %s word graph", bc.lexicon)
			}
			n := 2
			if testing.Short() {
				n = 1
			}
			for i, cgpStr := range simPositionsFrom(t, cfg, bc, automatic.DeriveSeed(master, 0), n) {
				compareSummary(t, e, cfg, cgpStr, 2+i%2, *simIterations, uint64(i+1))
			}
		})
	}
}

func compareSummary(t *testing.T, e *Engine, cfg *config.Config, cgpStr string, plies, iters int, seed uint64) {
	t.Helper()
	// Go: the sim of goSim's plain case, its rollouts logged.
	g := parseCGP(t, cfg, cgpStr)
	slices.Sort(g.Bag().Tiles())
	g.SeedBag(automatic.DeriveSeed(seed, 0))
	plays := staticPlayer(t, cfg, g).GenerateMoves(10)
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
	s.SetEndgameLeaves(false)
	if err := s.SetCollectHeatmap(true); err != nil {
		t.Fatal(err)
	}
	defer s.CleanupTempFile()
	if err := s.PrepareSim(plies, plays); err != nil {
		t.Fatal(err)
	}
	s.SimSingleThread(iters, plies)
	logs, err := s.ReadHeatmap()
	if err != nil {
		t.Fatal(err)
	}
	bp, err := bot.NewBotTurnPlayerFromGame(g, &bot.BotConfig{Config: *cfg, LeavesFile: leavesFile}, pb.BotRequest_HASTY_BOT)
	if err != nil {
		t.Fatal(err)
	}
	ss := stats.NewSimStats(s, bp.Game)

	// Zig: the same sim.
	if err := e.Send("setoption name Threads value 1"); err != nil {
		t.Fatal(err)
	}
	if err := e.Send("position cgp " + cgpStr); err != nil {
		t.Fatal(err)
	}
	cmd := fmt.Sprintf("go sim depth %d iterations %d candidates 10 seed %d leaves 0", plies, iters, seed)
	if _, err := e.Command(cmd, "bestmove"); err != nil {
		t.Fatalf("%s: %v", cgpStr, err)
	}
	query := func(q string) []string {
		lines, err := e.Command("result "+q, "resultok")
		if err != nil {
			t.Fatalf("%s: result %s: %v", cgpStr, q, err)
		}
		return lines[:len(lines)-1]
	}
	where := func(m string, ply int) string { return fmt.Sprintf("%s (%s), %s ply %d", cgpStr, cmd, m, ply) }

	// Each candidate's description in Go's log, by its normalized form.
	desc := map[string]string{}
	for _, it := range logs {
		for _, lp := range it.Plays {
			desc[stats.Normalize(lp.Play)] = lp.Play
		}
	}
	for _, m := range plays {
		zm := ucgiMove(m, g.Alphabet())
		gd, ok := desc[goNormalized(zm)]
		if !ok {
			t.Fatalf("%s: %s not in Go's log", cgpStr, zm)
		}
		for ply := 0; ply < plies; ply++ {
			compareHeatmap(t, ss, query(fmt.Sprintf("heatmap %s %d", zm, ply+1)), gd, ply, where(zm, ply))
			compareLanes(t, ss, query(fmt.Sprintf("lanes %s %d", zm, ply+1)), query(fmt.Sprintf("scores %s %d", zm, ply+1)), gd, ply, where(zm, ply))
			if ply < 2 {
				compareFollowups(t, logs, query(fmt.Sprintf("followups %s %d", zm, ply+1)), gd, ply, where(zm, ply))
			}
		}
	}
	compareTiles(t, logs, query("tiles"), g.Alphabet(), cgpStr)
}

// goNormalized writes a move from an engine line (in the Go engine's
// notation: dots for through tiles, `exch.`) as montecarlo/stats
// normalizes the plays in its log: `8D Q.IZ`, `exchange ABC`, `pass`.
func goNormalized(m string) string {
	switch {
	case m == "pass":
		return "pass"
	case strings.HasPrefix(m, "exch."):
		return "exchange " + m[len("exch."):]
	}
	return strings.Replace(m, ".", " ", 1)
}

// values reads the key/value pairs of an info line after its first n
// tokens.
func values(t *testing.T, l string, n int) map[string]string {
	t.Helper()
	f := strings.Fields(l)
	v := map[string]string{}
	for i := n; i+1 < len(f); i += 2 {
		v[f[i]] = f[i+1]
	}
	return v
}

func atoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("not a number: %q", s)
	}
	return n
}

func compareHeatmap(t *testing.T, ss *stats.SimStats, lines []string, gd string, ply int, where string) {
	t.Helper()
	if len(lines) != 1 || !strings.HasPrefix(lines[0], "info heatmap ") {
		t.Fatalf("%s: heatmap answer %q", where, lines)
	}
	f := strings.Fields(lines[0])
	at := slices.Index(f, "counts")
	counts := f[at+1:]
	hm, err := ss.CalculateHeatmap(gd, ply)
	if err != nil {
		t.Fatal(err)
	}
	sq := hm.Squares()
	if len(counts) != len(sq)*len(sq) {
		t.Fatalf("%s: %d squares, Go %d", where, len(counts), len(sq)*len(sq))
	}
	// Go keeps each square's hits as a fraction of the most hit.
	most := 0
	for _, c := range counts {
		most = max(most, atoi(t, c))
	}
	for i, c := range counts {
		want := sq[i/len(sq)][i%len(sq)].FractionOfMax()
		got := float64(atoi(t, c)) / float64(most)
		if math.Float64bits(got) != math.Float64bits(want) && !(math.IsNaN(got) && math.IsNaN(want)) {
			t.Fatalf("%s: square %d: Zig %s of %d hits, Go %v of the most", where, i, c, most, want)
		}
	}
}

func compareLanes(t *testing.T, ss *stats.SimStats, lines, scores []string, gd string, ply int, where string) {
	t.Helper()
	ls, err := ss.CalculateLaneStats(gd, ply)
	if err != nil {
		t.Fatal(err)
	}
	sum := values(t, lines[len(lines)-1], 2)
	got := [4]int{atoi(t, sum["total"]), atoi(t, sum["placements"]), atoi(t, sum["single"]), atoi(t, sum["scoreless"])}
	if want := [4]int{ls.Total, ls.Placements, ls.SingleTile, ls.Scoreless}; got != want {
		t.Fatalf("%s: total, placements, single, scoreless: Zig %v, Go %v", where, got, want)
	}
	// Big replies, from the score histogram.
	big := 0
	for _, p := range strings.Fields(scores[0])[slices.Index(strings.Fields(scores[0]), "counts")+1:] {
		sc, n, _ := strings.Cut(p, ":")
		if atoi(t, sc) >= stats.BigReplyScore {
			big += atoi(t, n)
		}
	}
	if big != ls.BigReplies {
		t.Fatalf("%s: big replies: Zig %d, Go %d", where, big, ls.BigReplies)
	}
	if len(lines)-1 != len(ls.Lanes) {
		t.Fatalf("%s: Zig %d lanes, Go %d", where, len(lines)-1, len(ls.Lanes))
	}
	for _, l := range lines[:len(lines)-1] {
		v := values(t, l, 2)
		lane := v["lane"]
		vertical := lane[0] >= 'A'
		index := 0
		if vertical {
			index = int(lane[0] - 'A')
		} else {
			index = atoi(t, lane) - 1
		}
		gl := ls.Lane(vertical, index)
		if gl == nil {
			t.Fatalf("%s: lane %s not in Go's", where, lane)
		}
		mean, _ := strconv.ParseFloat(v["meanscore"], 64)
		f := strings.Fields(l)
		best := f[len(f)-1]
		if atoi(t, v["count"]) != gl.Count || mean != gl.MeanScore || atoi(t, v["maxscore"]) != gl.MaxScore ||
			atoi(t, v["bingos"]) != gl.BingoCount || goNormalized(best) != stats.Normalize(gl.BestPlay) {
			t.Fatalf("%s: lane %s: Zig %q, Go %+v", where, lane, l, *gl)
		}
	}
}

// followup is a follow-up move as Macondo's play stats tally it: the first
// score and bingo seen, and how often.
type followup struct {
	score int
	bingo bool
	count int
}

func compareFollowups(t *testing.T, logs []montecarlo.LogIteration, lines []string, gd string, ply int, where string) {
	t.Helper()
	want := map[string]followup{}
	total := 0
	for _, it := range logs {
		for _, lp := range it.Plays {
			if stats.Normalize(lp.Play) != stats.Normalize(gd) || len(lp.Plies) <= ply {
				continue
			}
			np := lp.Plies[ply]
			total++
			key := stats.Normalize(np.Play)
			f, ok := want[key]
			if !ok {
				f = followup{score: np.Pts, bingo: np.Bingo}
			}
			f.count++
			want[key] = f
		}
	}
	got := map[string]followup{}
	for _, l := range lines[:len(lines)-1] {
		v := values(t, l, 2)
		got[goNormalized(v["reply"])] = followup{score: atoi(t, v["score"]), bingo: v["bingo"] == "1", count: atoi(t, v["count"])}
	}
	sum := values(t, lines[len(lines)-1], 2)
	if atoi(t, sum["total"]) != total || sum["other"] != "0" {
		t.Fatalf("%s: follow-ups %q, Go %d in all", where, lines[len(lines)-1], total)
	}
	if !maps.Equal(got, want) {
		for k, w := range want {
			if got[k] != w {
				t.Fatalf("%s: follow-up %s: Zig %+v, Go %+v", where, k, got[k], w)
			}
		}
		for k, z := range got {
			if _, ok := want[k]; !ok {
				t.Fatalf("%s: follow-up %s: Zig %+v, not in Go's", where, k, z)
			}
		}
	}
}

func compareTiles(t *testing.T, logs []montecarlo.LogIteration, lines []string, alph *tilemapping.TileMapping, where string) {
	t.Helper()
	// As CalculateTileStats reads the log: the opponent's rack at their
	// reply, in every rollout that made one.
	present, count := map[string]int{}, map[string]int{}
	racks := 0
	for _, it := range logs {
		for _, lp := range it.Plays {
			if len(lp.Plies) == 0 {
				continue
			}
			racks++
			seen := map[string]bool{}
			mls, err := tilemapping.ToMachineLetters(lp.Plies[0].Rack, alph)
			if err != nil {
				t.Fatal(err)
			}
			for _, ml := range mls {
				tile := ml.UserVisible(alph, false)
				count[tile]++
				if !seen[tile] {
					present[tile]++
					seen[tile] = true
				}
			}
		}
	}
	gotPresent, gotCount := map[string]int{}, map[string]int{}
	for _, l := range lines[:len(lines)-1] {
		f := strings.Fields(l)
		v := values(t, l, 3)
		gotPresent[f[2]] = atoi(t, v["present"])
		gotCount[f[2]] = atoi(t, v["count"])
	}
	if v := values(t, lines[len(lines)-1], 2); atoi(t, v["racks"]) != racks {
		t.Fatalf("%s: %d racks, Go %d", where, atoi(t, v["racks"]), racks)
	}
	if !maps.Equal(gotPresent, present) || !maps.Equal(gotCount, count) {
		t.Fatalf("%s: tiles: Zig %v %v, Go %v %v", where, gotPresent, gotCount, present, count)
	}
}
