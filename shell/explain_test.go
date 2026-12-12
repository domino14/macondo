package shell

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/simstats"
)

// The position from docs/manual/ai-explainability.md: 40 points down with
// ACDEPQU, nine in the bag.
const explainPosition = "COXA2B2ROPING/3T1DINGY5/3t2ZO1AINEE1/3A3V2FOWTH/3S3A2FOE1U/" +
	"1LEKE2T1MY3T/2RELATIVE4I/ARED3N5BA/7g5R1/12WO1/12HA1/12ID1/12ME1/13N1/" +
	"11JUST ACDEPQU/ 400/440 0 lex CSW24;"

// engineShell is a shell with the Zig engine and no terminal, closed when
// the test ends.
func engineShell(t *testing.T) *ShellController {
	t.Helper()
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		path, _ = filepath.Abs("../zigcore/zig-out/bin/macondo-zig")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigZigEngine, path)
	opts := NewShellOptions()
	opts.SetDefaults(cfg)
	sc := &ShellController{config: cfg, options: opts}
	t.Cleanup(sc.Cleanup)
	return sc
}

// explainSim sims the top plays of the example position in the engine, as
// `explain` does, and gives the explainer's analyzer of it.
func explainSim(t *testing.T, plays int) (*ShellController, *explainer.Analyzer) {
	t.Helper()
	sc := engineShell(t)
	if err := sc.loadCGP(explainPosition); err != nil {
		t.Fatal(err)
	}
	return sc, simForExplainer(t, sc, plays)
}

func simForExplainer(t *testing.T, sc *ShellController, plays int) *explainer.Analyzer {
	t.Helper()
	is := is.New(t)
	is.NoErr(sc.genMoves(plays))
	is.NoErr(sc.runEngineSimWait(CmdOptions{"plies": {"3"}, "stop": {"99"}, "stopcap": {"120"}}, ""))
	an := explainer.NewAnalyzer()
	an.SetLeaveValue(sc.engineLeaveValue)
	an.SetGame(sc.game)
	return an
}

func TestBuildFactsEndToEnd(t *testing.T) {
	if testing.Short() {
		t.Skip("runs a simulation")
	}
	is := is.New(t)
	sc, an := explainSim(t, 8)

	f, err := an.BuildFacts(engineSimResult{sc}, sc.simStats, nil, nil)
	is.NoErr(err)

	// The position, read off the game rather than described in prose.
	is.Equal(f.Rack, "ACDEPQU")
	is.Equal(f.Lexicon, "CSW24")
	is.Equal(f.Spread, -40)
	// The CGP gives the opponent no rack, so all 16 unseen tiles count as bag.
	is.Equal(f.BagCount, 16)
	is.Equal(f.OppRackSize, 0)
	is.Equal(f.UnseenCount, 16)
	is.Equal(f.UnseenVowels+f.UnseenConsonants+f.UnseenBlanks, 16)
	is.Equal(f.Phase, explainer.PhaseMidgame)
	is.True(!f.Flags["pre_endgame"]) // 16 in the bag is never a pre-endgame
	is.True(f.Flags["behind_early"])
	is.True(f.Flags["turnover_relevant"]) // second half, power tiles unseen

	// Candidates come out best first, and the play strings carry no table
	// padding. The sim stops by best-arm identification, so the first is its
	// pick, by win% plus a small spread term: a play it could not tell apart
	// from it may show a slightly higher win%. The rest are by win%.
	is.True(f.BestArm)
	is.True(len(f.Candidates) > 1)
	for _, c := range f.Candidates {
		is.Equal(c.Play, strings.TrimSpace(c.Play))
	}
	for i := 2; i < len(f.Candidates); i++ {
		is.True(f.Candidates[i-1].WinPct >= f.Candidates[i].WinPct)
	}
	is.Equal(f.Best.Play, f.Candidates[0].Play)

	// Follow-ups came from the sim, and each one has a verdict attached.
	is.True(f.PlayStats != nil)
	for _, fu := range f.Followups {
		is.Equal(len(fu.WayRequirements), len(fu.Ways))
		for _, req := range fu.WayRequirements {
			is.True(req == "none" || req == "requires opponent play" ||
				strings.HasPrefix(req, "requires us to play "))
		}
	}

	// Lane stats were computed for the top candidates, and every reply is
	// accounted for one way or another.
	is.True(len(f.Lanes) > 1)
	for _, lc := range f.Lanes {
		attributed := lc.Stats.Placements + lc.Stats.SingleTile + lc.Stats.Scoreless
		is.True(attributed <= lc.Stats.Total)
		for _, l := range lc.Stats.Lanes {
			is.True(strings.HasPrefix(l.Label, "row ") || strings.HasPrefix(l.Label, "column "))
			is.True(l.MaxScore >= int(l.MeanScore))
			is.True(l.BestPlay != "")
		}
	}

	p, err := explainer.BuildPrompt(f, false)
	is.NoErr(err)
	for _, want := range []string{
		"### Position",
		"### Candidate plays",
		"### Next two plies per candidate",
		"### Our follow-up play",
		"## Your explanation for why ",
	} {
		if !strings.Contains(p.User, want) {
			t.Errorf("prompt is missing %q", want)
		}
	}
	// The deep plies are simulated but not sent: nobody can reason about a
	// mean score five plies out, and the win% already accounts for them.
	is.True(!strings.Contains(p.User, "Ply 3"))

	// A follow-up play the model might ask about resolves through the tools,
	// with no parsing of the prompt involved.
	if len(f.Followups) > 0 {
		lookup, err := an.LookupFuturePlay(f.Followups[0].Play)
		is.NoErr(err)
		is.True(len(lookup.Ways) > 0)
	}
}

// A play compared against gets the best play's treatment: it is kept
// through the trim, and given its own follow-up and lane analysis.
func TestComparisonEndToEnd(t *testing.T) {
	if testing.Short() {
		t.Skip("runs a simulation")
	}
	is := is.New(t)
	sc, an := explainSim(t, 14)

	all := engineSimResult{sc}.CandidateStats()
	is.True(len(all) > 8) // more than the explainer shows: the trim is exercised
	worst := all[len(all)-1]

	f, err := an.BuildFacts(engineSimResult{sc}, sc.simStats,
		&explainer.ComparisonRequest{Move: worst.Move, FromHistory: true}, nil)
	is.NoErr(err)
	is.True(f.Comparison != nil)

	c := f.Comparison
	is.Equal(c.Play, worst.Play)
	is.True(c.FromHistory)
	is.True(!c.WasBest)
	is.Equal(c.Rival.Play, worst.Play)

	// It survived the cut even though it finished last.
	is.True(slices.ContainsFunc(f.Candidates, func(cs simstats.CandidateStats) bool {
		return cs.Play == worst.Play
	}))

	// It got the same analysis the best play gets.
	is.True(c.RivalPlayStats != nil)
	is.Equal(len(c.RivalFollowups), len(c.RivalPlayStats.OurFollowups))

	// The worst play by win% cannot be ahead of the best one.
	is.True(c.Deltas.WinPct >= 0)

	// And it is in the board-dynamics set, however low it ranked.
	lanePlays := []string{}
	for _, lc := range f.Lanes {
		lanePlays = append(lanePlays, lc.Play)
	}
	is.True(slices.Contains(lanePlays, worst.Play))
	is.Equal(f.Lanes[0].Play, f.Best.Play) // the best play still leads

	p, err := explainer.BuildPrompt(f, false)
	is.NoErr(err)
	is.True(strings.Contains(p.User, "### Head to head"))
	is.True(strings.Contains(p.User, "### What the simulation saw after "+worst.Play))

	// Naming the top play gets a comparison against the runner-up instead,
	// so there is still something to explain.
	f, err = an.BuildFacts(engineSimResult{sc}, sc.simStats,
		&explainer.ComparisonRequest{Move: all[0].Move}, nil)
	is.NoErr(err)
	is.True(f.Comparison != nil)
	is.True(f.Comparison.WasBest)
	is.Equal(f.Comparison.Play, f.Best.Play)
	is.Equal(f.Comparison.Rival.Play, f.Candidates[1].Play)
	is.True(f.Flags["comparison_was_best"])
}

// A play the simulation never evaluated can't be compared against, and that
// has to be a skipped comparison rather than a failed explanation.
func TestUnsimmedComparisonIsSkipped(t *testing.T) {
	if testing.Short() {
		t.Skip("runs a simulation")
	}
	is := is.New(t)
	sc := engineShell(t)
	is.NoErr(sc.loadCGP(explainPosition))

	// A legal play on this board that the sim is never given: far down the
	// move list. (The engine keeps only its last search's results, so the
	// list comes before the sim.)
	is.NoErr(sc.genMoves(60))
	other := sc.curPlayList[len(sc.curPlayList)-1]
	an := simForExplainer(t, sc, 8)

	f, err := an.BuildFacts(engineSimResult{sc}, sc.simStats, &explainer.ComparisonRequest{Move: other}, nil)
	is.NoErr(err)
	is.Equal(f.Comparison, nil)
	is.True(!f.Flags["has_comparison"])
}
