package explainer

import (
	"strings"
	"testing"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/simstats"
	"github.com/domino14/macondo/turnplayer"
)

// The explainer's tests on a real sim run the engine's, through the shell
// (shell/explain_test.go). These are the explainer's own.

// The position from docs/manual/ai-explainability.md: 40 points down with
// ACDEPQU, nine in the bag.
const examplePosition = "COXA2B2ROPING/3T1DINGY5/3t2ZO1AINEE1/3A3V2FOWTH/3S3A2FOE1U/" +
	"1LEKE2T1MY3T/2RELATIVE4I/ARED3N5BA/7g5R1/12WO1/12HA1/12ID1/12ME1/13N1/" +
	"11JUST ACDEPQU/ 400/440 0 lex CSW24;"

// testAnalyzer is an analyzer of the position in cgpStr.
func testAnalyzer(t *testing.T, cgpStr string) *Analyzer {
	t.Helper()
	cfg := config.DefaultConfig()
	g, err := cgp.ParseCGP(cfg, cgpStr)
	if err != nil {
		t.Fatal(err)
	}
	g.RecalculateBoard()
	g.SetBackupMode(game.InteractiveGameplayMode)
	tp := &turnplayer.BaseTurnPlayer{Game: g.Game}
	an := NewAnalyzer()
	an.SetGame(tp)
	an.SetLeaveValue(testLeaveValue(t, cfg, tp))
	return an
}

// testLeaveValue is a leave's value in tp's lexicon, from the leave file:
// what the shell gets from the engine.
func testLeaveValue(t *testing.T, cfg *config.Config, tp *turnplayer.BaseTurnPlayer) func(string) (float64, error) {
	t.Helper()
	elc, err := equity.NewExhaustiveLeaveCalculator(tp.LexiconName(), cfg, "")
	if err != nil {
		t.Fatal(err)
	}
	return func(leave string) (float64, error) {
		mw, err := tilemapping.ToMachineWord(leave, tp.Bag().LetterDistribution().TileMapping())
		if err != nil {
			return 0, err
		}
		return elc.LeaveValue(mw), nil
	}
}

// cannedSim is a sim's results without a sim: its candidates, best first,
// and nothing seen in the rollouts.
type cannedSim struct{ candidates []simstats.CandidateStats }

func (s cannedSim) CandidateStats() []simstats.CandidateStats { return s.candidates }
func (s cannedSim) Iterations() int                           { return 120 }
func (s cannedSim) BestArm() bool                             { return false }

func (s cannedSim) Heatmap(string, int) ([]int, error)                 { return make([]int, 225), nil }
func (s cannedSim) Followups(string, int) ([]simstats.Followup, error) { return nil, nil }
func (s cannedSim) Scores(string, int) (map[int]int, error)            { return map[int]int{}, nil }
func (s cannedSim) Lanes(string, int) (*simstats.EngineLanes, error) {
	return &simstats.EngineLanes{}, nil
}
func (s cannedSim) BingoPct(string, int) (float64, error) { return 0, nil }
func (s cannedSim) Tiles() (map[tilemapping.MachineLetter]int, map[tilemapping.MachineLetter]int, int, error) {
	return map[tilemapping.MachineLetter]int{}, map[tilemapping.MachineLetter]int{}, 0, nil
}

func (s cannedSim) Leave(play string) (string, error) {
	for _, c := range s.candidates {
		if c.Play == play {
			return c.Leave, nil
		}
	}
	return "", nil
}

// cannedExample is the example position with plays (as the shell writes
// them), ranked in that order.
func cannedExample(t *testing.T, plays ...string) (*Analyzer, cannedSim, *simstats.SimStats) {
	t.Helper()
	is := is.New(t)
	an := testAnalyzer(t, examplePosition)
	g := an.game
	var sim cannedSim
	for i, p := range plays {
		m, err := g.ParseMove(g.PlayerOnTurn(), false, strings.Fields(DottedPlay(p)), false)
		is.NoErr(err)
		sim.candidates = append(sim.candidates, simstats.CandidateStats{
			Move: m, Play: p, Leave: m.LeaveString(), Score: m.Score(),
			TilesPlayed: m.TilesPlayed(), IsBingo: m.BingoPlayed(),
			WinPct: 40 - float64(i), WinPctCI: 2, Equity: float64(m.Score()), EquityCI: 3,
			Rollouts: 120,
		})
	}
	return an, sim, simstats.NewEngineSimStats(sim, g.Game)
}
