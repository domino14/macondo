package gameanalysis

import (
	"testing"

	"github.com/matryer/is"
)

// An analysis that reads has each sim read the opponent's last play
// first, and says what the read found, or why there was none (on the
// first move there's no play to read); it's kept in the saved analysis.
func TestAnalysisReads(t *testing.T) {
	is := is.New(t)
	reads := func(ac *AnalysisConfig) { ac.ReadBudget = 50 }
	ta, err := analyzeTurnWith(t, "../gcgio/testdata/doug_v_emely.gcg", "NWL23", 2, reads)
	is.NoErr(err)
	is.True(ta.SimRead)
	is.True(ta.ReadLeaves > 0)
	is.Equal(ta.ReadSkipped, "")

	first, err := analyzeTurnWith(t, "../gcgio/testdata/doug_v_emely.gcg", "NWL23", 0, reads)
	is.NoErr(err)
	is.True(!first.SimRead)
	is.True(first.ReadSkipped != "")

	// No reads: nothing said of one.
	plain, err := analyzeTurn(t, "../gcgio/testdata/doug_v_emely.gcg", "NWL23", 2)
	is.NoErr(err)
	is.True(!plain.SimRead && plain.ReadSkipped == "" && plain.ReadLeaves == 0)

	// Saved and read back.
	r := &GameAnalysisResult{Turns: []*TurnAnalysis{ta, first}, ReadBudget: 50, PlayerSummaries: [2]*PlayerSummary{{}, {}}}
	back := GameAnalysisResultFromProto(r.ToProto())
	is.Equal(back.ReadBudget, 50)
	is.True(back.Turns[0].SimRead)
	is.Equal(back.Turns[0].ReadLeaves, ta.ReadLeaves)
	is.Equal(back.Turns[0].ReadBits, ta.ReadBits)
	is.Equal(back.Turns[1].ReadSkipped, first.ReadSkipped)
}
