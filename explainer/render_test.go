package explainer

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/simstats"
)

// Where rollouts emptied the bag, the plies say how much of each came from
// endgame search lines, and a section says how the endgames came out;
// where none did, neither appears.
func TestRenderEndgames(t *testing.T) {
	is := is.New(t)
	f := &PositionFacts{Candidates: []simstats.CandidateStats{
		{Play: "1A VERITE", Rollouts: 300, EndgameRollouts: 300, EndgameWinPct: 15.3,
			Plies: []simstats.CandidatePlyStats{{Ply: 1, MeanScore: 33, Iterations: 300, Searched: 300}}},
		{Play: "15H VER(G)E", Rollouts: 300, EndgameRollouts: 150, EndgameWinPct: 25.7,
			Plies: []simstats.CandidatePlyStats{{Ply: 1, MeanScore: 37.6, Iterations: 300}}},
	}}
	plies := f.renderPlies()
	is.True(strings.Contains(plies, "Endgame%"))
	is.True(strings.Contains(plies, "1A VERITE            33.00     0.00      0.00      100"))
	eg := f.renderEndgames()
	is.True(strings.Contains(eg, "### Endgames the rollouts reached"))
	is.True(strings.Contains(eg, "15H VER(G)E          50           25.7"))

	f.Candidates[0].EndgameRollouts, f.Candidates[1].EndgameRollouts = 0, 0
	f.Candidates[0].Plies[0].Searched = 0
	is.True(!strings.Contains(f.renderPlies(), "Endgame%"))
	is.Equal(f.renderEndgames(), "")
}
