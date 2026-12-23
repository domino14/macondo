package gameanalysis

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// bingoTurns are a player's turns: a bingo missed; bingos played, the best
// play, another bingo and none; ties on win%, one of them costing points;
// and endgames that lose points and don't.
var bingoTurns = []struct {
	name            string
	phase           GamePhase
	optimal, played bool
	winLoss         float64
	spreadLoss      int16
	missed          bool
}{
	{"missed", PhaseEarlyMid, true, false, 0.27, 0, true},
	{"the best play", PhaseEarlyMid, true, true, 0, 0, false},
	{"another bingo", PhaseEarlyMid, true, true, 0.05, 0, false},
	{"a bingo, the best play none", PhaseEarlyPreEndgame, false, true, 0.034, 0, false},
	{"no bingo about", PhaseEarlyMid, false, false, 0.1, 0, false},
	{"the same win% within noise", PhaseEarlyMid, true, false, 0.002, 0, false},
	{"the same win%, fewer points", PhasePreEndgame, true, false, 0, 9, true},
	{"an endgame's points", PhaseEndgame, true, false, 0, 12, true},
	{"an endgame's tie", PhaseEndgame, true, false, 0, 0, false},
}

// A turn misses a bingo only if that cost something; a player's count is of
// the turns a bingo was best: not a bingo played when something else was
// best, nor a turn when another move was as good.
func TestMissedBingos(t *testing.T) {
	is := is.New(t)
	r := &GameAnalysisResult{PlayerSummaries: [2]*PlayerSummary{{TurnsPlayed: len(bingoTurns)}, {}}}
	for _, b := range bingoTurns {
		ta := &TurnAnalysis{Phase: b.phase, OptimalIsBingo: b.optimal, PlayedIsBingo: b.played, WinProbLoss: b.winLoss, SpreadLoss: b.spreadLoss}
		finalizeGrade(ta)
		is.Equal(ta.MissedBingo, b.missed) // b.name
		r.Turns = append(r.Turns, ta)
	}
	New(&config.Config{}, DefaultAnalysisConfig(), "").calculatePlayerSummaries(r)
	is.Equal(r.PlayerSummaries[0].AvailableBingos, 5)
	is.Equal(r.PlayerSummaries[0].MissedBingos, 3)
}

// An analysis an earlier Macondo saved is counted the same way when it's
// read: it called every turn whose best play was a bingo a chance at one.
func TestSettleBingos(t *testing.T) {
	is := is.New(t)
	p := &pb.GameAnalysisResult{PlayerSummaries: []*pb.PlayerSummary{{AvailableBingos: 7, MissedBingos: 5}, {AvailableBingos: 1, MissedBingos: 1}}}
	for _, b := range bingoTurns {
		ta := &TurnAnalysis{Phase: b.phase, WinProbLoss: b.winLoss, SpreadLoss: b.spreadLoss}
		p.Turns = append(p.Turns, &pb.TurnAnalysis{Phase: phaseToProto(b.phase), OptimalIsBingo: b.optimal, PlayedIsBingo: b.played,
			MissedBingo: b.optimal && !b.played, WinProbLoss: b.winLoss, SpreadLoss: int32(b.spreadLoss), MistakeSize: mistakeSizeToProto(categorizeMistake(ta))})
	}
	r := GameAnalysisResultFromProto(p)
	for i, b := range bingoTurns {
		is.Equal(r.Turns[i].MissedBingo, b.missed) // b.name
	}
	is.Equal(r.PlayerSummaries[0].AvailableBingos, 5)
	is.Equal(r.PlayerSummaries[0].MissedBingos, 3)
	is.Equal(r.PlayerSummaries[1].AvailableBingos, 0)

	// Without its turns, its counts stay.
	p = &pb.GameAnalysisResult{PlayerSummaries: []*pb.PlayerSummary{{AvailableBingos: 3, MissedBingos: 1}}}
	SettleBingos(p)
	is.Equal(p.PlayerSummaries[0].AvailableBingos, int32(3))
}
