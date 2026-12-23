package gameanalysis

import (
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// ToProto converts GameAnalysisResult to protobuf message
func (r *GameAnalysisResult) ToProto() *pb.GameAnalysisResult {
	turns := make([]*pb.TurnAnalysis, len(r.Turns))
	for i, turn := range r.Turns {
		turns[i] = turn.ToProto()
	}

	playerSummaries := make([]*pb.PlayerSummary, len(r.PlayerSummaries))
	for i, summary := range r.PlayerSummaries {
		playerSummaries[i] = summary.ToProto()
	}

	return &pb.GameAnalysisResult{
		Turns:           turns,
		PlayerSummaries: playerSummaries,
		AnalysisVersion: int32(r.AnalysisVersion),
		AnalyzerVersion: r.AnalyzerVersion,
		ReadBudget:      int32(r.ReadBudget),
	}
}

// ToProto converts TurnAnalysis to protobuf message
func (t *TurnAnalysis) ToProto() *pb.TurnAnalysis {
	return &pb.TurnAnalysis{
		TurnNumber:         int32(t.TurnNumber),
		PlayerIndex:        int32(t.PlayerIndex),
		PlayerName:         t.PlayerName,
		Rack:               t.Rack,
		Phase:              phaseToProto(t.Phase),
		TilesInBag:         int32(t.TilesInBag),
		PlayedMove:         t.PlayedDescription(),
		PlayedScore:        int32(t.PlayedMove.Score()),
		OptimalMove:        t.OptimalDescription(),
		OptimalScore:       int32(t.OptimalMove.Score()),
		WinProbLoss:        t.WinProbLoss,
		SpreadLoss:         int32(t.SpreadLoss),
		WasOptimal:         t.WasOptimal,
		MistakeSize:        mistakeSizeToProto(t.MistakeCategory),
		BlownEndgame:       t.BlownEndgame,
		IsPhony:            t.IsPhony,
		PhonyChallenged:    t.PhonyChallenged,
		MissedChallenge:    t.MissedChallenge,
		OptimalIsBingo:     t.OptimalIsBingo,
		PlayedIsBingo:      t.PlayedIsBingo,
		MissedBingo:        t.MissedBingo,
		KnownOppRack:       t.KnownOppRack,
		SimRollouts:        t.SimRollouts,
		SimMs:              t.SimMs,
		SimThreads:         int32(t.SimThreads),
		SimEndgamePlies:    int32(t.SimEndgamePlies),
		SimRead:            t.SimRead,
		ReadLeaves:         int32(t.ReadLeaves),
		ReadBits:           t.ReadBits,
		ReadSkipped:        t.ReadSkipped,
		PegDepth:           int32(t.PEGDepth),
		PegPlies:           int32(t.PEGPlies),
		PegStatus:          t.PEGStatus,
		PegEndgames:        t.PEGEndgames,
		PegMs:              t.PEGMs,
		PegOrderings:       int32(t.PEGOrderings),
		PegModel:           t.PEGModel,
		TopSimPlays:        simPlaysToProto(t.TopSimPlays),
		TopPegPlays:        pegPlaysToProto(t.TopPEGPlays),
		PrincipalVariation: endgameVarToProto(t.PrincipalVariation),
		OtherVariations:    endgameVarsToProto(t.OtherVariations),
	}
}

func simPlaysToProto(plays []*SimPlayResult) []*pb.SimmedPlayInfo {
	if len(plays) == 0 {
		return nil
	}
	result := make([]*pb.SimmedPlayInfo, len(plays))
	for i, p := range plays {
		plyStats := make([]*pb.PlyStats, len(p.PlyStats))
		for j, ps := range p.PlyStats {
			plyStats[j] = &pb.PlyStats{
				Ply:        int32(ps.Ply),
				ScoreMean:  ps.ScoreMean,
				ScoreStdev: ps.ScoreStdev,
				BingoPct:   ps.BingoPct,
				Rollouts:   int32(ps.Rollouts),
			}
		}
		result[i] = &pb.SimmedPlayInfo{
			MoveDescription: p.MoveDescription,
			Score:           int32(p.Score),
			Leave:           p.Leave,
			IsBingo:         p.IsBingo,
			WinProb:         p.WinProb,
			WinProbStderr:   p.WinProbStdErr,
			Equity:          p.Equity,
			EquityStderr:    p.EquityStdErr,
			Iterations:      int32(p.Iterations),
			EndgameRollouts: int32(p.EndgameRollouts),
			EndgameWinProb:  p.EndgameWinProb,
			RolloutMs:       p.RolloutMs,
			Exact:           p.Exact,
			ExactEndgames:   int32(p.ExactEndgames),
			ExactLost:       int32(p.ExactLost),
			ExactTied:       int32(p.ExactTied),
			ExactLossProb:   p.ExactLossProb,
			ExactTieProb:    p.ExactTieProb,
			PlyStats:        plyStats,
			IsPlayedMove:    p.IsPlayedMove,
			IsIgnored:       p.IsIgnored,
		}
	}
	return result
}

func pegPlaysToProto(plays []*PEGPlayResult) []*pb.PEGPlayInfo {
	if len(plays) == 0 {
		return nil
	}
	result := make([]*pb.PEGPlayInfo, len(plays))
	for i, p := range plays {
		outcomes := make([]*pb.PEGOutcomeInfo, len(p.Outcomes))
		for j, o := range p.Outcomes {
			outcomes[j] = &pb.PEGOutcomeInfo{
				Tiles:   o.Tiles,
				Outcome: pegOutcomeStrToProto(o.Outcome),
				Count:   int32(o.Count),
				Win:     o.Win,
				Draw:    o.Draw,
				Loss:    o.Loss,
			}
		}
		result[i] = &pb.PEGPlayInfo{
			MoveDescription: p.MoveDescription,
			Score:           int32(p.Score),
			Leave:           p.Leave,
			IsBingo:         p.IsBingo,
			WinProb:         p.WinProb,
			Outcomes:        outcomes,
			HasSpread:       p.HasSpread,
			AvgSpread:       p.AvgSpread,
			IsPlayedMove:    p.IsPlayedMove,
			IsIgnored:       p.IsIgnored,
			Wins:            p.Wins,
			Draws:           p.Draws,
			Losses:          p.Losses,
		}
	}
	return result
}

func pegOutcomeStrToProto(s string) pb.PEGOutcomeType {
	switch s {
	case "win":
		return pb.PEGOutcomeType_PEG_OUTCOME_WIN
	case "draw":
		return pb.PEGOutcomeType_PEG_OUTCOME_DRAW
	case "loss":
		return pb.PEGOutcomeType_PEG_OUTCOME_LOSS
	case "mixed":
		return pb.PEGOutcomeType_PEG_OUTCOME_MIXED
	default:
		return pb.PEGOutcomeType_PEG_OUTCOME_UNKNOWN
	}
}

func endgameVarToProto(v *EndgameVariationResult) *pb.EndgameVariation {
	if v == nil {
		return nil
	}
	moves := make([]*pb.EndgameMove, len(v.Moves))
	for i, m := range v.Moves {
		moves[i] = &pb.EndgameMove{
			MoveDescription: m.MoveDescription,
			Score:           int32(m.Score),
			MoveNumber:      int32(m.MoveNumber),
			IsEstimated:     m.IsEstimated,
		}
	}
	return &pb.EndgameVariation{
		Moves:       moves,
		FinalSpread: int32(v.FinalSpread),
	}
}

func endgameVarsToProto(vars []*EndgameVariationResult) []*pb.EndgameVariation {
	if len(vars) == 0 {
		return nil
	}
	result := make([]*pb.EndgameVariation, len(vars))
	for i, v := range vars {
		result[i] = endgameVarToProto(v)
	}
	return result
}

// ToProto converts PlayerSummary to protobuf message
func (p *PlayerSummary) ToProto() *pb.PlayerSummary {
	return &pb.PlayerSummary{
		PlayerName:      p.PlayerName,
		TurnsPlayed:     int32(p.TurnsPlayed),
		OptimalMoves:    int32(p.OptimalMoves),
		AvgWinProbLoss:  p.AvgWinProbLoss,
		SmallMistakes:   int32(p.SmallMistakes),
		MediumMistakes:  int32(p.MediumMistakes),
		LargeMistakes:   int32(p.LargeMistakes),
		MistakeIndex:    p.MistakeIndex,
		EstimatedElo:    p.EstimatedELO,
		AvailableBingos: int32(p.AvailableBingos),
		MissedBingos:    int32(p.MissedBingos),
	}
}

// SettleBingos sets which turns of an analysis missed a bingo, and each
// player's counts of them, by today's rules (missedBingo): one saved, or
// made elsewhere, by an earlier Macondo counted otherwise. The counts of
// an analysis without its turns stay as they are.
func SettleBingos(p *pb.GameAnalysisResult) {
	if len(p.Turns) == 0 {
		return
	}
	for _, ps := range p.PlayerSummaries {
		ps.AvailableBingos, ps.MissedBingos = 0, 0
	}
	for _, t := range p.Turns {
		t.MissedBingo = missedBingo(t.OptimalIsBingo, t.PlayedIsBingo, mistakeSizeFromProto(t.MistakeSize))
		if i := int(t.PlayerIndex); i >= 0 && i < len(p.PlayerSummaries) {
			if bingoWasBest(t.OptimalIsBingo, t.PlayedIsBingo, t.MissedBingo) {
				p.PlayerSummaries[i].AvailableBingos++
			}
			if t.MissedBingo {
				p.PlayerSummaries[i].MissedBingos++
			}
		}
	}
}

// GameAnalysisResultFromProto constructs a GameAnalysisResult from a proto message.
// The returned struct has PlayerSummaries fully populated, and turns populated with
// display-string fields (move descriptions and scores from proto).
// PlayedMove and OptimalMove fields are nil since they require live game state.
// Its missed bingos are settled (SettleBingos), in p too.
func GameAnalysisResultFromProto(p *pb.GameAnalysisResult) *GameAnalysisResult {
	SettleBingos(p)
	r := &GameAnalysisResult{
		AnalysisVersion: int(p.AnalysisVersion),
		AnalyzerVersion: p.AnalyzerVersion,
		ReadBudget:      int(p.ReadBudget),
	}

	// Populate turns with display fields (PlayedMove/OptimalMove are nil since
	// they require live game state; use PlayedMoveStr/OptimalMoveStr for display)
	r.Turns = make([]*TurnAnalysis, len(p.Turns))
	for i, pt := range p.Turns {
		r.Turns[i] = &TurnAnalysis{
			TurnNumber:      int(pt.TurnNumber),
			PlayerIndex:     int(pt.PlayerIndex),
			PlayerName:      pt.PlayerName,
			Rack:            pt.Rack,
			Phase:           phaseFromProto(pt.Phase),
			TilesInBag:      int(pt.TilesInBag),
			PlayedMoveStr:   pt.PlayedMove,
			OptimalMoveStr:  pt.OptimalMove,
			WinProbLoss:     pt.WinProbLoss,
			SpreadLoss:      int16(pt.SpreadLoss),
			WasOptimal:      pt.WasOptimal,
			MistakeCategory: mistakeSizeFromProto(pt.MistakeSize),
			BlownEndgame:    pt.BlownEndgame,
			IsPhony:         pt.IsPhony,
			PhonyChallenged: pt.PhonyChallenged,
			MissedChallenge: pt.MissedChallenge,
			MissedBingo:     pt.MissedBingo,
			OptimalIsBingo:  pt.OptimalIsBingo,
			PlayedIsBingo:   pt.PlayedIsBingo,
			KnownOppRack:    pt.KnownOppRack,
			SimRead:         pt.SimRead,
			ReadLeaves:      int(pt.ReadLeaves),
			ReadBits:        pt.ReadBits,
			ReadSkipped:     pt.ReadSkipped,
		}
	}

	// Populate player summaries (used for batch stats aggregation)
	for i, ps := range p.PlayerSummaries {
		if i >= 2 {
			break
		}
		r.PlayerSummaries[i] = &PlayerSummary{
			PlayerName:      ps.PlayerName,
			TurnsPlayed:     int(ps.TurnsPlayed),
			OptimalMoves:    int(ps.OptimalMoves),
			AvgWinProbLoss:  ps.AvgWinProbLoss,
			SmallMistakes:   int(ps.SmallMistakes),
			MediumMistakes:  int(ps.MediumMistakes),
			LargeMistakes:   int(ps.LargeMistakes),
			MistakeIndex:    ps.MistakeIndex,
			EstimatedELO:    ps.EstimatedElo,
			AvailableBingos: int(ps.AvailableBingos),
			MissedBingos:    int(ps.MissedBingos),
		}
	}

	return r
}

func phaseFromProto(p pb.GamePhase) GamePhase {
	switch p {
	case pb.GamePhase_PHASE_EARLY_MID:
		return PhaseEarlyMid
	case pb.GamePhase_PHASE_EARLY_PREENDGAME:
		return PhaseEarlyPreEndgame
	case pb.GamePhase_PHASE_PREENDGAME:
		return PhasePreEndgame
	case pb.GamePhase_PHASE_ENDGAME:
		return PhaseEndgame
	default:
		return PhaseEarlyMid
	}
}

func mistakeSizeFromProto(size pb.MistakeSize) string {
	switch size {
	case pb.MistakeSize_SMALL:
		return "Small"
	case pb.MistakeSize_MEDIUM:
		return "Medium"
	case pb.MistakeSize_LARGE:
		return "Large"
	default:
		return ""
	}
}

func phaseToProto(phase GamePhase) pb.GamePhase {
	switch phase {
	case PhaseEarlyMid:
		return pb.GamePhase_PHASE_EARLY_MID
	case PhaseEarlyPreEndgame:
		return pb.GamePhase_PHASE_EARLY_PREENDGAME
	case PhasePreEndgame:
		return pb.GamePhase_PHASE_PREENDGAME
	case PhaseEndgame:
		return pb.GamePhase_PHASE_ENDGAME
	default:
		return pb.GamePhase_PHASE_EARLY_MID
	}
}

func mistakeSizeToProto(category string) pb.MistakeSize {
	switch category {
	case "Small":
		return pb.MistakeSize_SMALL
	case "Medium":
		return pb.MistakeSize_MEDIUM
	case "Large":
		return pb.MistakeSize_LARGE
	default:
		return pb.MistakeSize_NO_MISTAKE
	}
}
