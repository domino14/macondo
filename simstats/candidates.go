package simstats

import "github.com/domino14/macondo/move"

// CandidateStats and CandidatePlyStats are a sim's candidate plays as
// data, for anything that reasons about the numbers (the explainer) rather
// than reading the shell's tables.

// CandidatePlyStats is one ply's worth of results for a candidate play. Ply is
// 1-based, matching the "**Ply N**" headings in ScoreDetails.
type CandidatePlyStats struct {
	Ply        int     `json:"ply"`
	Ours       bool    `json:"ours"`
	MeanScore  float64 `json:"mean_score"`
	Stdev      float64 `json:"stdev"`
	BingoPct   float64 `json:"bingo_pct"`
	Iterations int     `json:"iterations"`
	// Searched: of those rollouts, the ones that reached the ply along an
	// endgame search's line, after the bag emptied.
	Searched int `json:"searched,omitempty"`
}

// CandidateStats is everything the simulation knows about one candidate play.
type CandidateStats struct {
	// Move is the play itself. Match against it rather than against Play when
	// it matters that two notations can mean the same move - on an empty
	// board a vertical opener is a transposition of its horizontal twin.
	Move *move.Move `json:"-"`
	// Play is in playthrough notation, e.g. "5D (S)PIC(A)".
	Play        string `json:"play"`
	Leave       string `json:"leave"`
	Score       int    `json:"score"`
	TilesPlayed int    `json:"tiles_played"`
	IsBingo     bool   `json:"is_bingo"`
	// UsesBlank is true if the play spends a blank.
	UsesBlank bool `json:"uses_blank"`
	// WinPct and Equity carry 99% confidence half-widths, the same intervals
	// EquityStats prints.
	WinPct   float64 `json:"win_pct"`
	WinPctCI float64 `json:"win_pct_ci"`
	Equity   float64 `json:"equity"`
	EquityCI float64 `json:"equity_ci"`
	// Ignored plays were cut off early by the stopping condition; they are
	// the ones EquityStats marks with an ❌.
	Ignored bool `json:"ignored"`
	// Rollouts is how many times the play was rolled out. It is the per-play
	// count behind Plies[i].Iterations, which counts only the rollouts that
	// got as far as that ply, so the two differ when games end mid-rollout.
	Rollouts int                 `json:"rollouts"`
	Plies    []CandidatePlyStats `json:"plies"`
	// EndgameRollouts: the rollouts that reached an empty bag and were
	// scored by searching the endgame, and the win % in them.
	EndgameRollouts int     `json:"endgame_rollouts,omitempty"`
	EndgameWinPct   float64 `json:"endgame_win_pct,omitempty"`
}
