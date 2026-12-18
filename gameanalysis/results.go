package gameanalysis

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// SimPlayResult holds per-play statistics from Monte Carlo simulation.
type SimPlayResult struct {
	MoveDescription string
	Score           int
	Leave           string
	IsBingo         bool
	WinProb         float64
	WinProbStdErr   float64
	Equity          float64
	EquityStdErr    float64
	Iterations      int
	// The rollouts whose bag emptied and whose endgame a search scored, and
	// the play's win probability (0-1) over them alone.
	EndgameRollouts int
	EndgameWinProb  float64
	// The time its rollouts took, in milliseconds, over all threads.
	RolloutMs float64
	// Exact: the play empties the bag and was scored by solving every
	// endgame it can lead to, not by rollouts. Of those: how many, how many
	// it loses and ties, and the chance (0-1) the deal leads to a loss or a
	// tie.
	Exact         bool
	ExactEndgames int
	ExactLost     int
	ExactTied     int
	ExactLossProb float64
	ExactTieProb  float64
	PlyStats      []*PlyStatResult
	IsPlayedMove  bool
	IsIgnored     bool
}

// PlyStatResult holds per-ply score and bingo statistics for a simmed play.
type PlyStatResult struct {
	Ply        int
	ScoreMean  float64
	ScoreStdev float64
	BingoPct   float64
	// The rollouts that reached this ply.
	Rollouts int
}

// PEGPlayResult holds per-play statistics from the pre-endgame solver.
type PEGPlayResult struct {
	MoveDescription string
	Score           int
	Leave           string
	IsBingo         bool
	WinProb         float64
	Outcomes        []*PEGOutcomeResult
	HasSpread       bool
	AvgSpread       float64
	IsPlayedMove    bool
	IsIgnored       bool
	// The orderings it won, drew and lost (sums of chances, with the
	// practical model).
	Wins, Draws, Losses float64
}

// PEGOutcomeResult holds a single tile-draw outcome from PEG analysis: a
// mixed one (the practical model) has the chances of a win, a draw and a
// loss, a sure one a 1 for its result.
type PEGOutcomeResult struct {
	Tiles           string // human-readable, e.g. "A", "EI"
	Outcome         string // "win", "draw", "loss", "mixed", "unknown"
	Count           int
	Win, Draw, Loss float64
}

// EndgameVariationResult holds a move sequence from endgame analysis.
type EndgameVariationResult struct {
	Moves       []*EndgameMoveResult
	FinalSpread int16
}

// EndgameMoveResult is a single move within an endgame variation.
type EndgameMoveResult struct {
	MoveDescription string
	Score           int
	MoveNumber      int
	// IsEstimated marks a move past the search horizon: the solver played the
	// position out greedily from where the search stopped, so this is a
	// plausible continuation rather than a proven one. MoveDescription is left
	// clean so each client can render the distinction its own way.
	IsEstimated bool
}

// GamePhase represents the phase of the game based on tiles remaining in bag.
type GamePhase int

const (
	// PhaseEarlyMid represents early/mid game (>7 tiles in bag)
	PhaseEarlyMid GamePhase = iota
	// PhaseEarlyPreEndgame represents early pre-endgame (2-7 tiles in bag)
	PhaseEarlyPreEndgame
	// PhasePreEndgame represents pre-endgame (1 tile in bag, uses PEG solver)
	PhasePreEndgame
	// PhaseEndgame represents endgame (0 tiles in bag, uses negamax)
	PhaseEndgame
)

// String returns a string representation of the game phase.
func (p GamePhase) String() string {
	switch p {
	case PhaseEarlyMid:
		return "Early"
	case PhaseEarlyPreEndgame:
		return "EarlyPE"
	case PhasePreEndgame:
		return "PEG"
	case PhaseEndgame:
		return "Endgame"
	default:
		return "Unknown"
	}
}

// TurnAnalysis contains the analysis results for a single turn.
type TurnAnalysis struct {
	TurnNumber  int
	PlayerIndex int
	PlayerName  string
	Rack        string
	Phase       GamePhase
	TilesInBag  int // Number of tiles in bag at this turn

	// The move that was actually played
	PlayedMove *move.Move
	// The optimal move according to analysis
	OptimalMove *move.Move
	// The moves as written for display, the letters they play through in
	// parentheses (10A (CAR)AT): set by the analysis, which has the board,
	// and all there is of the moves when loaded from storage
	// (PlayedMove/OptimalMove are nil). Read them with PlayedDescription and
	// OptimalDescription.
	PlayedMoveStr  string
	OptimalMoveStr string

	// For sim/PEG phases - win probability
	PlayedWinProb  float64
	OptimalWinProb float64
	WinProbLoss    float64 // OptimalWinProb - PlayedWinProb

	// For endgame phase - spread difference
	SpreadLoss         int16 // How much worse the played move is compared to optimal
	OptimalFinalSpread int16 // The final spread with the optimal move (endgame only)
	CurrentSpread      int   // The spread before this move (endgame only, for blown endgame detection)

	// Whether the played move cost nothing measurable: either it is the move
	// the engine picked, or it ties that move. Several plays can share the best
	// final spread in an endgame, and a sim can't separate plays whose win
	// probabilities are within its own noise, so this is not move identity.
	WasOptimal bool

	// Mistake categorization
	MistakeCategory string // "Small", "Medium", "Large", or empty if optimal
	BlownEndgame    bool   // True if the mistake changed a win to a loss/tie in endgame

	// Bingo tracking
	OptimalIsBingo bool // True if the optimal move is a bingo (7 tiles)
	PlayedIsBingo  bool // True if the played move is a bingo (7 tiles)
	MissedBingo    bool // True if optimal was a bingo but player didn't play a bingo

	// Phony handling
	IsPhony         bool // The played move was a phony
	PhonyChallenged bool // A phony that was challenged off
	MissedChallenge bool // Player failed to challenge opponent's phony

	// KnownOppRack contains the known opponent tiles (if any) used in analysis.
	// This is populated when the opponent's phony was challenged off, exposing their rack.
	KnownOppRack string

	// The sim (sim phases): its rollouts, wall time in milliseconds, threads,
	// and the depth of its endgame searches (0 if it searched none).
	SimRollouts     int64
	SimMs           int64
	SimThreads      int
	SimEndgamePlies int

	// The pre-endgame (its phase): the depth of its endgames it finished
	// and the depth asked for, how it ended (done, movetime), the
	// endgames it solved, its wall time in milliseconds, the orderings of
	// the bag each play is valued over, and its model (pessimistic or
	// practical).
	PEGDepth     int
	PEGPlies     int
	PEGStatus    string
	PEGEndgames  int64
	PEGMs        int64
	PEGOrderings int
	PEGModel     string

	// The read, in an analysis that reads (AnalysisConfig.ReadBudget):
	// SimRead if the sim dealt the opponent's racks from a read of their
	// last play, its leaves and bits; ReadSkipped why it read none.
	SimRead     bool
	ReadLeaves  int
	ReadBits    float64
	ReadSkipped string

	// Enriched data (v2+)
	TopSimPlays        []*SimPlayResult
	TopPEGPlays        []*PEGPlayResult
	PrincipalVariation *EndgameVariationResult
	OtherVariations    []*EndgameVariationResult
}

// PlayerSummary contains aggregate statistics for a player across the game.
type PlayerSummary struct {
	PlayerName     string
	TurnsPlayed    int
	OptimalMoves   int
	AvgWinProbLoss float64

	// Mistake breakdown
	SmallMistakes  int
	MediumMistakes int
	LargeMistakes  int

	MistakeIndex float64 // Sum of mistake points (0.2 for small, 0.5 for medium, 1.0 for large)
	EstimatedELO float64 // Estimated ELO based on mistake index

	// Bingo tracking
	AvailableBingos int // Number of turns where optimal move was a bingo
	MissedBingos    int // Number of times player didn't play a bingo when optimal was a bingo
}

// GameAnalysisResult contains the complete analysis results for a game.
type GameAnalysisResult struct {
	Turns           []*TurnAnalysis
	PlayerSummaries [2]*PlayerSummary
	AnalysisVersion int
	AnalyzerVersion string
	// ReadBudget is the mini-sims each sim read the opponent's leave
	// with (AnalysisConfig.ReadBudget; 0: no reads).
	ReadBudget int
	// Failed is the turns whose analysis failed, after a retry on a
	// restarted engine (SetRestart): they are missing from Turns.
	Failed []*TurnFailure
}

// TurnFailure is a turn the analysis failed on: its event index, who was
// on turn and the rack the game gives them, the position as they saw it (a
// CGP, to reproduce it), and why.
type TurnFailure struct {
	Turn   int
	Player string
	Rack   string
	CGP    string
	Err    error
}

// Error gives the turn as Woogles numbers it (from one, as TurnNumber), its
// position and the error.
func (f *TurnFailure) Error() string {
	return fmt.Sprintf("turn %d (%s): %v", f.Turn+1, f.CGP, f.Err)
}

// Explain says what went wrong on the turn for the players who will read
// it, and what to change in the game when they can: the turn as Woogles
// numbers it, then Reason.
func (f *TurnFailure) Explain() string {
	who := fmt.Sprintf("Turn %d", f.Turn+1)
	if f.Player != "" {
		who += " (" + f.Player + ")"
	}
	return who + ": " + f.Reason()
}

// Reason is Explain without the turn: what went wrong, and what to change
// in the game when they can. The app names the turn as its scorecard does.
func (f *TurnFailure) Reason() string {
	player := "the player on turn"
	if f.Player != "" {
		player = f.Player
	}
	var refused *siuengine.RefusedError
	if errors.As(f.Err, &refused) && slices.Contains(strings.Fields(refused.Msg), "rack-not-full") {
		// A pre-endgame needs the whole rack; an annotated game can give
		// only some of it.
		have := "no rack"
		if f.Rack != "" {
			have = fmt.Sprintf("the rack %s, %d tiles", f.Rack, utf8.RuneCountInString(f.Rack))
		}
		return fmt.Sprintf("the game gives %s %s, but with tiles left in the bag %s had %d. "+
			"Edit the game to give %s's whole rack on this turn, then request the analysis again.",
			player, have, player, game.RackTileLimit, player)
	}
	return "the engine could not analyze this turn."
}

// maxExplained is the most failed turns FailureReport explains.
const maxExplained = 3

// FailureReport says why the analysis failed, for the players who will
// read it on Woogles: what went wrong on the first few failed turns, then
// the first one's position and error, to reproduce it. Empty if no turn
// failed.
func (r *GameAnalysisResult) FailureReport() string {
	if len(r.Failed) == 0 {
		return ""
	}
	var b strings.Builder
	n := min(len(r.Failed), maxExplained)
	for _, f := range r.Failed[:n] {
		b.WriteString(f.Explain() + "\n")
	}
	switch more := len(r.Failed) - n; more {
	case 0:
	case 1:
		b.WriteString("1 more turn failed too.\n")
	default:
		fmt.Fprintf(&b, "%d more turns failed too.\n", more)
	}
	fmt.Fprintf(&b, "\nDetails: %v", r.Failed[0])
	return b.String()
}

// PlayedDescription is the played move as written for display.
func (t *TurnAnalysis) PlayedDescription() string {
	return describeOr(t.PlayedMoveStr, t.PlayedMove)
}

// OptimalDescription is the best move as written for display.
func (t *TurnAnalysis) OptimalDescription() string {
	return describeOr(t.OptimalMoveStr, t.OptimalMove)
}

// describeOr is desc, or without one m's description without the board.
func describeOr(desc string, m *move.Move) string {
	if desc != "" || m == nil {
		return desc
	}
	return strings.TrimSpace(m.ShortDescription())
}
