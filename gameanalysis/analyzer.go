package gameanalysis

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// CurrentAnalysisVersion is incremented when the analysis output format gains new fields.
// The browse table shows ✓ for versions >= 2.
const CurrentAnalysisVersion = 2

// blowoutWinProbThreshold is the win probability threshold below which (or above
// 1 minus which) the game is considered a blowout. Matches the sim autostopper's
// minReasonableWProb — at these extremes win% is meaningless and equity/spread
// is used instead.
const blowoutWinProbThreshold = 0.005

// Spread-loss thresholds for mistake categorization.
const (
	spreadSmall  = 7
	spreadMedium = 15

	// Doubled thresholds used for early/mid blowout positions.
	spreadSmallBlowout  = 15
	spreadMediumBlowout = 30
)

// Search depths for the analyzer's exact solvers. Pinned here rather than left
// to the solvers' own defaults, so that retuning those for interactive or bot
// use does not silently change what analysis reports.
const (
	// analyzerEndgamePlies is the depth of the single endgame solve per turn.
	// Analysis wants a proven answer and runs offline, so it can afford more
	// than the interactive default; deepened, a hard endgame stopped by
	// analyzerEndgameTime answers with the last depth it finished.
	analyzerEndgamePlies = 14

	// analyzerPEGEndgamePlies is the depth of each endgame solved inside a
	// pre-endgame. The pre-endgame runs one per candidate play per tile draw,
	// so this multiplies out quickly.
	analyzerPEGEndgamePlies = 4

	// analyzerLeafPlies is the depth of the endgame searches that score the
	// sim's rollouts whose bag empties (then greedy playouts).
	analyzerLeafPlies = 2

	// analyzerLeafEnum: a candidate play that empties the bag is scored by
	// every endgame it can lead to, when there are at most this many (the
	// engine's leafenum; zigcore/DECISIONS.md), each searched 2 plies and
	// the close ones 4.
	analyzerLeafEnum = 1000

	// analyzerEndgameTime and analyzerPEGTime are the most an endgame's or
	// a pre-endgame's turn takes; deepened, either answers with the last
	// depth it finished.
	analyzerEndgameTime = 5 * time.Minute
	analyzerPEGTime     = 5 * time.Minute

	// analyzerSpreadRollouts are the rollouts each of two plays gets in
	// spreadLossBySim: about half a point's standard error
	// with one tile in the bag.
	analyzerSpreadRollouts = 2000

	// AnalyzerPEGMaxBag is the most tiles in the bag a pre-endgame is
	// solved with (AnalysisConfig.PEGMaxBag): each tile more multiplies its
	// time.
	AnalyzerPEGMaxBag = 3
)

// AnalysisConfig holds configuration for game analysis
type AnalysisConfig struct {
	// Early/mid game (>7 tiles in bag)
	SimPlaysEarlyMid int
	SimPliesEarlyMid int
	SimStopEarlyMid  int // 90, 95, 98, 99, or 999

	// Early pre-endgame (2-7 tiles in bag)
	SimPlaysEarlyPreEndgame int
	SimPliesEarlyPreEndgame int
	SimStopEarlyPreEndgame  int

	// SimBestPlayCap stops a sim once its leading play has been rolled out
	// this many times, even if the sim has not told it apart from the rest;
	// 0 for no such stop. It keeps the analysis from spending most of its
	// time on plays that are nearly as good as each other.
	SimBestPlayCap int

	// SimLeafBag is how full the bag may be for a sim's rollouts to search
	// the endgames they reach (2 plies, then greedy playouts) instead of
	// playing them out statically: right about 99 times in 100 against
	// exact solves, at about 17 times the sim's time. 0: the engine's (2);
	// below 0: none.
	SimLeafBag int

	// ReadBudget, if positive, has each sim read the opponent's leave from
	// their last play first, with this many mini-sims, and deal their
	// racks from the read rather than at random (the app's reads: 2-ply
	// mini-sims of 200 iterations, the temperature fitted to the bag and
	// capped at 0.1). A read costs about a short sim's time. 0: no reads
	// (the default, and a volunteer's).
	ReadBudget int

	// Pre-endgame (1 tile in bag, or up to PEGMaxBag) - uses PEG solver
	PEGEarlyCutoff bool
	// PEGPlies is the depth of each endgame the pre-endgame solves.
	PEGPlies int
	// PEGMaxBag is the most tiles in the bag the pre-endgame is solved
	// with, rather than the early pre-endgame's sim (1 to
	// AnalyzerPEGMaxBag).
	PEGMaxBag int
	// PEGModel is how the pre-endgame's later turns are played: "" or
	// "pessimistic" (the opponent replies as if they knew the bag), or
	// "practical" (both sides solve it from what they can see).
	PEGModel string
	// PEGTime is the most a pre-endgame's turn takes.
	PEGTime time.Duration

	// EndgamePlies and EndgameTime are the endgame's depth and the most
	// its turn takes.
	EndgamePlies int
	EndgameTime  time.Duration

	Threads int

	// Optional: analyze only one player (-1 = both, 0 = player 0, 1 = player 1, or player nickname)
	OnlyPlayer       int
	OnlyPlayerByName string
	// SkipPartialRacks skips the moves whose recorded rack is only part
	// of the player's (WholeRacks), as a record from a scoresheet often
	// has only the tiles played. Otherwise such a move is judged from the
	// tiles given, and a pre-endgame refuses it (the failure says to give
	// the whole rack).
	SkipPartialRacks bool

	// UseExposedOppRacks enables using opponent rack information revealed
	// through challenged phonies when analyzing the subsequent turn.
	UseExposedOppRacks bool
}

// DefaultAnalysisConfig returns sensible defaults
func DefaultAnalysisConfig() *AnalysisConfig {
	return &AnalysisConfig{
		SimPlaysEarlyMid:        100,
		SimPliesEarlyMid:        5,
		SimStopEarlyMid:         99,
		SimPlaysEarlyPreEndgame: 100,
		SimPliesEarlyPreEndgame: 10,
		SimStopEarlyPreEndgame:  99,
		SimBestPlayCap:          10000,
		SimLeafBag:              7,
		PEGEarlyCutoff:          true,
		PEGPlies:                analyzerPEGEndgamePlies,
		PEGMaxBag:               1,
		PEGTime:                 analyzerPEGTime,
		EndgamePlies:            analyzerEndgamePlies,
		EndgameTime:             analyzerEndgameTime,
		Threads:                 0, // 0 means use default
		OnlyPlayer:              -1,
		UseExposedOppRacks:      true, // Enable by default for more accurate analysis
	}
}

// check is why the searches can't run with c, nil if they can: every
// depth and time is given (none is taken to be a default).
func (c *AnalysisConfig) check() error {
	switch {
	case c.PEGPlies < 1:
		return fmt.Errorf("the pre-endgame's endgames need at least one ply, not %d", c.PEGPlies)
	case c.EndgamePlies < 1:
		return fmt.Errorf("the endgame needs at least one ply, not %d", c.EndgamePlies)
	case c.PEGTime <= 0 || c.EndgameTime <= 0:
		return errors.New("the pre-endgame's and the endgame's turns need a time limit")
	case c.PEGMaxBag < 1 || c.PEGMaxBag > AnalyzerPEGMaxBag:
		return fmt.Errorf("the pre-endgame is solved with 1 to %d tiles in the bag, not %d", AnalyzerPEGMaxBag, c.PEGMaxBag)
	}
	switch c.PEGModel {
	case "", "pessimistic", "practical":
	default:
		return fmt.Errorf("no pre-endgame model %q", c.PEGModel)
	}
	return nil
}

// Analyzer analyzes completed games
type Analyzer struct {
	cfg         *config.Config
	analysisCfg *AnalysisConfig
	version     string
	// engine runs the analysis's searches (SetEngine).
	engine *siuengine.Engine
	// restart gives a fresh engine after a turn failed (SetRestart).
	restart func() (*siuengine.Engine, error)
	// progress is told of each turn done (SetProgress).
	progress func(done, total, turn int)
	// watch is told of the analysis as it goes (SetWatch).
	watch Watch
}

// Watch is told of a game's analysis as it goes, for a front end to show
// it: each turn as its analysis starts (the turns done before it, the
// turns to analyze in all, and its event index), each of its searches as
// it starts (the engine's go line, the position's CGP) and each line the
// engine answers it with, and each turn analyzed. Any of them may be nil;
// they are called on the analysis's goroutine.
type Watch struct {
	Turn     func(done, total, turn int)
	Search   func(cgp, goLine string)
	Line     func(line string)
	Analyzed func(t *TurnAnalysis)
}

// SetWatch has AnalyzeGame tell w of the analysis as it goes.
func (a *Analyzer) SetWatch(w Watch) {
	a.watch = w
}

// SetRestart has a turn whose analysis fails tried once more on the engine
// restart gives (the caller closes the old one); a second failure is
// recorded in the result's Failed. Without it a failed turn is recorded at
// once.
func (a *Analyzer) SetRestart(restart func() (*siuengine.Engine, error)) {
	a.restart = restart
}

// SetProgress has AnalyzeGame call progress after each turn it analyzes
// or fails on: the turns done, the turns to analyze in all, and that
// turn's event index.
func (a *Analyzer) SetProgress(progress func(done, total, turn int)) {
	a.progress = progress
}

// errNoEngine is an analysis's error when it has no engine to search with.
var errNoEngine = errors.New("game analysis needs the engine (macondo-zig)")

// SetEngine gives the analyzer the engine session its searches run in. The
// caller owns the session, and runs nothing else on it while analyzing.
func (a *Analyzer) SetEngine(e *siuengine.Engine) {
	a.engine = e
}

// New creates a new Analyzer
func New(cfg *config.Config, analysisCfg *AnalysisConfig, version string) *Analyzer {
	if analysisCfg == nil {
		analysisCfg = DefaultAnalysisConfig()
	}
	return &Analyzer{
		cfg:         cfg,
		analysisCfg: analysisCfg,
		version:     version,
	}
}

// AnalyzeSingleTurnFromHistory analyzes a single turn, building the game rules from history
// This is a convenience wrapper around AnalyzeSingleTurn for shell commands
func (a *Analyzer) AnalyzeSingleTurnFromHistory(ctx context.Context, history *pb.GameHistory, turnNum int) (*TurnAnalysis, error) {
	// Build the game rules from the history
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(
		a.cfg,
		history.Lexicon,
		boardLayout,
		ldName,
		variant,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create game rules: %w", err)
	}

	// Set challenge rule to DOUBLE
	if history.ChallengeRule == pb.ChallengeRule_VOID {
		history.ChallengeRule = pb.ChallengeRule_DOUBLE
	}

	return a.AnalyzeSingleTurn(ctx, history, rules, turnNum)
}

// AnalyzeSingleTurn analyzes a single turn in the game
// This can be used standalone or called in a loop by AnalyzeGame
func (a *Analyzer) AnalyzeSingleTurn(ctx context.Context, history *pb.GameHistory, rules *game.GameRules, turnNum int) (*TurnAnalysis, error) {
	if turnNum < 0 || turnNum >= len(history.Events) {
		return nil, fmt.Errorf("turn %d out of range", turnNum)
	}

	evt := history.Events[turnNum]
	if !a.isAnalyzableEvent(evt) {
		return nil, fmt.Errorf("turn %d is not analyzable (type: %s)", turnNum, evt.Type)
	}
	if err := a.analysisCfg.check(); err != nil {
		return nil, err
	}

	playerIndex := int(evt.PlayerIndex)

	// Create a game at this turn
	g, err := game.NewFromHistory(history, rules, turnNum)
	if err != nil {
		return nil, fmt.Errorf("failed to create game at turn %d: %w", turnNum, err)
	}

	// Skip if game not in playing state
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, fmt.Errorf("game not in playing state at turn %d", turnNum)
	}

	// Get the move that was played
	playedMove, err := game.MoveFromEvent(evt, g.Alphabet(), g.Board())
	if err != nil {
		return nil, fmt.Errorf("failed to create move from event at turn %d: %w", turnNum, err)
	}
	if evt.Type == pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS {
		// A challenge that cost the turn: graded as a pass, the move the
		// engine knows it as.
		playedMove = move.NewPassMove(g.RackFor(playerIndex).TilesOn(), g.Alphabet())
	}

	// Check if previous opponent move was a phony that wasn't challenged
	missedChallenge := false
	if turnNum > 0 {
		prevEvent := history.Events[turnNum-1]
		if int(prevEvent.PlayerIndex) != playerIndex {
			if a.isPhony(prevEvent, g) {
				missedChallenge = true
			}
		}
	}

	// Check if this move is a phony
	isPhony := a.isPhony(evt, g)
	phonyChallenged := false

	// Check if the next event is a PHONY_TILES_RETURNED for this move
	if turnNum+1 < len(history.Events) {
		nextEvt := history.Events[turnNum+1]
		if nextEvt.Type == pb.GameEvent_PHONY_TILES_RETURNED {
			phonyChallenged = true
			// Substitute with a pass move for analysis since the phony was challenged off
			playedMove = move.NewPassMove(g.RackFor(playerIndex).TilesOn(), g.Alphabet())
		}
	}

	// The tiles known on the opponent's rack: those of a phony of theirs
	// challenged off, less what they've played since (not only on the turn
	// right after it), as the app's sims and the bot deal them.
	var knownOppRack []tilemapping.MachineLetter
	if a.analysisCfg.UseExposedOppRacks {
		knownOppRack = g.KnownOppTiles()
	}

	// Analyze the position (phony flags set before so analyzeWithEndgame can use them)
	// They will be populated on the analysis struct inside analyzeTurn before dispatching.
	analysis, err := a.analyzeTurn(ctx, g, playedMove, isPhony, phonyChallenged, missedChallenge, turnNum, playerIndex, history.Players, knownOppRack)
	if err != nil {
		return nil, err
	}

	// Grade the turn (authoritative call — runs after all flags are set)
	finalizeGrade(analysis)

	return analysis, nil
}

// finalizeGrade records the mistake category and, from it, whether the play was
// optimal. Up to this point WasOptimal means "is the move the engine picked",
// which each phase analyzer needs while it works out what the play cost. That
// is too strict as a verdict: an endgame can have several moves sharing the
// best final spread, and a sim cannot separate plays whose win probabilities
// sit inside its own noise. Both cases come out of categorizeMistake as "cost
// nothing", so a turn is optimal exactly when it has no mistake to report --
// which also means every turn in a game is either optimal or categorized.
func finalizeGrade(analysis *TurnAnalysis) {
	analysis.MistakeCategory = categorizeMistake(analysis)
	analysis.WasOptimal = analysis.MistakeCategory == ""
	analysis.MissedBingo = missedBingo(analysis.OptimalIsBingo, analysis.PlayedIsBingo, analysis.MistakeCategory)
}

// missedBingo is whether a turn missed a bingo: the best play was one, the
// move made wasn't, and that was a mistake, on win% or on points. A move
// that cost nothing (one a sim can't tell from the bingo) missed none.
func missedBingo(optimalIsBingo, playedIsBingo bool, mistake string) bool {
	return optimalIsBingo && !playedIsBingo && mistake != ""
}

// bingoWasBest is whether a turn counts among those a bingo was best: the
// best play was one, and the player played one (that or another) or missed
// it. Where another move was as good, none was best; a bingo played when
// something else was best doesn't count.
func bingoWasBest(optimalIsBingo, playedIsBingo, missed bool) bool {
	return optimalIsBingo && (playedIsBingo || missed)
}

// AnalyzeGame analyzes every move in a game and returns the results
func (a *Analyzer) AnalyzeGame(ctx context.Context, history *pb.GameHistory) (*GameAnalysisResult, error) {
	if history == nil {
		return nil, errors.New("game history is nil")
	}
	if len(history.Players) < 2 {
		return nil, fmt.Errorf("game has %d players, expected 2", len(history.Players))
	}
	if err := a.analysisCfg.check(); err != nil {
		return nil, err
	}

	// Resolve the -player name filter before doing any work. A filter that
	// matches neither player is an error, not an empty analysis: silently
	// reporting zero turns for every game looks exactly like a working run
	// that found nothing.
	nameFilterIdx := -1
	if a.analysisCfg.OnlyPlayerByName != "" {
		nameFilterIdx = playerIndexByName(history.Players, a.analysisCfg.OnlyPlayerByName)
		if nameFilterIdx == -1 {
			return nil, fmt.Errorf("no player named %q in this game (players: %s)",
				a.analysisCfg.OnlyPlayerByName, describePlayers(history.Players))
		}
	}

	result := &GameAnalysisResult{
		Turns:           make([]*TurnAnalysis, 0),
		AnalysisVersion: CurrentAnalysisVersion,
		AnalyzerVersion: a.version,
		ReadBudget:      max(a.analysisCfg.ReadBudget, 0),
		PlayerSummaries: [2]*PlayerSummary{
			{
				PlayerName:   history.Players[0].Nickname,
				TurnsPlayed:  0,
				OptimalMoves: 0,
			},
			{
				PlayerName:   history.Players[1].Nickname,
				TurnsPlayed:  0,
				OptimalMoves: 0,
			},
		},
	}

	// Build the game rules from the history
	// Use HistoryToVariant to properly extract board layout, letter distribution, and variant
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(
		a.cfg,
		history.Lexicon,
		boardLayout,
		ldName,
		variant,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create game rules: %w", err)
	}

	// Set challenge rule to DOUBLE (not VOID) to allow phonies to be played during replay
	// Phonies will be handled by PHONY_TILES_RETURNED events in the history
	// This matches the behavior of the loadGCG function
	if history.ChallengeRule == pb.ChallengeRule_VOID {
		history.ChallengeRule = pb.ChallengeRule_DOUBLE
	}

	// Determine which player to analyze
	shouldAnalyzePlayer := func(playerIndex int) bool {
		// Check name filter first
		if nameFilterIdx != -1 {
			return playerIndex == nameFilterIdx
		}
		// Then check player index filter
		if a.analysisCfg.OnlyPlayer == -1 {
			return true // Analyze both players
		}
		return playerIndex == a.analysisCfg.OnlyPlayer
	}

	// A move recorded from part of its rack is skipped too, if asked.
	whole := make([]bool, len(history.Events))
	if a.analysisCfg.SkipPartialRacks {
		whole = WholeRacks(history, rules)
	} else {
		for i := range whole {
			whole[i] = true
		}
	}

	// Count total analyzable turns for progress reporting
	totalTurns := 0
	for turnNum, evt := range history.Events {
		if a.isAnalyzableEvent(evt) && whole[turnNum] && shouldAnalyzePlayer(int(evt.PlayerIndex)) {
			totalTurns++
		}
	}
	analyzedCount := 0

	// Analyze each turn
	for turnNum, evt := range history.Events {
		// Skip non-analyzable events
		if !a.isAnalyzableEvent(evt) || !whole[turnNum] {
			continue
		}

		playerIndex := int(evt.PlayerIndex)

		// Check if we should analyze this player
		if !shouldAnalyzePlayer(playerIndex) {
			continue
		}

		if a.watch.Turn != nil {
			a.watch.Turn(analyzedCount, totalTurns, turnNum)
		}
		// Analyze this turn using the shared helper function
		analysis, err := a.AnalyzeSingleTurn(ctx, history, rules, turnNum)
		if err != nil && ctx.Err() == nil && a.restart != nil {
			// Once more, on a fresh engine.
			log.Warn().Err(err).Int("turn", turnNum).Msg("turn failed; restarting the engine to try it again")
			var eng *siuengine.Engine
			if eng, err = a.restart(); err == nil {
				a.engine = eng
				analysis, err = a.AnalyzeSingleTurn(ctx, history, rules, turnNum)
			}
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if err != nil {
			log.Warn().Err(err).Int("turn", turnNum).Msg("failed to analyze turn")
			f := &TurnFailure{Turn: turnNum, Player: history.Players[playerIndex].Nickname, Err: err}
			if g, gerr := game.NewFromHistory(history, rules, turnNum); gerr == nil {
				f.CGP = g.ToCGP(true)
				f.Rack = g.RackLettersFor(g.PlayerOnTurn())
			}
			result.Failed = append(result.Failed, f)
			analyzedCount++
			if a.progress != nil {
				a.progress(analyzedCount, totalTurns, turnNum)
			}
			continue
		}

		result.Turns = append(result.Turns, analysis)
		if a.watch.Analyzed != nil {
			a.watch.Analyzed(analysis)
		}
		if a.progress != nil {
			a.progress(analyzedCount+1, totalTurns, turnNum)
		}

		// Log progress
		analyzedCount++
		log.Info().
			Int("player-turn", analyzedCount).
			Int("total", totalTurns).
			Str("player", analysis.PlayerName).
			Str("move", analysis.PlayedMove.ShortDescription()).
			Msg("analyzed turn")

		// Update player summary
		summary := result.PlayerSummaries[playerIndex]
		summary.TurnsPlayed++
		if analysis.WasOptimal {
			summary.OptimalMoves++
		}
	}

	// Calculate aggregate statistics
	a.calculatePlayerSummaries(result)

	return result, nil
}

// playerIndexByName finds the player a -player name filter refers to, or -1.
// A GCG nickname is a single whitespace-free token (`#player1 nick Real Name`),
// so a filter like "Eric Smith" can only ever be a real name; both fields are
// matched, case-insensitively, so the user does not have to know which form
// the file used.
func playerIndexByName(players []*pb.PlayerInfo, name string) int {
	name = strings.TrimSpace(name)
	for i, p := range players {
		if p == nil {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(p.Nickname), name) ||
			strings.EqualFold(strings.TrimSpace(p.RealName), name) {
			return i
		}
	}
	return -1
}

// Coverage says whether an already-computed analysis answers what an
// AnalysisConfig asks for. An analysis restricted to one player does not
// answer a question about both, and reusing it would quietly report half a
// game as the whole of it.
type Coverage int

const (
	// CoverageComplete: the analysis covers every player the config asks for.
	CoverageComplete Coverage = iota
	// CoveragePartial: some requested player has no analyzed turns.
	CoveragePartial
	// CoverageUnknown: the answer depends on the game's player list, which
	// the caller did not supply. Ask again with it.
	CoverageUnknown
)

// Covers reports whether r already answers what cfg asks for. players is the
// game's player list; pass nil if it is not loaded yet, and handle
// CoverageUnknown by loading it and asking again.
//
// A player with no analyzed turns is how a stored result records "this player
// was filtered out", since every player in a real game takes at least one turn.
func (r *GameAnalysisResult) Covers(cfg *AnalysisConfig, players []*pb.PlayerInfo) Coverage {
	analyzed := func(i int) bool {
		return i >= 0 && i < len(r.PlayerSummaries) &&
			r.PlayerSummaries[i] != nil && r.PlayerSummaries[i].TurnsPlayed > 0
	}
	bothAnalyzed := func() Coverage {
		if analyzed(0) && analyzed(1) {
			return CoverageComplete
		}
		return CoveragePartial
	}

	if cfg.OnlyPlayerByName == "" {
		if cfg.OnlyPlayer == 0 || cfg.OnlyPlayer == 1 {
			if analyzed(cfg.OnlyPlayer) {
				return CoverageComplete
			}
			return CoveragePartial
		}
		return bothAnalyzed()
	}

	if len(players) > 0 {
		// The player list is authoritative, including about a name that
		// belongs to neither player: re-analyzing is what surfaces that.
		idx := playerIndexByName(players, cfg.OnlyPlayerByName)
		if idx != -1 && analyzed(idx) {
			return CoverageComplete
		}
		return CoveragePartial
	}

	// Summaries carry nicknames only, so a filter naming a player in full
	// cannot be resolved from a stored analysis alone.
	for i, s := range r.PlayerSummaries {
		if s != nil && strings.EqualFold(strings.TrimSpace(s.PlayerName),
			strings.TrimSpace(cfg.OnlyPlayerByName)) {
			if analyzed(i) {
				return CoverageComplete
			}
			return CoveragePartial
		}
	}
	return CoverageUnknown
}

// describePlayers renders the players of a game for error messages, showing
// both names when they differ so the reader can see what -player would accept.
func describePlayers(players []*pb.PlayerInfo) string {
	names := make([]string, 0, len(players))
	for _, p := range players {
		if p == nil {
			continue
		}
		name := p.Nickname
		if p.RealName != "" && !strings.EqualFold(p.RealName, p.Nickname) {
			name = fmt.Sprintf("%s (%s)", p.Nickname, p.RealName)
		}
		names = append(names, name)
	}
	if len(names) == 0 {
		return "none"
	}
	return strings.Join(names, ", ")
}

// WholeRacks are, for each of a record's turns, whether the rack it
// records there is whole: as many tiles as a rack holds, or fewer with
// none left in the bag for the player to have drawn. A record written
// from a scoresheet often has only the tiles a player played, the rest of
// their rack unknown: a move made from part of a rack can't be judged.
// A turn whose game can't be made is taken as whole (its analysis fails
// as it would have). A rack not recorded counts as whole: the move isn't
// analyzable for want of one (isAnalyzableEvent).
func WholeRacks(history *pb.GameHistory, rules *game.GameRules) []bool {
	whole := make([]bool, len(history.Events))
	for i, evt := range history.Events {
		whole[i] = true
		if evt.Rack == "" {
			continue
		}
		g, err := game.NewFromHistory(history, rules, i)
		if err != nil {
			continue
		}
		if r := g.RackFor(int(evt.PlayerIndex)); int(r.NumTiles()) < g.RackSize() && g.Bag().TilesRemaining() > 0 {
			whole[i] = false
		}
	}
	return whole
}

// RackCounts are, for each player, how many moves a record has them make
// (plays, exchanges, passes, challenges that cost the turn), and of
// those how many it gives the whole rack of (WholeRacks), to be judged
// from.
func RackCounts(history *pb.GameHistory, rules *game.GameRules) (whole, moves [2]int) {
	w := WholeRacks(history, rules)
	for i, evt := range history.Events {
		p := int(evt.PlayerIndex)
		if p < 0 || p > 1 || !isMove(evt) {
			continue
		}
		moves[p]++
		if evt.Rack != "" && w[i] {
			whole[p]++
		}
	}
	return whole, moves
}

func isMove(evt *pb.GameEvent) bool {
	return evt.Type == pb.GameEvent_TILE_PLACEMENT_MOVE ||
		evt.Type == pb.GameEvent_EXCHANGE ||
		evt.Type == pb.GameEvent_PASS ||
		evt.Type == pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS
}

// isAnalyzableEvent returns true if the event represents a move that can be analyzed
//
// A move recorded without its rack (an annotator may not know it) cannot be:
// there is nothing to judge it against.
func (a *Analyzer) isAnalyzableEvent(evt *pb.GameEvent) bool {
	if evt.Rack == "" {
		return false
	}
	// A challenge that cost the turn is the player's choice too: it is
	// graded as the pass it amounts to (as it was when a GCG read it back
	// as a pass).
	return isMove(evt)
}

// isPhony checks if a move is a phony by validating the words formed
func (a *Analyzer) isPhony(evt *pb.GameEvent, g *game.Game) bool {
	// Only tile placements can be phonies
	if evt.Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
		return false
	}

	// If words_formed is populated, check each word
	if len(evt.WordsFormed) > 0 {
		lex := g.Lexicon()
		alph := g.Alphabet()
		for _, word := range evt.WordsFormed {
			mw, err := tilemapping.ToMachineWord(word, alph)
			if err != nil {
				continue
			}
			if !lex.HasWord(mw) {
				return true
			}
		}
		return false
	}

	// If words_formed is not populated, we can't determine phony status
	// This shouldn't happen in properly formatted GCG files
	return false
}

// analyzeTurn analyzes a single turn and returns the analysis
func (a *Analyzer) analyzeTurn(ctx context.Context, g *game.Game, playedMove *move.Move,
	isPhony, phonyChallenged, missedChallenge bool,
	turnNum, playerIndex int, players []*pb.PlayerInfo,
	knownOppRack []tilemapping.MachineLetter) (*TurnAnalysis, error) {

	tilesInBag := g.Bag().TilesRemaining()
	phase := a.determinePhase(tilesInBag)
	if g.Rules().Variant() == game.VarOMGNums && (phase == PhasePreEndgame || phase == PhaseEndgame) {
		// OMGNums has no endgame or pre-endgame search yet: it sims to
		// the end.
		phase = PhaseEarlyPreEndgame
	}

	analysis := &TurnAnalysis{
		TurnNumber:      turnNum + 1, // 1-indexed for display
		PlayerIndex:     playerIndex,
		PlayerName:      players[playerIndex].Nickname,
		Rack:            g.RackFor(playerIndex).String(),
		Phase:           phase,
		TilesInBag:      tilesInBag,
		PlayedMove:      playedMove,
		IsPhony:         isPhony,
		PhonyChallenged: phonyChallenged,
		MissedChallenge: missedChallenge,
	}

	var err error
	switch phase {
	case PhaseEarlyMid:
		err = a.analyzeWithSim(ctx, g, analysis, a.analysisCfg.SimPlaysEarlyMid,
			a.analysisCfg.SimPliesEarlyMid, a.analysisCfg.SimStopEarlyMid, knownOppRack)
	case PhaseEarlyPreEndgame:
		err = a.analyzeWithSim(ctx, g, analysis, a.analysisCfg.SimPlaysEarlyPreEndgame,
			a.analysisCfg.SimPliesEarlyPreEndgame, a.analysisCfg.SimStopEarlyPreEndgame, knownOppRack)
	case PhasePreEndgame:
		err = a.analyzeWithPEG(ctx, g, analysis, knownOppRack)
	case PhaseEndgame:
		err = a.analyzeWithEndgame(ctx, g, analysis)
	}

	if err != nil {
		return nil, err
	}

	// Written on the board they were found on, so a play through letters
	// names them: 10A (CAR)AT, not 10A ...AT.
	bd := g.Board()
	analysis.PlayedMoveStr = describeMove(analysis.PlayedMove, bd)
	analysis.OptimalMoveStr = describeMove(analysis.OptimalMove, bd)
	return analysis, nil
}

// describeMove is how analysis writes a move: the letters it plays through
// in parentheses, read off bd, the board it is played on.
func describeMove(m *move.Move, bd *board.GameBoard) string {
	if m == nil {
		return ""
	}
	if bd == nil {
		return strings.TrimSpace(m.ShortDescription())
	}
	return strings.TrimSpace(bd.MoveDescriptionWithPlaythrough(m))
}

// categorizeMistake categorizes a mistake as Small, Medium, or Large
func categorizeMistake(analysis *TurnAnalysis) string {
	if analysis.WasOptimal {
		return ""
	}

	// Handle endgame spread mistakes
	if analysis.Phase == PhaseEndgame {
		loss := float64(analysis.SpreadLoss)

		// If loss is essentially zero, don't categorize as a mistake
		const epsilon = 0.001
		if loss < epsilon {
			return ""
		}

		// Check for blown endgame: win→loss/tie or tie→loss
		// Calculate absolute final spreads by adding current spread
		optimalAbsoluteFinalSpread := int(analysis.OptimalFinalSpread) + analysis.CurrentSpread
		playedRelativeFinalSpread := analysis.OptimalFinalSpread - analysis.SpreadLoss
		playedAbsoluteFinalSpread := int(playedRelativeFinalSpread) + analysis.CurrentSpread

		if (optimalAbsoluteFinalSpread > 0 && playedAbsoluteFinalSpread <= 0) || // win → loss/tie
			(optimalAbsoluteFinalSpread == 0 && playedAbsoluteFinalSpread < 0) { // tie → loss
			analysis.BlownEndgame = true
			return "Large"
		}

		// Use standard thresholds for endgame spread.
		if loss <= spreadSmall {
			return "Small"
		} else if loss <= spreadMedium {
			return "Medium"
		} else {
			return "Large"
		}
	}

	// Handle spread/equity tiebreak mistakes for PEG and sim phases.
	// SpreadLoss is set when win probabilities are effectively tied — use
	// spread-based thresholds rather than win% thresholds.
	if analysis.SpreadLoss > 0 {
		loss := float64(analysis.SpreadLoss)

		// In early/mid blowout positions (win% near 0 or 100), the game result
		// is already decided so spread mistakes matter less — use doubled thresholds.
		if analysis.Phase == PhaseEarlyMid &&
			(analysis.OptimalWinProb < blowoutWinProbThreshold ||
				analysis.OptimalWinProb > 1-blowoutWinProbThreshold) {
			if loss <= spreadSmallBlowout {
				return "Small"
			} else if loss <= spreadMediumBlowout {
				return "Medium"
			} else {
				return "Large"
			}
		}

		if loss <= spreadSmall {
			return "Small"
		} else if loss <= spreadMedium {
			return "Medium"
		} else {
			return "Large"
		}
	}

	// For sim/PEG win probability, use win probability loss as percentage
	loss := analysis.WinProbLoss * 100

	// Losses <= 0.25% are noise-dominated and don't count as a mistake.
	const epsilon = 0.25
	if loss < epsilon {
		return ""
	}

	// Standard thresholds for win% loss: ≤3 small, 4-7 medium, >7 large
	if loss <= 3 {
		return "Small"
	} else if loss <= 7 {
		return "Medium"
	} else {
		return "Large"
	}
}

// mistakePoints returns the point value for a mistake category
func mistakePoints(category string) float64 {
	switch category {
	case "Small":
		return 0.2
	case "Medium":
		return 0.5
	case "Large":
		return 1.0
	default:
		return 0.0
	}
}

// estimateELO returns an estimated ELO rating based on the mistake index
// estimateELO estimates a player's ELO rating based on their mistake index
func estimateELO(mistakeIndex float64) float64 {
	// Data points: (mistakeIndex, elo)
	dataPoints := []struct {
		mi  float64
		elo int
	}{
		{0.0, 2300}, {0.2, 2250}, {0.5, 2200}, {0.8, 2150},
		{1.2, 2100}, {1.5, 2050}, {1.7, 2000}, {1.9, 1950},
		{2.3, 1900}, {2.6, 1850}, {2.9, 1800}, {3.3, 1750},
		{3.8, 1700}, {4.2, 1650},
	}

	// Handle edge cases
	if mistakeIndex <= 0 {
		return 2300.0
	}
	if mistakeIndex > 4.2 {
		// Use formula: 1650 - 125(x - 4.2)
		elo := 1650.0 - 125.0*(mistakeIndex-4.2)
		return elo
	}

	// Find bracketing points and interpolate
	for i := 1; i < len(dataPoints); i++ {
		if mistakeIndex <= dataPoints[i].mi {
			lower := dataPoints[i-1]
			upper := dataPoints[i]
			// Linear interpolation
			t := (mistakeIndex - lower.mi) / (upper.mi - lower.mi)
			elo := float64(lower.elo) + t*(float64(upper.elo)-float64(lower.elo))
			return elo
		}
	}
	return 1650.0
}

// isBingo returns true if the move is a bingo (plays 7 tiles)
func isBingo(m *move.Move) bool {
	if m == nil {
		return false
	}
	return m.BingoPlayed()
}

// determinePhase determines the game phase based on tiles in bag
func (a *Analyzer) determinePhase(tilesInBag int) GamePhase {
	if tilesInBag >= 1 && tilesInBag <= min(a.analysisCfg.PEGMaxBag, AnalyzerPEGMaxBag) {
		return PhasePreEndgame
	}
	if tilesInBag > 7 {
		return PhaseEarlyMid
	} else if tilesInBag >= 2 {
		return PhaseEarlyPreEndgame
	} else if tilesInBag == 1 {
		return PhasePreEndgame
	}
	return PhaseEndgame
}

// A read's mini-sims: their iterations, and the cap on the temperature
// fitted to the bag, the app's (and the engine's) defaults.
const (
	analyzerReadIterations = 200
	analyzerReadTauCap     = 0.1
)

// analyzeWithSim analyzes a turn using Monte Carlo simulation
func (a *Analyzer) analyzeWithSim(ctx context.Context, g *game.Game, analysis *TurnAnalysis,
	numPlays, plies, stopCondition int, knownOppRack []tilemapping.MachineLetter) error {
	if a.engine == nil {
		return errNoEngine
	}
	// The sim draws its racks and tiles from a seed made of the position, so
	// that analyzing a game again gives the same report. The seed does not
	// depend on anything the sim finds, so it is as good a sample as a
	// random one.
	// Only what is known goes into it: the opponent's rack in g may be a
	// random deal.
	onTurn := g.PlayerOnTurn()
	sum := sha256.Sum256([]byte(fmt.Sprintf("macondo-analysis %s %s %s %d %d %d %d",
		g.LexiconName(), g.Board().ToFEN(g.Alphabet()), g.RackFor(onTurn).String(),
		g.PointsFor(onTurn), g.PointsFor(1-onTurn), g.Turn(), plies)))
	seed := binary.BigEndian.Uint64(sum[:8]) >> 2

	cgp, err := a.positionCGP(g, analysis, knownOppRack)
	if err != nil {
		return err
	}
	stop := strconv.Itoa(stopCondition)
	switch stopCondition {
	case 90, 95, 98, 99:
	case 999:
		stop = "99.9"
	default:
		stop = "99"
	}
	// Best-arm identification: the sim spends its rollouts on the plays in
	// contention, and when it stops rolls the played move out as often as
	// the most rolled out play (`also` keeps it), so that the two numbers
	// the analysis compares are equally good.
	args := fmt.Sprintf("sim seed %d depth %d candidates %d stopcondition %s cap 1500 bestcap %d cycle 1 top 100000 also %s",
		seed, plies, numPlays, stop, a.analysisCfg.SimBestPlayCap, siuengine.MoveToSIU(analysis.PlayedMove, g.Board(), g.Alphabet()))
	// With SimLeafBag or fewer in the bag (7 by default), the rollouts
	// search the endgames they reach (analyzerLeafPlies deep, then greedy
	// playouts) instead of playing them out statically: right about 99 times
	// in 100 against exact solves, at about 17 times the sim's time.
	// Below 0, none: played out statically.
	if a.analysisCfg.SimLeafBag > 0 {
		args += fmt.Sprintf(" leafbag %d leafplies %d leafenum %d", a.analysisCfg.SimLeafBag, analyzerLeafPlies, analyzerLeafEnum)
	} else if a.analysisCfg.SimLeafBag < 0 {
		args += " leaves 0"
	}
	if a.analysisCfg.Threads > 0 {
		args += fmt.Sprintf(" threads %d", a.analysisCfg.Threads)
	}
	// A read of the opponent's last play first, the sim dealing their racks
	// from it (the tiles they're known to hold, of a phony taken back, are
	// on their rack either way). The read draws from the sim's seed.
	if a.analysisCfg.ReadBudget > 0 {
		args += fmt.Sprintf(" useinference inferbudget %d infertaucap %g inferiterations %d", a.analysisCfg.ReadBudget, analyzerReadTauCap, analyzerReadIterations)
	}
	lines, err := a.search(ctx, cgp, args)
	if err != nil {
		return fmt.Errorf("simulation failed: %w", err)
	}
	if a.analysisCfg.ReadBudget > 0 {
		r := siuengine.ReadInfer(lines, g.Alphabet(), nil)
		analysis.ReadSkipped = r.Skipped
		if len(r.Summary) > 0 {
			analysis.SimRead = true
			analysis.ReadLeaves, _ = strconv.Atoi(r.Summary["leaves"])
			analysis.ReadBits, _ = strconv.ParseFloat(r.Summary["bits"], 64)
		}
	}
	plays := siuengine.FinalSimPlays(lines)
	if len(plays) == 0 {
		return errors.New("simulation produced no results")
	}
	moves := make([]*move.Move, len(plays))
	for i, p := range plays {
		if moves[i], err = siuengine.MoveFromSIU(g, p.Move); err != nil {
			return err
		}
	}

	// On an empty board, the move generator only produces horizontal plays;
	// vertical first plays are transpositions. We must check transpositions
	// when comparing moves so a vertical opener is matched to its horizontal
	// equivalent in the sim results.
	checkTrans := g.Board().IsEmpty()

	analysis.OptimalMove = moves[0]
	analysis.OptimalWinProb = plays[0].WinPct / 100

	playedFound := false
	var playedEquity float64
	for i, m := range moves {
		if m.Equals(analysis.PlayedMove, checkTrans, true) {
			analysis.PlayedWinProb = plays[i].WinPct / 100
			playedEquity = plays[i].Equity
			playedFound = true
			break
		}
	}
	// The played move is simmed (`also`) whatever it ranks: missing, it
	// would be graded as a 0% play.
	if !playedFound {
		return errors.New("played move not found in sim results")
	}

	analysis.WinProbLoss = analysis.OptimalWinProb - analysis.PlayedWinProb
	analysis.WasOptimal = analysis.OptimalMove.Equals(analysis.PlayedMove, checkTrans, true)

	// When both plays being compared are near 0% or 100% win probability, win
	// prob loss is meaningless. Use equity difference as a spread-based
	// tiebreaker instead, mirroring how PEG handles tied win probabilities.
	if !analysis.WasOptimal && playedFound &&
		tiebreakByEquity(analysis.OptimalWinProb, analysis.PlayedWinProb) {
		equityDiff := plays[0].Equity - playedEquity
		if equityDiff > 0.5 {
			analysis.SpreadLoss = int16(equityDiff + 0.5)
		}
	}

	analysis.OptimalIsBingo = isBingo(analysis.OptimalMove)
	analysis.PlayedIsBingo = isBingo(analysis.PlayedMove)

	// Enriched data: top 5 plays + played move (pruned plays included with a
	// flag).
	analysis.TopSimPlays = extractTopSimPlays(plays, moves, analysis.PlayedMove, g.Board(), checkTrans, 5)

	// The sim as a whole: what the report's header shows.
	if st, ok := siuengine.FinalSimStatus(lines); ok {
		analysis.SimRollouts = st.Rollouts
		analysis.SimMs = st.TimeMs
		analysis.SimThreads = st.Threads
	}
	for _, p := range plays {
		if p.EndgameRollouts > 0 {
			analysis.SimEndgamePlies = analyzerLeafPlies
			break
		}
	}
	return nil
}

// positionCGP is the turn's position as the engine is given it: what the
// player on turn knows, the opponent's rack known only as far as
// knownOppRack says (recorded in the analysis).
func (a *Analyzer) positionCGP(g *game.Game, analysis *TurnAnalysis, knownOppRack []tilemapping.MachineLetter) (string, error) {
	opp := ""
	if len(knownOppRack) > 0 {
		opp = tilemapping.MachineWord(knownOppRack).UserVisible(g.Alphabet())
		analysis.KnownOppRack = opp
		log.Info().Str("knownOppRack", opp).Msg("analyzing with known opponent rack from challenged phony")
	}
	// A read needs the opponent's last play (the CGP's lm), which the bot's
	// form has; an analysis without reads gives the position as it always
	// has.
	return siuengine.SetRackField(g.ToCGP(a.analysisCfg.ReadBudget > 0), opp)
}

// search runs `go <args>` on the position in the engine, until it answers
// or ctx is done (when it is stopped), and returns its lines.
func (a *Analyzer) search(ctx context.Context, cgp, args string) ([]string, error) {
	if _, err := a.engine.SetPosition(cgp); err != nil {
		return nil, err
	}
	if a.watch.Search != nil {
		a.watch.Search(cgp, "go "+args)
	}
	var lines []string
	err := a.engine.Stream(ctx, "go "+args, "bestmove", func(l string) {
		lines = append(lines, l)
		if a.watch.Line != nil {
			a.watch.Line(l)
		}
	})
	if err == nil && ctx.Err() != nil {
		err = ctx.Err()
	}
	return lines, err
}

// tiebreakByEquity reports whether the win probabilities of the optimal and
// played moves are too saturated to tell them apart, so that the comparison
// should fall back to equity.
//
// The optimal play is the maximum of the field, so a near-zero optimal win prob
// means every play is hopeless and win% genuinely carries no signal. A
// near-one optimal win prob says nothing about the rest of the field, though:
// the played move can still have a real losing chance, and that difference is
// exactly what the analysis is trying to measure. So the near-one case has to
// check the played move too — the same conjunction the sim's autostopper uses
// over the top and bottom unignored plays.
func tiebreakByEquity(optimalWinProb, playedWinProb float64) bool {
	if optimalWinProb < blowoutWinProbThreshold {
		return true
	}
	return optimalWinProb > 1-blowoutWinProbThreshold &&
		playedWinProb > 1-blowoutWinProbThreshold
}

// extractTopSimPlays returns at most maxTop plays plus ensuring the played move is included.
// Pruned plays are included with IsIgnored=true so the frontend can mark them.
func extractTopSimPlays(plays []siuengine.SimPlay, moves []*move.Move, playedMove *move.Move, bd *board.GameBoard, checkTrans bool, maxTop int) []*SimPlayResult {
	results := make([]*SimPlayResult, 0, maxTop+1)
	playedIncluded := false
	for i := range plays {
		isPlayed := moves[i].Equals(playedMove, checkTrans, true)
		if len(results) < maxTop || (isPlayed && !playedIncluded) {
			results = append(results, simPlayToResult(&plays[i], moves[i], bd, isPlayed))
		}
		if isPlayed {
			playedIncluded = true
		}
		if len(results) >= maxTop && playedIncluded {
			break
		}
	}
	return results
}

func simPlayToResult(p *siuengine.SimPlay, m *move.Move, bd *board.GameBoard, isPlayed bool) *SimPlayResult {
	plyResults := make([]*PlyStatResult, len(p.Plies))
	for i, pl := range p.Plies {
		plyResults[i] = &PlyStatResult{
			Ply:        i + 1,
			ScoreMean:  pl.Score,
			ScoreStdev: pl.Stdev,
			BingoPct:   pl.BingoPct / 100,
			Rollouts:   pl.Iters,
		}
	}
	return &SimPlayResult{
		MoveDescription: describeMove(m, bd),
		Score:           m.Score(),
		Leave:           m.LeaveString(),
		IsBingo:         m.BingoPlayed(),
		WinProb:         p.WinPct / 100,
		WinProbStdErr:   p.WinPctSE / 100,
		Equity:          p.Equity,
		EquityStdErr:    p.EquitySE,
		Iterations:      p.Iters,
		EndgameRollouts: p.EndgameRollouts,
		EndgameWinProb:  p.EndgameWinPct / 100,
		RolloutMs:       p.RolloutMs,
		Exact:           p.Exact,
		ExactEndgames:   p.ExactEndgames,
		ExactLost:       p.ExactLost,
		ExactTied:       p.ExactTied,
		ExactLossProb:   p.ExactLostPct / 100,
		ExactTieProb:    p.ExactTiedPct / 100,
		PlyStats:        plyResults,
		IsPlayedMove:    isPlayed,
		IsIgnored:       p.Pruned,
	}
}

// analyzeWithPEG analyzes a turn using the pre-endgame search (1 tile in bag)
func (a *Analyzer) analyzeWithPEG(ctx context.Context, g *game.Game, analysis *TurnAnalysis,
	knownOppRack []tilemapping.MachineLetter) error {
	if a.engine == nil {
		return errNoEngine
	}
	cgp, err := a.positionCGP(g, analysis, knownOppRack)
	if err != nil {
		return err
	}
	played := siuengine.MoveToSIU(analysis.PlayedMove, g.Board(), g.Alphabet())
	// The played move is solved and never cut off (`also`), a phony that
	// stood included, and the search ends after PEGTime with what it has.
	plies := a.analysisCfg.PEGPlies
	// Deepened (the engine's `id`: it doesn't unless asked), so a solve
	// cut short by the time answers with the last depth it finished; the
	// endgames inside at their depth alone.
	args := fmt.Sprintf("peg depth %d movetime %d id also %s", plies, a.analysisCfg.PEGTime.Milliseconds(), played)
	if a.analysisCfg.PEGModel == "practical" {
		args += " model practical"
	}
	if a.analysisCfg.PEGEarlyCutoff {
		args += " cutoff"
	}
	if a.analysisCfg.Threads > 0 {
		args += fmt.Sprintf(" threads %d", a.analysisCfg.Threads)
	}
	lines, err := a.search(ctx, cgp, args)
	if err != nil {
		return fmt.Errorf("PEG solve failed: %w", err)
	}
	plays := siuengine.PegPlays(lines)
	if len(plays) == 0 {
		return errors.New("PEG solver produced no results")
	}
	analysis.PEGPlies = plies
	if st, ok := siuengine.FinalPegStatus(lines); ok {
		analysis.PEGDepth, analysis.PEGStatus = st.Depth, st.Status
		analysis.PEGEndgames, analysis.PEGMs = st.Endgames, st.TimeMs
		analysis.PEGOrderings, analysis.PEGModel = st.Orderings, st.Model
	}
	moves := make([]*move.Move, len(plays))
	for i, p := range plays {
		if moves[i], err = siuengine.MoveFromSIU(g, p.Move); err != nil {
			return err
		}
	}

	optimal := plays[0]
	analysis.OptimalMove = moves[0]
	// Every play is valued over the same orderings.
	noutcomes := float64(optimal.Orderings())
	if noutcomes == 0 {
		noutcomes = float64(g.Bag().TilesRemaining())
	}
	analysis.OptimalWinProb = optimal.Points / noutcomes

	played_ := -1
	for i, m := range moves {
		if m.Equals(analysis.PlayedMove, false, true) {
			played_ = i
			break
		}
	}
	if played_ < 0 {
		return errors.New("played move not found in PEG results")
	}
	playedPlay := plays[played_]
	analysis.PlayedWinProb = playedPlay.Points / noutcomes
	analysis.WinProbLoss = analysis.OptimalWinProb - analysis.PlayedWinProb
	analysis.WasOptimal = analysis.OptimalMove.Equals(analysis.PlayedMove, false, true)

	log.Info().
		Str("optimalMove", moves[0].ShortDescription()).
		Float64("optimalWinProb", analysis.OptimalWinProb).
		Str("playedMove", moves[played_].ShortDescription()).
		Float64("playedWinProb", analysis.PlayedWinProb).
		Float64("winProbLoss", analysis.WinProbLoss).
		Bool("wasOptimal", analysis.WasOptimal).
		Msg("peg-analysis")

	// When win probabilities are tied (within epsilon), use spread data for
	// comparison. The pre-endgame's tiebreak has none for a play that leaves
	// tiles in the bag, such as a pass (what a phony challenged off amounts
	// to): a sim says what those cost, below.
	const epsilon = 1e-6
	needsSim := false
	if !analysis.WasOptimal && analysis.WinProbLoss < epsilon && analysis.WinProbLoss > -epsilon {
		if optimal.HasSpread && playedPlay.HasSpread {
			optimalAvgSpread := float64(optimal.Spread) / float64(optimal.Orderings())
			playedAvgSpread := float64(playedPlay.Spread) / float64(playedPlay.Orderings())
			if spreadDiff := optimalAvgSpread - playedAvgSpread; spreadDiff > epsilon {
				analysis.SpreadLoss = int16(spreadDiff + 0.5)
			}
		} else {
			needsSim = true
		}
	}

	analysis.OptimalIsBingo = isBingo(analysis.OptimalMove)
	analysis.PlayedIsBingo = isBingo(analysis.PlayedMove)

	// Enriched data: top 5 plays + played move, each with its orderings.
	results := make([]*PEGPlayResult, 0, 6)
	playedIncluded := false
	for i := range plays {
		isPlayed := i == played_
		if len(results) < 5 || (isPlayed && !playedIncluded) {
			r, err := a.pegPlayToResult(&plays[i], moves[i], g.Board(), noutcomes, isPlayed)
			if err != nil {
				return err
			}
			results = append(results, r)
		}
		if isPlayed {
			playedIncluded = true
		}
		if len(results) >= 5 && playedIncluded {
			break
		}
	}
	analysis.TopPEGPlays = results
	// Last: the engine answers for its latest search, and the orderings
	// above are the pre-endgame's.
	if needsSim {
		analysis.SpreadLoss, err = a.spreadLossBySim(ctx, cgp, optimal.Move, played)
	}
	return err
}

// spreadLossBySim is how many points worse than best the played move does
// (both in the engine's notation), 0 if it does no worse, for plays a
// pre-endgame finds win as often but doesn't have both spreads of. Both are
// simmed as much, on the same seed, to the end of the game, played out with
// static moves: the endgame searches of a sim's rollouts settle who wins,
// not by how much, so they would give no spread. An estimate, then: 24 for
// the pass of testdata/phony_peg_off.gcg, 25 by solving the opponent's
// replies for each tile the bag could hold.
func (a *Analyzer) spreadLossBySim(ctx context.Context, cgp, best, played string) (int16, error) {
	args := fmt.Sprintf("sim seed 1 depth 10 iterations %d movetime %d leaves 0 summaries 0 only %s %s",
		analyzerSpreadRollouts, a.analysisCfg.PEGTime.Milliseconds(), best, played)
	if a.analysisCfg.Threads > 0 {
		args += fmt.Sprintf(" threads %d", a.analysisCfg.Threads)
	}
	lines, err := a.search(ctx, cgp, args)
	if err != nil {
		return 0, fmt.Errorf("simulation for the spread failed: %w", err)
	}
	equity := map[string]float64{}
	for _, p := range siuengine.FinalSimPlays(lines) {
		if p.Iters > 0 {
			equity[p.Move] = p.Equity
		}
	}
	b, okBest := equity[best]
	p, okPlayed := equity[played]
	if !okBest || !okPlayed {
		return 0, errors.New("simulation for the spread produced no results")
	}
	log.Info().Str("best", best).Str("played", played).Float64("pointsLost", b-p).Msg("peg-spread-by-sim")
	return int16(max(b-p, 0) + 0.5), nil
}

// pegPlayToResult is a pre-endgame play's result, its orderings read from
// the engine (`result outcomes`).
func (a *Analyzer) pegPlayToResult(p *siuengine.PegPlay, m *move.Move, bd *board.GameBoard, noutcomes float64, isPlayed bool) (*PEGPlayResult, error) {
	winProb := 0.0
	if noutcomes > 0 {
		winProb = p.Points / noutcomes
	}
	var outcomes []*PEGOutcomeResult
	if !p.Cut {
		lines, err := a.engine.Command("result outcomes " + p.Move)
		if err != nil {
			return nil, err
		}
		for _, o := range siuengine.PegOutcomes(lines) {
			outcomes = append(outcomes, &PEGOutcomeResult{Tiles: o.Bag, Outcome: o.Outcome, Count: o.Count, Win: o.Win, Draw: o.Draw, Loss: o.Loss})
		}
	}
	avgSpread := 0.0
	if p.HasSpread && p.Orderings() > 0 {
		avgSpread = float64(p.Spread) / float64(p.Orderings())
	}
	return &PEGPlayResult{
		MoveDescription: describeMove(m, bd),
		Score:           m.Score(),
		Leave:           m.LeaveString(),
		IsBingo:         m.BingoPlayed(),
		WinProb:         winProb,
		Outcomes:        outcomes,
		HasSpread:       p.HasSpread,
		AvgSpread:       avgSpread,
		IsPlayedMove:    isPlayed,
		IsIgnored:       p.Cut,
		Wins:            p.Wins,
		Draws:           p.Draws,
		Losses:          p.Losses,
	}, nil
}

// analyzeWithEndgame analyzes a turn using the endgame search (0 tiles in bag)
func (a *Analyzer) analyzeWithEndgame(ctx context.Context, g *game.Game, analysis *TurnAnalysis) error {
	if a.engine == nil {
		return errNoEngine
	}
	// Capture current spread before the move for blown endgame detection
	analysis.CurrentSpread = g.SpreadFor(g.PlayerOnTurn())

	// The opponent holds what is unseen; the played move is solved too
	// (`also`). The best line stops after EndgameTime with what it has,
	// and the played move is then solved as deep, with as long of its own.
	cgp, err := siuengine.SetRackField(g.ToCGP(false), "")
	if err != nil {
		return err
	}
	// Deepened (`id`), so a search cut short answers with the last depth.
	args := fmt.Sprintf("endgame depth %d movetime %d id also %s", a.analysisCfg.EndgamePlies,
		a.analysisCfg.EndgameTime.Milliseconds(), siuengine.MoveToSIU(analysis.PlayedMove, g.Board(), g.Alphabet()))
	if a.analysisCfg.Threads > 0 {
		args += fmt.Sprintf(" threads %d", a.analysisCfg.Threads)
	}
	lines, err := a.search(ctx, cgp, args)
	if err != nil {
		return fmt.Errorf("endgame solve failed: %w", err)
	}
	best, ranked := siuengine.EndgameResult(lines)
	if best == nil || len(best.Line) == 0 {
		return errors.New("no principal variation found")
	}
	pv, err := siuengine.ReplayLine(g, best.Line)
	if err != nil {
		return err
	}
	analysis.OptimalMove = pv[0]
	analysis.OptimalFinalSpread = int16(best.Spread)
	analysis.WasOptimal = analysis.PlayedMove.Equals(analysis.OptimalMove, false, true)

	// The lines found: the best, and the played move's.
	var variations []*EndgameVariationResult
	playedFound := analysis.WasOptimal
	for _, r := range ranked {
		moves, err := siuengine.ReplayLine(g, r.Line)
		if err != nil {
			return err
		}
		if len(moves) == 0 {
			continue
		}
		if !analysis.WasOptimal && analysis.PlayedMove.Equals(moves[0], false, true) {
			analysis.SpreadLoss = int16(best.Spread - r.Spread)
			playedFound = true
		}
		variations = append(variations, pvLineToResult(moves, g.Board(), int16(r.Spread), r.Searched))
	}
	if !playedFound {
		log.Warn().Str("move", analysis.PlayedMove.ShortDescription()).
			Msg("played move not found in endgame variations")
		return fmt.Errorf("played move not found in variations")
	}

	analysis.OptimalIsBingo = isBingo(analysis.OptimalMove)
	analysis.PlayedIsBingo = isBingo(analysis.PlayedMove)

	// Everything past the searched prefix is the greedy playout's
	// continuation, so it is marked rather than presented as solved.
	analysis.PrincipalVariation = pvLineToResult(pv, g.Board(), int16(best.Spread), best.Searched)
	analysis.OtherVariations = variations
	return nil
}

// pvLineToResult converts a slice of moves and final spread into an
// EndgameVariationResult. numSearched is how many leading moves the search
// itself proved; the rest came from the greedy playout and are marked estimated.
// The moves are written on a copy of bd, the board the line starts from, each
// played on it in turn.
func pvLineToResult(moves []*move.Move, bd *board.GameBoard, finalSpread int16, numSearched int) *EndgameVariationResult {
	moveResults := make([]*EndgameMoveResult, 0, len(moves))
	if bd != nil {
		bd = bd.Copy()
	}
	for i, m := range moves {
		if m == nil {
			break
		}
		desc := describeMove(m, bd)
		if bd != nil && m.Action() == move.MoveTypePlay {
			bd.PlaceMoveTiles(m)
		}
		moveResults = append(moveResults, &EndgameMoveResult{
			MoveDescription: desc,
			Score:           m.Score(),
			MoveNumber:      i + 1,
			IsEstimated:     i >= numSearched,
		})
	}
	return &EndgameVariationResult{
		Moves:       moveResults,
		FinalSpread: finalSpread,
	}
}

// calculatePlayerSummaries calculates aggregate statistics for each player
func (a *Analyzer) calculatePlayerSummaries(result *GameAnalysisResult) {
	for i := 0; i < 2; i++ {
		summary := result.PlayerSummaries[i]
		if summary.TurnsPlayed == 0 {
			continue
		}

		var totalWinProbLoss float64
		winProbCount := 0

		for _, turn := range result.Turns {
			if turn.PlayerIndex != i {
				continue
			}

			// Count win prob loss for non-endgame phases
			if turn.Phase != PhaseEndgame {
				totalWinProbLoss += turn.WinProbLoss
				winProbCount++
			}

			// Add mistake points to the mistake index
			summary.MistakeIndex += mistakePoints(turn.MistakeCategory)

			// Count mistakes by size
			switch turn.MistakeCategory {
			case "Small":
				summary.SmallMistakes++
			case "Medium":
				summary.MediumMistakes++
			case "Large":
				summary.LargeMistakes++
			}

			// Count the turns a bingo was best, and the bingos missed
			if bingoWasBest(turn.OptimalIsBingo, turn.PlayedIsBingo, turn.MissedBingo) {
				summary.AvailableBingos++
			}
			if turn.MissedBingo {
				summary.MissedBingos++
			}
		}

		if winProbCount > 0 {
			summary.AvgWinProbLoss = totalWinProbLoss / float64(winProbCount)
		}

		// Calculate estimated ELO based on mistake index
		summary.EstimatedELO = estimateELO(summary.MistakeIndex)
	}
}
