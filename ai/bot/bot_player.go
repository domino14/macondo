package bot

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"

	aiturnplayer "github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/word-golib/kwg"

	"github.com/domino14/macondo/endgame/negamax"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/preendgame"
	"github.com/domino14/macondo/rangefinder"
	"github.com/domino14/macondo/triton"
	"github.com/domino14/macondo/turnplayer"
	"github.com/rs/zerolog/log"
	"lukechampine.com/frand"
)

type BotConfig struct {
	config.Config
	PEGAdjustmentFile string
	LeavesFile        string
	MinSimPlies       int
	// FixedSimPlies, when positive, makes every sim exactly this deep while
	// tiles are left in the bag (see eliteBestPlay).
	FixedSimPlies int
	// SimPlays, when positive, is how many of the top plays by static
	// equity a simming bot sims (default 100).
	SimPlays int
	// SimStopRule is the bot's sims' stopping rule (montecarlo.ParseStopRule;
	// empty is bai), and SimStopCap, when positive, a bai or paired sim's
	// budget in rollouts per play (default 1,000).
	SimStopRule string
	SimStopCap  int
	// SimPlayCap stops a bai sim once its leading play has been rolled out
	// this many times, told apart from the rest or not: 0 is the default
	// (10,000), negative no such stop.
	SimPlayCap int
	// TritonModel, when set, is the Triton model this bot's ML evaluation
	// queries (version 1) instead of the game's global one.
	TritonModel          string
	SimThreads           int
	StochasticStaticEval bool
	// InferenceTau overrides the default softmax temperature for inference.
	// If 0, the default SoftmaxTemperature constant is used.
	InferenceTau float64
	// InferenceTauScale multiplies the temperature in use, pinned or
	// scheduled. 0 leaves it alone.
	InferenceTauScale float64
	// InferenceTauCap caps the temperature in use (after any scale). 0 means
	// DefaultInferenceTauCap; negative means no cap.
	InferenceTauCap float64
	// InferenceMinInfoBits skips reads that moved less than this far from
	// the tile counts (RangeFinder.InfoBits): the sim then runs as the plain
	// sim bot's. 0 uses every read.
	InferenceMinInfoBits float64
	// InferenceTimeSecs is the wall-clock budget per turn for inference.
	// If 0, defaults to 20 seconds.
	InferenceTimeSecs int
	// InferenceSimIters is the max mini-sim iterations per rack candidate.
	// If 0, defaults to 200.
	InferenceSimIters int
	// InferenceMiniSimPlays and InferenceMiniSimPlies shape each mini-sim: top
	// static plays considered beside the observed one, and plies. 0 = 10 and 2.
	InferenceMiniSimPlays int
	InferenceMiniSimPlies int
	// InferenceMaxEnumeratedLeaves is the threshold for switching from Monte Carlo
	// sampling to exhaustive enumeration. If 0, defaults to DefaultMaxEnumeratedLeaves.
	InferenceMaxEnumeratedLeaves int
	// InferenceBudget bounds inference by leaves measured -- one mini-sim each --
	// instead of by wall clock, which is what makes a position infer the same way
	// twice. If 0, InferenceTimeSecs applies instead.
	InferenceBudget int
	// QuickEndgamePlies > 0 makes a non-solving bot play close endgames
	// (bag empty, |spread| <= QuickEndgameMargin; margin 0 = always) with a
	// quick N-ply search (greedy playout at the leaves), capped at
	// QuickEndgameCapMs per move (0 = 250), falling back to the static move.
	QuickEndgamePlies  int
	QuickEndgameMargin int
	QuickEndgameCapMs  int
	// QuickEndgameNoPrune skips the solver's pruned word graph.
	QuickEndgameNoPrune bool
	// NoSimEndgameLeaves makes the bot's sims play endgames out with static
	// moves even with one or two tiles in the bag, instead of searching them
	// (montecarlo.EndgameLeafMaxBag).
	NoSimEndgameLeaves bool
	// If UseOppRacksInAnalysis is true, will use opponent rack info for simulation/pre-endgames/etc
	UseOppRacksInAnalysis bool
	// OracleInference skips the Bayesian inference loop and instead uses the
	// opponent's true leave (from game history) directly in simulation.
	// Establishes the upper bound on inference benefit.
	OracleInference bool
	// EndgameTTable is the transposition table to inject into the endgame and
	// pre-endgame solvers. When nil (default / shell path) the bot lazily
	// creates its own table on first use and reuses it across turns.
	// In autoplay the GameRunner creates one table per concurrent game and
	// injects it here so games never share TT state.
	EndgameTTable *negamax.TranspositionTable
	// EndgameTTableFraction overrides the memory fraction used when the TT is
	// Reset inside Solve. 0 falls back to the config value.
	EndgameTTableFraction float64
	// EndgameThreads sets threads inside a single endgame solve.
	// 0 defaults to runtime.NumCPU() (shell path).
	EndgameThreads int
	// PreendgameThreads sets threads inside a single pre-endgame solve.
	// 0 defaults to runtime.NumCPU() (shell path).
	PreendgameThreads int
}

type BotTurnPlayer struct {
	aiturnplayer.AIStaticTurnPlayer
	botType               pb.BotRequest_BotCode
	endgamer              *negamax.Solver
	preendgamer           *preendgame.Solver
	simmer                *montecarlo.Simmer
	simmerCalcs           []equity.EquityCalculator
	simThreads            int
	minSimPlies           int
	fixedSimPlies         int
	simPlays              int
	tritonClient          *triton.TritonClient
	cfg                   *BotConfig
	lastMoves             []*move.Move
	inferencer            *rangefinder.RangeFinder
	lastCalculatedDetails string
	// prevRead is the last turn's read, for the two-turn read (carry.go).
	prevRead *cachedRead
	// endgameTTable is the bot's transposition table, shared between endgame
	// and pre-endgame solvers (they never run simultaneously within a turn).
	// Lazily allocated on first use when not injected via BotConfig.
	endgameTTable     *negamax.TranspositionTable
	endgameThreads    int
	preendgameThreads int
	// QuickEndgameSolves counts the moves chosen by the quick endgame search.
	QuickEndgameSolves int
	// lastInfoBits is the InfoBits of the read behind the last BestPlay, NaN
	// when there was none.
	lastInfoBits float64
}

// LastInferenceInfoBits is how informative the last turn's read was
// (RangeFinder.InfoBits), NaN when the bot did not infer.
func (p *BotTurnPlayer) LastInferenceInfoBits() float64 {
	return p.lastInfoBits
}

// Inferencer is the bot's range finder, holding the last turn's read; nil for
// a bot that does not infer.
func (p *BotTurnPlayer) Inferencer() *rangefinder.RangeFinder {
	return p.inferencer
}

func NewBotTurnPlayer(conf *BotConfig, opts *turnplayer.GameOptions,
	players []*pb.PlayerInfo, botType pb.BotRequest_BotCode) (*BotTurnPlayer, error) {

	opts.SetDefaults(&conf.Config)
	rules, err := game.NewBasicGameRules(&conf.Config, opts.Lexicon.Name, opts.BoardLayoutName,
		opts.Lexicon.Distribution, game.CrossScoreAndSet, opts.Variant)

	if err != nil {
		return nil, err
	}
	p, err := turnplayer.BaseTurnPlayerFromRules(opts, players, rules)
	if err != nil {
		return nil, err
	}
	return addBotFields(p, conf, botType)
}

func NewBotTurnPlayerFromGame(g *game.Game, conf *BotConfig, botType pb.BotRequest_BotCode) (*BotTurnPlayer, error) {
	gr := &turnplayer.BaseTurnPlayer{Game: g}
	return addBotFields(gr, conf, botType)
}

func addBotFields(p *turnplayer.BaseTurnPlayer, conf *BotConfig, botType pb.BotRequest_BotCode) (*BotTurnPlayer, error) {
	var calculators []equity.EquityCalculator

	if botType == pb.BotRequest_NO_LEAVE_BOT {
		calculators = []equity.EquityCalculator{equity.NewNoLeaveCalculator()}
	} else {
		c1, err := equity.NewExhaustiveLeaveCalculator(
			p.LexiconName(), &conf.Config, conf.LeavesFile)
		if err != nil {
			return nil, err
		}
		c2 := &equity.OpeningAdjustmentCalculator{}
		c3, err := equity.NewPreEndgameAdjustmentCalculator(
			&conf.Config, p.LexiconName(), conf.PEGAdjustmentFile)
		if err != nil {
			return nil, err
		}
		c4 := &equity.EndgameAdjustmentCalculator{}
		calculators = []equity.EquityCalculator{c1, c2, c3, c4}
	}
	aip, err := aiturnplayer.AddAIFields(p, &conf.Config, calculators)
	if err != nil {
		return nil, err
	}
	btp := &BotTurnPlayer{
		AIStaticTurnPlayer: *aip,
		botType:            botType,
		cfg:                conf,
	}
	if conf.TritonModel != "" {
		// The bot's own model, as a base name: its variant for this
		// lexicon if there is one (see game.ResolveMLModel).
		name, err := p.Game.ResolveMLModel(conf.TritonModel)
		if err != nil {
			return nil, err
		}
		if err := triton.SetCompression(conf.Config.GetString(config.ConfigTritonGRPCCompression)); err != nil {
			return nil, err
		}
		tc, err := triton.NewTritonClient(conf.Config.GetString(config.ConfigTritonURL), name, "1")
		if err != nil {
			return nil, fmt.Errorf("triton client for %s: %w", name, err)
		}
		if err := tc.DetectOutputs(); err != nil {
			if botType == pb.BotRequest_FAST_ML_BOT {
				return nil, fmt.Errorf("triton model %s is not ready: %w", name, err)
			}
			log.Warn().Err(err).Str("model", name).Msg("could not read the model's outputs; requesting value only")
		}
		btp.tritonClient = tc
	} else if botType == pb.BotRequest_FAST_ML_BOT && conf.Config.GetBool(config.ConfigTritonUseTriton) {
		// The ML bot plays through the game's client, on the configured
		// model for this lexicon: check that it is served before the first
		// game rather than on the first move.
		name, err := p.Game.MLModelName()
		if err != nil {
			return nil, err
		}
		ver := conf.Config.GetString(config.ConfigTritonModelVersion)
		if err := triton.SetCompression(conf.Config.GetString(config.ConfigTritonGRPCCompression)); err != nil {
			return nil, err
		}
		tc, err := triton.NewTritonClient(conf.Config.GetString(config.ConfigTritonURL), name, ver)
		if err != nil {
			return nil, fmt.Errorf("triton client for %s: %w", name, err)
		}
		if err := tc.DetectOutputs(); err != nil {
			return nil, fmt.Errorf("triton model %s v%s is not ready: %w", name, ver, err)
		}
	}

	// If it is a simming bot, add more fields.
	if HasSimming(botType) {
		log.Info().Msg("adding fields for simmer")
		leaveFile := "" // use default
		if p.Rules().BoardName() == board.SuperCrosswordGameLayout {
			leaveFile = "super-leaves.klv2"
		}
		c, err := equity.NewCombinedStaticCalculator(
			p.LexiconName(), p.Config(), leaveFile, equity.PEGAdjustmentFilename)
		if err != nil {
			return nil, err
		}
		btp.simmer = &montecarlo.Simmer{}
		btp.simmerCalcs = []equity.EquityCalculator{c}
		if conf.MinSimPlies > 0 {
			btp.SetMinSimPlies(conf.MinSimPlies)
		}
		btp.fixedSimPlies = conf.FixedSimPlies
		btp.simPlays = conf.SimPlays
		if conf.SimThreads > 0 {
			btp.SetSimThreads(conf.SimThreads)
		}
	}
	if HasEndgame(botType) {
		log.Info().Msg("adding fields for endgame")
		btp.endgamer = &negamax.Solver{}
	}
	if HasPreendgame(botType) {
		log.Info().Msg("adding fields for pre-endgame")
		btp.preendgamer = &preendgame.Solver{}
	}
	// Wire injected TT and per-solve thread counts (autoplay path).
	// For the shell / interactive path these are all zero/nil, so the bot
	// lazily creates its own table and uses NumCPU threads (see elite.go).
	if conf.EndgameTTable != nil {
		btp.endgameTTable = conf.EndgameTTable
	}
	if conf.EndgameThreads > 0 {
		btp.endgameThreads = conf.EndgameThreads
	}
	if conf.PreendgameThreads > 0 {
		btp.preendgameThreads = conf.PreendgameThreads
	}
	if HasInfer(botType) {
		log.Info().Msg("adding fields for rangefinder")
		btp.inferencer = &rangefinder.RangeFinder{}
	}

	return btp, nil
}

func (p *BotTurnPlayer) GenerateMoves(numPlays int) []*move.Move {
	curRack := p.RackFor(p.PlayerOnTurn())
	oppRack := p.RackFor(p.NextPlayer())
	gen := p.MoveGenerator()
	// in case we don't have full rack info:
	unseen := int(oppRack.NumTiles()) + p.Bag().TilesRemaining()
	exchAllowed := unseen-game.RackTileLimit >= p.ExchangeLimit()
	gen.SetMaxCanExchange(game.MaxCanExchange(unseen-game.RackTileLimit, p.ExchangeLimit()))

	gg := gen.(*movegen.GordonGenerator)
	plays, wordSmog := aiturnplayer.GenerateWordSmogTopPlays(gg, curRack, exchAllowed, numPlays)
	if !wordSmog {
		gen.GenAll(curRack, exchAllowed)
		plays = gg.Plays()
	}

	p.AssignEquity(plays, p.Board(), p.Bag(), oppRack)
	if numPlays == 1 {
		// Plays aren't sorted yet. Equal equities go by TiebreaksBetter, as
		// TopPlays and the best-play search order them, not by where the
		// sort leaves them.
		sort.Slice(plays, func(i, j int) bool {
			ei, ej := plays[i].Equity(), plays[j].Equity()
			if ei != ej {
				return ei > ej
			}
			return plays[i].TiebreaksBetter(plays[j])
		})
		return []*move.Move{filter(p.Config(), p.Game, curRack, plays, p.botType, p.LexiconName())}
	}

	return p.TopPlays(plays, numPlays)
}

type moveEval struct {
	move *move.Move
	eval float32
	idx  int
}

// ChooseMoveWithExploration selects a move using a temperature-controlled
// softmax distribution. Assume that moves are already sorted from
// best to worst.
func ChooseMoveWithExploration(moves []*move.Move, temperature float64) (*move.Move, error) {
	return ChooseMoveWithExplorationRand(moves, temperature, frand.Float64)
}

// ChooseMoveWithExplorationRand is ChooseMoveWithExploration drawing its
// uniform variate from `uniform`, so a seeded caller replays the same choice.
func ChooseMoveWithExplorationRand(moves []*move.Move, temperature float64, uniform func() float64) (*move.Move, error) {
	if len(moves) == 0 {
		return nil, fmt.Errorf("moves slice cannot be empty")
	}

	// For pure exploitation (temperature = 0 or close to it), just find the best move.
	if temperature < 1e-6 {
		return moves[0], nil
	}

	// --- Softmax Implementation ---

	// 1. Find the max score for numerical stability.
	// Subtracting the max score before exponentiating prevents large scores
	// from causing float64 overflow, without changing the final probabilities.
	maxScore := moves[0].Equity()

	// 2. Calculate the exponentiated scores divided by temperature and sum them up.
	sum := 0.0
	probabilities := make([]float64, len(moves))
	for i, m := range moves {
		// Apply temperature and subtract maxScore for stability
		prob := math.Exp((m.Equity() - maxScore) / temperature)
		probabilities[i] = prob
		sum += prob
	}

	// 3. Normalize to get the final probabilities
	for i := range probabilities {
		probabilities[i] /= sum
	}

	// --- Weighted Random Choice Implementation ---

	// 4. Create a cumulative distribution for sampling.
	// Example: [0.1, 0.8, 0.1] becomes [0.1, 0.9, 1.0]
	cdf := make([]float64, len(probabilities))
	cdf[0] = probabilities[0]
	for i := 1; i < len(probabilities); i++ {
		cdf[i] = cdf[i-1] + probabilities[i]
	}

	// 5. Pick a random number and find which "bucket" it falls into.
	r := uniform()
	for i, c := range cdf {
		if r < c {
			return moves[i], nil
		}
	}

	// Fallback to the last move in case of floating point inaccuracies
	return moves[len(moves)-1], nil
}

func (p *BotTurnPlayer) SetLastMoves(m []*move.Move) {
	p.lastMoves = m
}

func (p *BotTurnPlayer) AddLastMove(m *move.Move) {
	p.lastMoves = append(p.lastMoves, m)
}

func (p *BotTurnPlayer) BestPlay(ctx context.Context) (*move.Move, error) {
	if HasSimming(p.botType) || HasEndgame(p.botType) || HasInfer(p.botType) || HasPreendgame(p.botType) {
		return eliteBestPlay(ctx, p)
	}
	if m, ok := p.quickEndgameMove(ctx); ok {
		return m, nil
	}
	if p.botType == pb.BotRequest_FAST_ML_BOT {
		if p.Bag().TilesRemaining() == 0 {
			// The bag is empty. Let's use the HastyBot endgame algorithm.
			log.Debug().Msg("Using HastyBot endgame algorithm for fast ML bot")
			return p.GenerateMoves(1)[0], nil
		}
		// Fast ML bot uses a different method
		moves := p.GenerateMoves(mlCandidates())

		if len(moves) == 1 {
			return moves[0], nil
		}
		var lc *equity.ExhaustiveLeaveCalculator
		for _, c := range p.Calculators() {
			if e, ok := c.(*equity.ExhaustiveLeaveCalculator); ok {
				lc = e
				break
			}
		}
		if lc == nil {
			return nil, errors.New("no ExhaustiveLeaveCalculator found for fast ML bot")
		}
		resp, err := p.MLEvaluateMovesWith(p.tritonClient, moves, lc, p.lastMoves)
		if err != nil {
			log.Error().Err(err).Msg("Failed to evaluate moves for fast ML bot")
			return nil, err
		}
		// Best value first; in a decided game, the best expected final spread
		// among the value head's near-ties (see mlrank.go).
		ranked := rankMLMoves(moves, resp.Value, resp.Spread, p.SpreadFor(p.PlayerOnTurn()), mlDecidedThreshold())
		return ranked[0], nil
	} else if p.botType == pb.BotRequest_RANDOM_BOT_WITH_TEMPERATURE {

		// Random bot just picks a random move among top N (not currenetly configurable)
		moves := p.GenerateMoves(50)
		if len(moves) == 0 {
			return nil, errors.New("no moves available for random bot")
		}
		temperature := 0.0
		// // Choose more exploratory moves early in the game.
		if p.Bag().TilesRemaining() > 60 {
			temperature = 1.0
		}
		move, err := ChooseMoveWithExploration(moves, temperature)
		if err != nil {
			log.Error().Err(err).Msg("Failed to choose move with exploration for random bot")
			return nil, err
		}
		return move, nil
	}
	return p.GenerateMoves(1)[0], nil
}

// Returns a string summary of details from a previous call to BestPlay.
func (p *BotTurnPlayer) BestPlayDetails(ctx context.Context) string {
	if HasSimming(p.botType) || HasEndgame(p.botType) || HasInfer(p.botType) || HasPreendgame(p.botType) {
		return p.lastCalculatedDetails
	} else {
		return "(No summary)"
	}
}

func (p *BotTurnPlayer) SetEquityCalculators(calcs []equity.EquityCalculator) {
	p.SetCalculators(calcs)
}

func (p *BotTurnPlayer) GetBotType() pb.BotRequest_BotCode {
	return p.botType
}

func (p *BotTurnPlayer) SetBotType(b pb.BotRequest_BotCode) {
	p.botType = b
}

func (p *BotTurnPlayer) SetSimThreads(t int) {
	p.simThreads = t
}

func (p *BotTurnPlayer) SetEndgameThreads(t int) {
	p.endgameThreads = t
}

func (p *BotTurnPlayer) SetPreendgameThreads(t int) {
	p.preendgameThreads = t
}

func (p *BotTurnPlayer) SetMinSimPlies(t int) {
	p.minSimPlies = t
}

// ScoreLastInference grades the posterior from the last call to BestPlay against
// a leave the caller knows to be the true one. Only useful in a self-play
// experiment, where the opponent's rack is on hand; ok is false when this bot
// does not infer or has nothing inferred yet.
func (p *BotTurnPlayer) ScoreLastInference(leave []tilemapping.MachineLetter) (rangefinder.LeaveScore, bool) {
	if p.inferencer == nil || !HasInfer(p.botType) {
		return rangefinder.LeaveScore{}, false
	}
	inf := p.inferencer.Inferences()
	if inf == nil || len(inf.InferredRacks) == 0 || len(leave) != inf.RackLength {
		return rangefinder.LeaveScore{}, false
	}
	return p.inferencer.ScoreLeave(leave), true
}

// LastInferenceCount returns the number of unique inferred racks found
// during the last call to BestPlay, or -1 if inference was not attempted.
func (p *BotTurnPlayer) LastInferenceCount() int {
	if p.inferencer == nil {
		return -1
	}
	inferences := p.inferencer.Inferences()
	if inferences == nil {
		return -1
	}
	return len(inferences.InferredRacks)
}

var (
	quickEndgameTable     = &negamax.TranspositionTable{}
	quickEndgameTableOnce sync.Once
)

// quickEndgameMove plays a close endgame with a quick N-ply search when the
// bot is configured for it (see BotConfig.QuickEndgamePlies). It searches on
// a copy, as the full endgame engine does, and returns the search's first
// move; on a timeout or error the caller falls back to its usual choice.
func (p *BotTurnPlayer) quickEndgameMove(ctx context.Context) (*move.Move, bool) {
	cfg := p.cfg
	if cfg == nil || cfg.QuickEndgamePlies <= 0 || p.Bag().TilesRemaining() > 0 ||
		p.Game.Playing() != pb.PlayState_PLAYING {
		return nil, false
	}
	onturn := p.Game.PlayerOnTurn()
	if cfg.QuickEndgameMargin > 0 {
		spread := p.Game.SpreadFor(onturn)
		if spread > cfg.QuickEndgameMargin || spread < -cfg.QuickEndgameMargin {
			return nil, false
		}
	}
	capMs := cfg.QuickEndgameCapMs
	if capMs <= 0 {
		capMs = 250
	}
	_, seq, err := QuickEndgameSearch(ctx, p.Game, cfg.QuickEndgamePlies,
		time.Duration(capMs)*time.Millisecond, cfg.QuickEndgameNoPrune)
	if err != nil || len(seq) == 0 {
		return nil, false
	}
	m := &move.Move{}
	m.CopyFrom(seq[0])
	p.QuickEndgameSolves++
	return m, true
}

// QuickEndgameSearch is the quick endgame search of the bots that do not
// solve endgames (see BotConfig.QuickEndgamePlies), for the player on turn
// in g: one search plies deep on one thread, with no iterative deepening,
// each leaf valued by a greedy playout, looking only for the game's result
// (a (-1, 1) window around an even final spread). g is not changed. If limit
// passes first it returns the context's error; the bots then fall back to
// their static move. The value is relative to the current spread, and with
// the result-only window only its sign against that spread means anything.
func QuickEndgameSearch(ctx context.Context, g *game.Game, plies int,
	limit time.Duration, noPrune bool) (int16, []*move.Move, error) {

	gd, err := kwg.GetKWG(g.Config().WGLConfig(), g.LexiconName())
	if err != nil {
		return 0, nil, err
	}
	// One shared, lock-free transposition table for every bot in the process.
	quickEndgameTableOnce.Do(func() {
		quickEndgameTable.Reset(0.02, g.Board().Dim())
	})
	gameCopy := g.Copy()
	gameCopy.SetBackupMode(game.SimulationMode)
	gameCopy.SetStateStackLength(plies + negamax.MaxGreedyPlayoutPlies + 5)
	gameCopy.SetEndgameMode(true)
	gen := movegen.NewGordonGenerator(gd, gameCopy.Board(), gameCopy.Bag().LetterDistribution())
	s := new(negamax.Solver)
	if err := s.Init(gen, gameCopy); err != nil {
		return 0, nil, err
	}
	s.SetTTable(quickEndgameTable)
	s.SetThreads(1)
	s.SetSkipMaterialize(false)
	if noPrune {
		// Building a pruned word graph per solve costs more than a 2-ply
		// search saves with it (+3.6% net-vs-net generation, 10/17/26).
		s.SetPrunedKWGOptim(false)
	}
	// Result-only search: a (-1, 1) root window. Same game results as the
	// full window on 500 close endgames, at a tenth of the time.
	s.SetFirstWinOptim(true)
	sctx, cancel := context.WithTimeout(ctx, limit)
	defer cancel()
	return s.QuickAndDirtySolve(sctx, plies, 0)
}
