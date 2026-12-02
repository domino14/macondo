package shell

import (
	"strings"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/montecarlo/stats"
	"github.com/domino14/macondo/move"
)

// explain runs its sims on Go's simmer (until it goes through the engine):
// the parameters and setup below are its.

// defaultSimStopRule is the rule `sim -stop` uses unless -stoprule names
// another.
const defaultSimStopRule = montecarlo.StopRuleBAI

type simParams struct {
	threads               int
	plies                 int
	stoppingCondition     montecarlo.StoppingCondition
	autostopPPScaling     int
	autostopIterCutoff    int
	autostopCheckInterval int
	knownOppRack          []tilemapping.MachineLetter
	inferMode             montecarlo.InferenceMode
	avoidTrimMoves        []*move.Move
	endgameLeaves         bool
	stopRule              montecarlo.StopRule
	stopCap               int
	playCap               int
	bagCycle              bool
	maxTime               time.Duration
	// For experiment mode
	fixediters    int
	fixedplies    int
	fixedsimcount int
}

func (sc *ShellController) setSimmerParams(simmer *montecarlo.Simmer, params simParams) error {
	if params.threads != 0 {
		simmer.SetThreads(params.threads)
	}
	simmer.SetEndgameLeaves(params.endgameLeaves)
	simmer.SetStopRule(params.stopRule)
	simmer.SetStopCapPerPlay(params.stopCap)
	simmer.SetBAIBestPlayCap(params.playCap)
	simmer.SetBAIBagCycle(params.bagCycle)
	simmer.SetTimeLimit(params.maxTime)
	err := simmer.PrepareSim(params.plies, sc.curPlayList)
	if err != nil {
		return err
	}
	simmer.SetStoppingCondition(params.stoppingCondition)
	if params.autostopPPScaling > 0 {
		simmer.SetAutostopPPScaling(params.autostopPPScaling)
	}
	if params.autostopIterCutoff > 0 {
		simmer.SetAutostopIterationsCutoff(params.autostopIterCutoff)
	}
	if params.autostopCheckInterval > 0 {
		simmer.SetAutostopCheckInterval(uint64(params.autostopCheckInterval))
	}

	if params.inferMode != montecarlo.InferenceOff {
		inferences := sc.rangefinder.Inferences()
		mode := params.inferMode
		// Tile-placement inference produces a complete posterior over every
		// feasible leave; sample from it directly instead of gating between
		// inferred racks and random draws.
		if mode == montecarlo.InferenceWeightedRandomRacks && inferences.Complete {
			mode = montecarlo.InferenceCompletePosterior
		}
		simmer.SetInferences(inferences.InferredRacks, inferences.RackLength, mode)
	}
	if len(params.avoidTrimMoves) > 0 {
		simmer.AvoidPruningMoves(params.avoidTrimMoves)
	}
	if len(params.knownOppRack) > 0 {
		simmer.SetKnownOppRack(params.knownOppRack)
	}
	return nil
}

func (sc *ShellController) placeMove(g *bot.BotTurnPlayer, play string) error {
	normalizedPlay := stats.Normalize(play)
	m, err := g.ParseMove(
		g.PlayerOnTurn(), sc.options.lowercaseMoves, strings.Fields(normalizedPlay), false)

	if err != nil {
		return err
	}
	g.SetBackupMode(game.SimulationMode)
	log.Debug().Str("move", m.ShortDescription()).Msg("Playing move")
	err = g.PlayMove(m, false, 0)
	return err
}

func (sc *ShellController) unplaceMove(g *bot.BotTurnPlayer) {
	log.Debug().Msg("Undoing last move")
	g.UnplayLastMove()
	g.SetBackupMode(game.NoBackup)
}
