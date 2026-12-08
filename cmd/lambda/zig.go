package main

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/rs/zerolog"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// The Zig engine (zigcore/, `go auto`: the elite bot's turn) plays for the
// Lambda: MACONDO_ZIG_ENGINE names its binary (else macondo-zig beside the
// Lambda's; config.ZigEnginePath). It runs as a child process
// kept between invocations of a warm Lambda. MACONDO_ZIG_HASH_MB sizes its
// endgame table. It reads word maps (compressed ones first) but never makes
// one; MACONDO_WMP_MAX_MB is the largest it uses (a lexicon with a larger one
// plays on its word graph alone) and MACONDO_ZIG_WMP_BUDGET_MB the most it
// keeps at once, the least recently used given back to make room.
// It uses no rack info tables. MACONDO_ZIG_PRELOAD lists lexicons (LEX or LEX:distribution) whose data it
// loads when the Lambda starts, before the first turn.

// errNoZigEngine: no engine is configured.
var errNoZigEngine = errors.New("no Zig engine (MACONDO_ZIG_ENGINE)")

// errBotType: a bot type the Lambda doesn't play.
var errBotType = errors.New("a bot type the Lambda doesn't play")

var zigEngine *siuengine.Engine

// zigPlayed counts the moves the engine has chosen.
var zigPlayed int

// The largest word map used (RD29's, 437 MB, is; SLV26's, 782 MB, isn't),
// and the most kept at once, in MB.
const (
	defaultWordMapMaxMB    = "500"
	defaultWordMapBudgetMB = "1500"
)

// preloadTimeout bounds the lexicons loaded at start, within the Lambda's
// 10-second init phase.
const preloadTimeout = 8 * time.Second

// zigStopGrace is how long a search may run past its time limit before
// it is stopped, and then before it is given up on.
const zigStopGrace = 5 * time.Second

func envOr(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

// zigGoArgs is the search the engine makes for a bot type. With
// MACONDO_SIM_LEAF_BAG set to n > 0, its sims search the endgames their
// rollouts reach from n tiles in the bag or fewer (the engine's leafbag;
// unset, its 2): 7 is what game analysis uses, about 17 times slower there,
// which a timed turn pays for in rollouts.
func zigGoArgs(bt pb.BotRequest_BotCode) (string, bool) {
	var args string
	switch bt {
	case pb.BotRequest_SIMMING_INFER_BOT:
		args = "auto"
	case pb.BotRequest_SIMMING_BOT:
		args = "auto inferbudget 0"
	default:
		return "", false
	}
	if n, err := strconv.Atoi(os.Getenv("MACONDO_SIM_LEAF_BAG")); err == nil && n > 0 {
		args += fmt.Sprintf(" leafbag %d", n)
		// A play that empties the bag scored by every endgame it can lead
		// to (zigcore/DECISIONS.md), as the analyzer's: more accurate than
		// the endgames its rollouts happen to meet, and no slower at the
		// same depth, but its close endgames are searched 4 plies, which
		// takes time from the rollouts. Off until a match says it helps.
		// args += " leafenum 1000"
	}
	return args, true
}

// startZigEngine starts the engine if it is configured and not running.
func startZigEngine(logger zerolog.Logger) error {
	if zigEngine != nil {
		return nil
	}
	path := cfg.ZigEnginePath()
	if path == "" {
		return errNoZigEngine
	}
	hashMB, _ := strconv.Atoi(os.Getenv("MACONDO_ZIG_HASH_MB"))
	start := time.Now()
	e, err := siuengine.Start(path, siuengine.Options{
		DataPath:      cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       runtime.NumCPU(),
		HashMB:        hashMB,
		Other: [][2]string{
			// No rack info tables: making one takes 2.3 GB and about 20 s on
			// 16 cores, and one on the volume would be mapped whole.
			{"RackTables", "false"},
			{"WordMaps", "read"},
			// The opponent's rack is full, its tiles unknown: the bag is
			// what's left, as in the game the CGP comes from.
			{"FullRacks", "true"},
			{"WordMapMaxMB", envOr("MACONDO_WMP_MAX_MB", defaultWordMapMaxMB)},
			{"WordMapBudgetMB", envOr("MACONDO_ZIG_WMP_BUDGET_MB", defaultWordMapBudgetMB)},
		},
	})
	if err != nil {
		return err
	}
	logger.Info().Str("engine", e.Name).Dur("took", time.Since(start)).Msg("zig-engine-started")
	// A search keeps to its movetime within a second or so; one that
	// doesn't is stopped, then given up on, soon enough for the static
	// move to make the Lambda's deadline (lambdaReserve).
	e.StopGrace = zigStopGrace
	zigEngine = e
	return nil
}

// preloadZig starts the engine and loads the lexicons MACONDO_ZIG_PRELOAD
// lists (their word graphs, leaves and word maps), so that the first turns
// in them don't wait for their data.
func preloadZig(logger zerolog.Logger) {
	list := os.Getenv("MACONDO_ZIG_PRELOAD")
	if list == "" {
		return
	}
	if err := startZigEngine(logger); err != nil {
		if !errors.Is(err, errNoZigEngine) {
			logger.Err(err).Msg("zig-engine-start-failed")
		}
		return
	}
	deadline := time.Now().Add(preloadTimeout)
	for _, item := range strings.Split(list, ",") {
		if time.Now().After(deadline) {
			logger.Warn().Str("lexicon", item).Msg("zig-preload-out-of-time")
			return
		}
		lex, dist, _ := strings.Cut(strings.TrimSpace(item), ":")
		if lex == "" {
			continue
		}
		cgp := "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex " + lex
		if dist != "" {
			cgp += " -ld " + dist
		}
		start := time.Now()
		lines, err := zigEngine.SetPosition(cgp)
		logZigLines(logger, lines)
		if err != nil {
			logger.Err(err).Str("lexicon", lex).Msg("zig-preload-failed")
			var refused *siuengine.RefusedError
			if !errors.As(err, &refused) {
				zigEngine.Close()
				zigEngine = nil
				return
			}
			continue
		}
		logger.Info().Str("lexicon", lex).Dur("took", time.Since(start)).Msg("zig-preloaded")
	}
}

// logZigLines logs what the engine said: what it chose to do and its data
// (word maps read, skipped or given back) at info, the rest at debug.
func logZigLines(logger zerolog.Logger, lines []string) {
	for _, l := range lines {
		switch {
		case strings.HasPrefix(l, "info string mode "), strings.HasPrefix(l, "info string wordmap "),
			strings.HasPrefix(l, "info infer "), strings.HasPrefix(l, "info sim status "),
			strings.HasPrefix(l, "info peg status "), strings.HasPrefix(l, "info string error "):
			logger.Info().Str("line", l).Msg("zig-engine")
		default:
			logger.Debug().Str("line", l).Msg("zig-engine")
		}
	}
}

// zigMove is the Zig engine's move in the position cgpStr (g, parsed from
// it, with its board up to date) within limit.
func zigMove(logger zerolog.Logger, g *game.Game, cgpStr string, bt pb.BotRequest_BotCode, limit time.Duration) (*move.Move, error) {
	args, ok := zigGoArgs(bt)
	if !ok {
		return nil, fmt.Errorf("%w: %v", errBotType, bt)
	}
	if err := startZigEngine(logger); err != nil {
		return nil, err
	}
	ms := max(limit.Milliseconds(), 500)
	start := time.Now()
	best, lines, err := zigEngine.Search(cgpStr, fmt.Sprintf("%s movetime %d", args, ms), time.Duration(ms)*time.Millisecond)
	logZigLines(logger, lines)
	if err != nil {
		var refused *siuengine.RefusedError
		if !errors.As(err, &refused) {
			// Hung or gone: a new one next time.
			zigEngine.Close()
			zigEngine = nil
		}
		return nil, err
	}
	logger.Info().Str("best", best).Dur("took", time.Since(start)).Msg("zig-engine-move")
	m, err := siuengine.MoveFromSIU(g, best)
	if err != nil {
		return nil, err
	}
	zigPlayed++
	return m, nil
}

// zigStaticMove is the engine's best move by static equity in the position
// cgpStr (`go gen`), the bot's move when its search failed: quick, and on
// a new engine if the old one died.
func zigStaticMove(logger zerolog.Logger, g *game.Game, cgpStr string) (*move.Move, error) {
	if err := startZigEngine(logger); err != nil {
		return nil, err
	}
	best, lines, err := zigEngine.Search(cgpStr, "gen", staticMoveLimit)
	logZigLines(logger, lines)
	if err != nil {
		var refused *siuengine.RefusedError
		if !errors.As(err, &refused) {
			zigEngine.Close()
			zigEngine = nil
		}
		return nil, err
	}
	logger.Info().Str("best", best).Msg("zig-engine-static-move")
	return siuengine.MoveFromSIU(g, best)
}

// staticMoveLimit bounds the static move's search (it answers at once).
const staticMoveLimit = 10 * time.Second
