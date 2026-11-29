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
// Lambda when MACONDO_ZIG_ENGINE names its binary. It runs as a child process
// kept between invocations of a warm Lambda; MACONDO_ZIG_HASH_MB sizes its
// endgame table.

// errNoZigEngine: the Zig engine doesn't play this turn (none configured, or
// a bot type it doesn't play).
var errNoZigEngine = errors.New("no zig engine for this bot")

var zigEngine *siuengine.Engine

// zigPlayed counts the moves the engine has chosen.
var zigPlayed int

// zigGoArgs is the search the engine makes for a bot type.
func zigGoArgs(bt pb.BotRequest_BotCode) (string, bool) {
	switch bt {
	case pb.BotRequest_SIMMING_INFER_BOT:
		return "auto", true
	case pb.BotRequest_SIMMING_BOT:
		return "auto inferbudget 0", true
	}
	return "", false
}

// zigMove is the Zig engine's move in the position cgpStr (g, parsed from
// it, with its board up to date) within limit.
func zigMove(logger zerolog.Logger, g *game.Game, cgpStr string, bt pb.BotRequest_BotCode, limit time.Duration) (*move.Move, error) {
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	args, ok := zigGoArgs(bt)
	if path == "" || !ok {
		return nil, errNoZigEngine
	}
	if zigEngine == nil {
		hashMB, _ := strconv.Atoi(os.Getenv("MACONDO_ZIG_HASH_MB"))
		start := time.Now()
		e, err := siuengine.Start(path, siuengine.Options{
			DataPath:      cfg.GetString(config.ConfigDataPath),
			KWGPathPrefix: cfg.GetString(config.ConfigKWGPathPrefix),
			Threads:       runtime.NumCPU(),
			HashMB:        hashMB,
		})
		if err != nil {
			return nil, err
		}
		logger.Info().Str("engine", e.Name).Dur("took", time.Since(start)).Msg("zig-engine-started")
		zigEngine = e
	}
	ms := max(limit.Milliseconds(), 500)
	start := time.Now()
	best, lines, err := zigEngine.Search(cgpStr, fmt.Sprintf("%s movetime %d", args, ms), time.Duration(ms)*time.Millisecond)
	for _, l := range lines {
		switch {
		case strings.HasPrefix(l, "info string mode "), strings.HasPrefix(l, "info infer "),
			strings.HasPrefix(l, "info sim status "), strings.HasPrefix(l, "info string error "):
			logger.Info().Str("line", l).Msg("zig-engine")
		default:
			logger.Debug().Str("line", l).Msg("zig-engine")
		}
	}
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
