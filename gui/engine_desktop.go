//go:build !js

package main

import (
	"errors"
	"fmt"
	"runtime"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// engineOptions are options the app sets on its engine besides its own.
var engineOptions [][2]string

func engineThreads() int { return runtime.NumCPU() }

// launchEngine starts macondo-zig, found where the config says.
func launchEngine(cfg *config.Config, opts siuengine.Options) (*siuengine.Engine, string, error) {
	path := cfg.ZigEnginePath()
	if path == "" {
		return nil, "", errors.New("no engine: put macondo-zig beside the app (make macondo_zig builds it into bin/), or name it with the zig-engine setting (setconfig zig-engine <path> in the shell, or MACONDO_ZIG_ENGINE)")
	}
	log.Info().Str("path", path).Int("table-mb", opts.HashMB).Msg("Starting macondo-zig engine")
	eng, err := siuengine.Start(path, opts)
	if err != nil {
		return nil, "", fmt.Errorf("starting the engine (%s): %w", path, err)
	}
	return eng, path, nil
}
