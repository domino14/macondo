package main

import (
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// Engine is the app's one engine process, started when it is first needed.
type Engine struct {
	cfg *config.Config

	mu  sync.Mutex
	eng *siuengine.Engine
}

func (e *Engine) get() (*siuengine.Engine, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.eng != nil {
		return e.eng, nil
	}
	path := e.cfg.ZigEnginePath()
	if path == "" {
		return nil, errors.New("no engine: put macondo-zig beside the app (make macondo_zig builds it into bin/), or name it with the zig-engine setting (setconfig zig-engine <path> in the shell, or MACONDO_ZIG_ENGINE)")
	}
	hashMB, _ := e.cfg.EndgameHashMB()
	log.Info().Str("path", path).Msg("Starting macondo-zig engine")
	eng, err := siuengine.Start(path, siuengine.Options{
		DataPath:      e.cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: e.cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       runtime.NumCPU(),
		HashMB:        hashMB,
		Other:         [][2]string{{"FullRacks", "true"}},
	})
	if err != nil {
		return nil, fmt.Errorf("starting the engine (%s): %w", path, err)
	}
	e.eng = eng
	return eng, nil
}

func (e *Engine) close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.eng != nil {
		e.eng.Close()
		e.eng = nil
	}
}
