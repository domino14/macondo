package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// sharedEngine is the engine session for the tests' feature vectors (the
// engine at MACONDO_ZIG_ENGINE, else zigcore's build); nil without one.
var sharedEngine *siuengine.Engine

func TestMain(m *testing.M) {
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		path, _ = filepath.Abs(filepath.Join("..", "..", "zigcore", "zig-out", "bin", "macondo-zig"))
	}
	if _, err := os.Stat(path); err == nil {
		cfg := config.DefaultConfig()
		cfg.Set(config.ConfigZigEngine, path)
		sharedEngine, err = startFeatureEngine(cfg)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	code := m.Run()
	if sharedEngine != nil {
		sharedEngine.Close()
	}
	os.Exit(code)
}

// testEngine is the tests' engine session; the test skips without one.
func testEngine(t *testing.T) *siuengine.Engine {
	t.Helper()
	if sharedEngine == nil {
		t.Skip("no engine: build zigcore or set MACONDO_ZIG_ENGINE")
	}
	return sharedEngine
}
