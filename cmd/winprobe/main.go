// Command winprobe is a one-off for the Windows data probe workflow (not
// to be merged): it chooses the data path as the app does on starting
// (gui/main.go's setDataPath, copied below), then starts the engine
// beside it, as the app does, and loads the English letter distribution
// both in Go and in the engine.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
	"github.com/domino14/macondo/siuengine"
)

func main() {
	wd, _ := os.Getwd()
	exe, _ := os.Executable()
	fmt.Printf("  cwd: %s\n  exe: %s\n", wd, exe)
	cfg := &config.Config{}
	if err := cfg.Load(); err != nil {
		fmt.Println("  FAIL config:", err)
		os.Exit(1)
	}
	installer.Version = "v0.99.0"
	setDataPath(cfg)
	dp := cfg.GetString(config.ConfigDataPath)
	fmt.Printf("  data-path: %s\n", dp)

	failed := false
	if _, err := tilemapping.NamedLetterDistribution(cfg.WGLConfig(), "english"); err != nil {
		fmt.Println("  FAIL go side:", err)
		failed = true
	} else {
		fmt.Println("  ok   go side loads english")
	}

	path := cfg.ZigEnginePath()
	if path == "" {
		fmt.Println("  FAIL no engine beside the program")
		os.Exit(1)
	}
	eng, err := siuengine.Start(path, siuengine.Options{DataPath: dp})
	if err != nil {
		fmt.Println("  FAIL starting the engine:", err)
		os.Exit(1)
	}
	defer eng.Close()
	lines, err := eng.Command("load dist english")
	if err != nil {
		fmt.Println("  FAIL engine:", err)
		failed = true
	} else if s := strings.Join(lines, " | "); strings.Contains(s, "error") {
		fmt.Println("  FAIL engine:", s)
		failed = true
	} else {
		fmt.Println("  ok   engine loads english")
	}
	if failed {
		os.Exit(1)
	}
}

// Copied from gui/main.go.
func setDataPath(cfg *config.Config) {
	if p := cfg.GetString(config.ConfigDataPath); p != "" {
		if fi, err := os.Stat(p); err == nil && fi.IsDir() {
			return
		}
	}
	l, err := installer.DefaultLayout()
	if err != nil || os.MkdirAll(l.Data, 0o755) != nil {
		return
	}
	cfg.Set(config.ConfigDataPath, l.Data)
	if exe, err := os.Executable(); err == nil {
		if p, err := filepath.EvalSymlinks(exe); err == nil {
			exe = p
		}
		if _, err := installer.SyncData(installer.ReleaseDir(exe), l); err != nil {
			fmt.Println("  could not copy the shipped data:", err)
		}
	}
}
