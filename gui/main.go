// Macondo's desktop app: games and their analysis on the board, the
// searches the engine's (macondo-zig, over SIU).
//
//	macondo-gui [game]
//
// opens the game given: a GCG file, a Woogles game's or annotated game's
// URL, woog:<id>, xt:<id> or any URL of a GCG.
package main

import (
	"embed"
	"os"
	"path/filepath"

	"github.com/rs/zerolog/log"
	"github.com/wailsapp/wails/v3/pkg/application"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
)

//go:embed all:frontend/dist
var assets embed.FS

//go:embed build/appicon.png
var icon []byte

// ApplicationID names the app to the desktop. On Linux its windows carry
// it, and the desktop finds the app's name and icon by it, in
// <ApplicationID>.desktop (see installDesktopEntry).
const ApplicationID = "io.github.domino14.macondo"

// GitVersion is set at build time.
var GitVersion = "dev"

func main() {
	cfg := &config.Config{}
	if err := cfg.Load(); err != nil {
		log.Fatal().Err(err).Msg("config")
	}
	installer.Version = GitVersion
	exe, err := os.Executable()
	if err == nil {
		if p, err := filepath.EvalSymlinks(exe); err == nil {
			exe = p
		}
	}
	dataProblem := setDataPath(cfg, exe, installer.DefaultLayout)
	if l, err := installer.DefaultLayout(); err == nil {
		installer.CleanOld(l)
	}
	// A release run from where it was unpacked, with this version or a
	// newer one installed: the installed app runs instead.
	if handOver() {
		return
	}
	keepDMABufRenderer()
	if err := installDesktopEntry(); err != nil {
		log.Warn().Err(err).Msg("could not add the app to the desktop's menus")
	}
	engine := &Engine{cfg: cfg, dataProblem: dataProblem}
	defer engine.close()
	games := &GameService{cfg: cfg, engine: engine, settingsPath: settingsFile()}
	if len(os.Args) > 1 {
		games.initial = os.Args[1]
	}

	app := application.New(application.Options{
		Name:        "Macondo",
		Description: "Crossword game analysis",
		Icon:        icon,
		Services: []application.Service{
			application.NewService(games),
		},
		Assets: application.AssetOptions{
			Handler: application.AssetFileServerFS(assets),
		},
		Linux: application.LinuxOptions{
			ApplicationID: ApplicationID,
		},
		Mac: application.MacOptions{
			ApplicationShouldTerminateAfterLastWindowClosed: true,
		},
	})
	app.Window.NewWithOptions(application.WebviewWindowOptions{
		Title:            "Macondo",
		Width:            1400,
		Height:           900,
		BackgroundColour: application.NewRGB(26, 27, 30),
		URL:              "/",
	})
	if err := app.Run(); err != nil {
		log.Fatal().Err(err).Msg("app")
	}
}
