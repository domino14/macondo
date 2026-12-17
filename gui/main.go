//go:build !js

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
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/rs/zerolog/log"
	"github.com/wailsapp/wails/v3/pkg/application"
	"github.com/wailsapp/wails/v3/pkg/events"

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
	setDataPath(cfg)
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
	engine := &Engine{cfg: cfg}
	defer engine.close()
	games := &GameService{cfg: cfg, engine: engine, settingsPath: settingsFile()}
	if len(os.Args) > 1 {
		games.initial = os.Args[1]
	}
	// Started by the app it replaces (an update): that one quits first, or
	// this one would find it running and hand it over (single.go).
	installer.WaitReplaced(20 * time.Second)
	var win *application.WebviewWindow

	app := application.New(application.Options{
		Name:        "Macondo",
		Description: "Crossword game analysis",
		Icon:        icon,
		Services: []application.Service{
			application.NewService(games),
			application.NewService(newBotService(games)),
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
		ShouldQuit:     func() bool { return !games.holdQuit() },
		SingleInstance: singleInstance(games, &win),
	})
	setMenu(app)
	win = app.Window.NewWithOptions(application.WebviewWindowOptions{
		Title:            "Macondo",
		Width:            1400,
		Height:           900,
		BackgroundColour: application.NewRGB(26, 27, 30),
		URL:              "/",
	})
	// A file dropped on the app's icon, or opened with it from the Finder
	// (the plist's document types, build/darwin).
	app.Event.OnApplicationEvent(events.Common.ApplicationOpenedWithFile, func(e *application.ApplicationEvent) {
		if f := e.Context().Filename(); f != "" {
			games.Opened(f)
		}
	})
	// A game with changes not saved: ask first (quit.go).
	win.RegisterHook(events.Common.WindowClosing, func(e *application.WindowEvent) {
		if games.holdQuit() {
			e.Cancel()
		}
	})
	// A Ctrl+C in the terminal that started the app, or a kill: it quits
	// now, a game with changes not saved kept to reopen (quit.go). The
	// page can't ask: a Ctrl+C reaches WebKit's processes too. If quitting
	// hangs, the app exits.
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	go func() {
		sig := <-signals
		log.Info().Str("signal", sig.String()).Msg("quitting")
		games.quitKeeping()
		time.Sleep(10 * time.Second)
		log.Warn().Msg("the app didn't quit: exiting")
		engine.close()
		os.Exit(1)
	}()
	if err := app.Run(); err != nil {
		log.Fatal().Err(err).Msg("app")
	}
}

// setDataPath uses data-path (the config or MACONDO_DATA_PATH) when it
// names a folder that is there, else the per-user data directory, which
// gets a release's shipped data if it hasn't had it (an app run before it
// is installed, as from the macOS disk image).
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
			log.Warn().Err(err).Msg("could not copy the shipped data")
		}
	}
}
