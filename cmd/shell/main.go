package main

import (
	_ "embed"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"strings"
	"syscall"
	"time"

	"github.com/rs/zerolog"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
	"github.com/domino14/macondo/shell"
)

var (
	GitVersion string
)

const (
	GracefulShutdownTimeout = 20 * time.Second
)

//go:embed macondo.txt
var macondobanner string

func main() {

	// Determine the directory of the executable. We will use this
	// directory to find the data files if an absolute path is not
	// provided for these!
	ex, err := os.Executable()
	if err != nil {
		panic(err)
	}
	if p, err := filepath.EvalSymlinks(ex); err == nil {
		ex = p
	}
	exPath := filepath.Dir(ex)
	// The release the shell is from: its folder, or on macOS the folder of
	// the app bundle it is in.
	release := installer.ReleaseDir(ex)
	installer.Version = GitVersion
	if len(os.Args) > 1 && os.Args[1] == "install" {
		os.Exit(install(release, os.Args[2:]))
	}
	if len(os.Args) == 2 && os.Args[1] == "version" {
		fmt.Println(GitVersion)
		return
	}
	fmt.Printf("%s%d\n", macondobanner, time.Now().Year())
	fmt.Println(GitVersion)
	// Questions only for someone at a terminal with the interactive shell.
	var ask func(string) string
	if len(os.Args) == 1 {
		ask = terminalAsk()
	}
	if layout, err := installer.DefaultLayout(); err == nil {
		installer.CleanOld(layout)
		// A release run from where it was unpacked (a double-click in the
		// download folder): install it, or start the installed copy.
		if shell := offerInstall(release, GitVersion, layout, layout.InstalledVersion, ask, os.Stdout); shell != "" {
			if err := installer.Restart(shell); err != nil {
				fmt.Fprintf(os.Stderr, "Could not start %s: %v\n", shell, err)
			}
		}
	}

	log.Info().Msgf("executable path: %v", exPath)

	cfg := &config.Config{}
	args := os.Args[1:]
	cfg.Load()
	log.Info().Msgf("Loaded config: %v", cfg.SanitizedSettings())
	if layout, err := installer.DefaultLayout(); err == nil {
		setDataPath(cfg, exPath, layout, ask, cfg.Write, os.Stdout)
		if cfg.GetString(config.ConfigDataPath) == layout.Data {
			// A release run before it is installed has its shipped data.
			if _, err := installer.SyncData(release, layout); err != nil {
				log.Warn().Err(err).Msg("could not copy the shipped data")
			}
		}
	} else {
		cfg.AdjustRelativePaths(exPath)
	}

	output := zerolog.ConsoleWriter{Out: os.Stderr, TimeFormat: time.RFC3339}
	output.FormatLevel = func(i interface{}) string {
		return strings.ToUpper(fmt.Sprintf("| %-6s|", i))
	}
	output.FormatMessage = func(i interface{}) string {
		return fmt.Sprintf("%s", i)
	}
	output.FormatFieldName = func(i interface{}) string {
		return fmt.Sprintf("%s:", i)
	}

	var logger zerolog.Logger
	if cfg.GetBool("debug") {
		zerolog.SetGlobalLevel(zerolog.DebugLevel)
		logger = zerolog.New(output).Level(zerolog.DebugLevel).With().Timestamp().Logger()
	} else {
		zerolog.SetGlobalLevel(zerolog.InfoLevel)
		logger = zerolog.New(output).Level(zerolog.InfoLevel).With().Timestamp().Logger()
	}
	zerolog.DefaultContextLogger = &logger
	log.Logger = logger
	logger.Debug().Msg("Debug logging is on")

	if cfg.GetString("cpu-profile") != "" {
		f, err := os.Create(cfg.GetString("cpu-profile"))
		if err != nil {
			panic("could not create CPU profile: " + err.Error())
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			panic("could not start CPU profile: " + err.Error())
		}
		defer pprof.StopCPUProfile()
	}

	idleConnsClosed := make(chan struct{})
	sig := make(chan os.Signal, 1)
	go func() {
		signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
		<-sig
		// We received an interrupt signal, shut down.
		log.Info().Msg("got quit signal...")
		close(idleConnsClosed)
	}()

	// The autoplay logs' summaries over HTTP, only when MACONDO_SERVE names
	// an address (e.g. :8180), and only the logs under this directory.
	if serveAddr := os.Getenv("MACONDO_SERVE"); serveAddr != "" {
		go func() {
			wd, err := os.Getwd()
			if err == nil {
				err = automatic.StartServer(serveAddr, wd)
			}
			if err != nil {
				log.Error().Err(err).Msg("analyze server failed")
			}
		}()
	}

	argsLineTrimmed := shell.CommandLine(args)

	sc := shell.NewShellController(cfg, exPath, GitVersion)
	var cmdErr error
	if argsLineTrimmed == "" {
		go sc.Loop(sig)
	} else {
		cmdErr = sc.Execute(sig, argsLineTrimmed)
		sig <- syscall.SIGINT
	}

	log.Info().Msg("started loop")

	<-idleConnsClosed

	if cfg.GetString("mem-profile") != "" {
		f, err := os.Create(cfg.GetString("mem-profile"))
		if err != nil {
			panic("could not create memory profile: " + err.Error())
		}
		defer f.Close() // error handling omitted for example
		memstats := &runtime.MemStats{}
		runtime.ReadMemStats(memstats)
		log.Info().Interface("memstats", memstats).Msg("memory-stats")

		// runtime.GC()    // get up-to-date statistics
		if err := pprof.WriteHeapProfile(f); err != nil {
			panic("could not write memory profile: " + err.Error())
		}
		log.Info().Msg("wrote memory profile")
	}

	sc.Cleanup()
	log.Info().Msg("server gracefully shutting down")
	if cmdErr != nil {
		// A failed command-line command (a script's autoplay, say) must
		// not look like success.
		os.Exit(1)
	}
}

// install is `macondo install [--replace]`: this release (the folder the
// shell runs from, or on macOS the app bundle's) installed for the user.
func install(src string, args []string) int {
	replace := false
	for _, a := range args {
		switch a {
		case "--replace", "-replace":
			replace = true
		default:
			fmt.Fprintf(os.Stderr, "usage: macondo install [--replace]\n")
			return 2
		}
	}
	layout, err := installer.DefaultLayout()
	if err == nil {
		err = installer.Install(src, layout, replace, os.Stdout)
	}
	if errors.Is(err, installer.ErrInstalled) {
		fmt.Fprintf(os.Stderr, "Macondo is already installed in %s: update it from the shell (`update install`), or run `macondo install --replace`.\n", layout.App)
		return 1
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "install failed: %v\n", err)
		return 1
	}
	return 0
}
