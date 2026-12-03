// Package installer installs and updates Macondo for one user, with no
// admin rights: the program (the shell, the engine, the shipped scripts) in
// one per-user place, the data (lexica, nets, the user's own files) in a
// per-user data directory. The shell and the GUI both use it.
package installer

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// Layout is where Macondo lives for this user.
type Layout struct {
	// App holds the binaries and the shipped files.
	App string
	// Data is the data directory (the default data-path).
	Data string
	// Link is a link to the shell on the user's PATH ("" where there is
	// none: macOS, Windows).
	Link string
}

// The program's files in a release, besides the data.
var programDirs = []string{"scripts"}

// Folders older releases installed beside the program that are no longer
// shipped: removed on installing.
var retiredDirs = []string{"explainer"}

// Exe is a program's file name on this system.
func Exe(name string) string {
	if runtime.GOOS == "windows" {
		return name + ".exe"
	}
	return name
}

// Binaries are the executables a release ships.
func Binaries() []string {
	return []string{Exe("macondo"), Exe("macondo-zig")}
}

// DefaultLayout is the layout for this system: on Linux
// ~/.local/share/macondo/{app,data} ($XDG_DATA_HOME if set) with a link in
// ~/.local/bin; on macOS ~/Library/Application Support/Macondo/{app,data};
// on Windows %LOCALAPPDATA%\Programs\Macondo and %LOCALAPPDATA%\Macondo\data.
func DefaultLayout() (Layout, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return Layout{}, err
	}
	switch runtime.GOOS {
	case "darwin":
		base := filepath.Join(home, "Library", "Application Support", "Macondo")
		return Layout{App: filepath.Join(base, "app"), Data: filepath.Join(base, "data")}, nil
	case "windows":
		local := os.Getenv("LOCALAPPDATA")
		if local == "" {
			return Layout{}, errors.New("LOCALAPPDATA is not set")
		}
		return Layout{
			App:  filepath.Join(local, "Programs", "Macondo"),
			Data: filepath.Join(local, "Macondo", "data"),
		}, nil
	default:
		share := os.Getenv("XDG_DATA_HOME")
		if share == "" {
			share = filepath.Join(home, ".local", "share")
		}
		base := filepath.Join(share, "macondo")
		return Layout{
			App:  filepath.Join(base, "app"),
			Data: filepath.Join(base, "data"),
			Link: filepath.Join(home, ".local", "bin", "macondo"),
		}, nil
	}
}

// Installed says whether the layout has an installed shell.
func (l Layout) Installed() bool {
	_, err := os.Stat(filepath.Join(l.App, Exe("macondo")))
	return err == nil
}

// Runs says whether the running executable is the installed one.
func (l Layout) Runs() bool {
	exe, err := os.Executable()
	if err != nil {
		return false
	}
	exe, _ = filepath.EvalSymlinks(exe)
	app, _ := filepath.EvalSymlinks(l.App)
	return app != "" && filepath.Dir(exe) == app
}

// InstalledVersion is the installed shell's version, as `macondo version`
// prints it (an older release prints it under its banner), or "" if it
// can't be told.
func (l Layout) InstalledVersion() string {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, _ := exec.CommandContext(ctx, filepath.Join(l.App, Exe("macondo")), "version").Output()
	for _, line := range strings.Split(string(out), "\n") {
		if v := strings.TrimSpace(line); IsRelease(v) {
			return v
		}
	}
	return ""
}
