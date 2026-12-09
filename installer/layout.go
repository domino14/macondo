// Package installer installs and updates Macondo for one user, with no
// admin rights: the program (the app, the shell, the engine, the shipped
// scripts) in one place, the data (lexica, nets, the user's own files) in a
// per-user data directory. On macOS the program is one app bundle,
// Macondo.app, which holds the shell, the engine and the shipped files
// too. The shell and the app both use it.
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

	"github.com/domino14/macondo/internal/nowindow"
)

// The system the installer installs for: runtime.GOOS, but for tests.
var goos = runtime.GOOS

// Version is the running program's version, which the shell and the app
// set when they start: a release's shipped data is marked with it.
var Version string

// Layout is where Macondo lives for this user.
type Layout struct {
	// App holds the program: the binaries and the shipped files, or on
	// macOS the folder of the app bundle (Applications).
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
	if goos == "windows" {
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
// ~/.local/bin; on macOS Macondo.app in an Applications folder (see
// macApplications) and the data in ~/Library/Application
// Support/Macondo/data; on Windows %LOCALAPPDATA%\Programs\Macondo and
// %LOCALAPPDATA%\Macondo\data.
func DefaultLayout() (Layout, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return Layout{}, err
	}
	switch goos {
	case "darwin":
		base := filepath.Join(home, "Library", "Application Support", "Macondo")
		return Layout{App: macApplications(home, "/Applications"), Data: filepath.Join(base, "data")}, nil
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

// macApplications is the Applications folder Macondo.app is installed in
// on macOS: the one that has it (the user's own, ~/Applications, first),
// else the system's (system, /Applications) if the user can write there,
// as an admin can, else the user's.
func macApplications(home, system string) string {
	user := filepath.Join(home, "Applications")
	for _, dir := range []string{user, system} {
		if fi, err := os.Lstat(filepath.Join(dir, "Macondo.app")); err == nil && fi.IsDir() {
			return dir
		}
	}
	if writable(system) {
		return system
	}
	return user
}

// writable says whether a file can be made in dir.
func writable(dir string) bool {
	f, err := os.CreateTemp(dir, ".macondo-*")
	if err != nil {
		return false
	}
	f.Close()
	os.Remove(f.Name())
	return true
}

// Bin is the folder of the installed binaries: App, or on macOS the app
// bundle's Contents/MacOS.
func (l Layout) Bin() string {
	if goos == "darwin" {
		return filepath.Join(l.App, "Macondo.app", "Contents", "MacOS")
	}
	return l.App
}

// Shell is the installed shell.
func (l Layout) Shell() string {
	return filepath.Join(l.Bin(), Exe("macondo"))
}

// Installed says whether the layout has an installed shell.
func (l Layout) Installed() bool {
	_, err := os.Stat(l.Shell())
	return err == nil
}

// Runs says whether the running executable is the installed one.
func (l Layout) Runs() bool {
	exe, err := os.Executable()
	if err != nil {
		return false
	}
	exe, _ = filepath.EvalSymlinks(exe)
	bin, _ := filepath.EvalSymlinks(l.Bin())
	return bin != "" && filepath.Dir(exe) == bin
}

// InstalledVersion is the installed shell's version, as `macondo version`
// prints it (an older release prints it under its banner), or "" if it
// can't be told.
func (l Layout) InstalledVersion() string {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, l.Shell(), "version")
	nowindow.Hide(cmd)
	out, _ := cmd.Output()
	for _, line := range strings.Split(string(out), "\n") {
		if v := strings.TrimSpace(line); IsRelease(v) {
			return v
		}
	}
	return ""
}
