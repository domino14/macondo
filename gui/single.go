//go:build !js

package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/wailsapp/wails/v3/pkg/application"
)

// On Windows and Linux the app runs as one instance: a file opened with it
// (double-clicked, Open with, dropped on the program) while it runs goes to
// the window open, as macOS does on its own; a second app would start its
// own engine beside the first's. On Linux the lock is the session bus's:
// without one (some desktops and sandboxes) each start is its own app, as
// before, rather than none (Wails gives up on a lock it can't take).

// singleInstance is the app's single-instance options; nil (each start
// its own app) on macOS, or where the lock can't be had. win is the app's
// window, once made.
func singleInstance(games *GameService, win **application.WebviewWindow) *application.SingleInstanceOptions {
	if runtime.GOOS == "darwin" || !lockable() {
		return nil
	}
	return &application.SingleInstanceOptions{
		UniqueID: ApplicationID,
		OnSecondInstanceLaunch: func(d application.SecondInstanceData) {
			if f := givenFile(d.Args, d.WorkingDir); f != "" {
				games.Opened(f)
			}
			if w := *win; w != nil {
				w.UnMinimise()
				w.Show()
				w.Focus()
			}
		},
	}
}

// givenFile is the game a second start of the app was given (its command
// line's argument, as the first start's): a file's path made absolute,
// from the directory it started in; any other source (a URL, woog:<id>) as
// it is; "" for none.
func givenFile(args []string, dir string) string {
	if len(args) < 2 {
		return ""
	}
	f := strings.TrimSpace(args[1])
	if f == "" || filepath.IsAbs(f) || dir == "" {
		return f
	}
	if p := filepath.Join(dir, f); fileExists(p) {
		return p
	}
	return f
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}
