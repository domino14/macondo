//go:build !server

package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
)

// installDesktopEntry gives the desktop the app's name and icon: Linux
// desktops find a window's by its application ID, in <ID>.desktop and an
// icon of that name, files beside the program rather than in it. A package
// or a Flatpak installs them; for a program run from where it was unpacked
// the app writes them under the user's data directory, pointing at itself,
// and rewrites them when they change (the program moved, a new icon).
func installDesktopEntry() error {
	if os.Getenv("FLATPAK_ID") != "" || GitVersion == "dev" {
		return nil // Flatpak installs its own; go run's binary is temporary
	}
	exe := os.Getenv("APPIMAGE") // an AppImage runs from a temporary mount
	if exe == "" {
		var err error
		if exe, err = os.Executable(); err != nil {
			return err
		}
		if exe, err = filepath.EvalSymlinks(exe); err != nil {
			return err
		}
	}
	home := dataHome()
	wrote, err := writeDesktopEntry(home, dataDirs(), exe)
	if err != nil {
		return err
	}
	// The desktop's caches of file types and of the apps that open them,
	// where the tools that make them are: without them it reads the files
	// in a while, at its next scan, or at the next login.
	if wrote.mime {
		refresh("update-mime-database", filepath.Join(home, "mime"))
	}
	if wrote.entry {
		refresh("update-desktop-database", filepath.Join(home, "applications"))
	}
	return nil
}

// refresh runs a desktop database's tool on dir, if it's installed.
func refresh(tool, dir string) {
	if path, err := exec.LookPath(tool); err == nil {
		_ = exec.Command(path, dir).Run()
	}
}

// dmabufKey is WebKitGTK's switch for its DMA-BUF renderer: any value but
// "0" turns it off, and with it the web view's hardware acceleration.
const dmabufKey = "WEBKIT_DISABLE_DMABUF_RENDERER"

// keepDMABufRenderer undoes Wails' workaround for WebKit's blank windows
// on NVIDIA's driver (webkit.org bug 262607, wails#4985), which sets
// WEBKIT_DISABLE_DMABUF_RENDERER=1 on any machine with the nvidia module
// loaded: it costs the board its GPU. A value the user set is kept, so
// WEBKIT_DISABLE_DMABUF_RENDERER=1 brings the workaround back where the
// window does come up blank. Wails sets it in its package's init, before
// main; the environment the program started with, in /proc, says whether
// the user did.
func keepDMABufRenderer() {
	start, err := os.ReadFile("/proc/self/environ")
	if err != nil || setIn(start, dmabufKey) {
		return
	}
	_ = os.Unsetenv(dmabufKey)
}

// setIn is whether an environment block (NUL-separated KEY=value entries,
// as /proc/<pid>/environ) sets key.
func setIn(environ []byte, key string) bool {
	for _, kv := range bytes.Split(environ, []byte{0}) {
		if k, _, ok := bytes.Cut(kv, []byte("=")); ok && string(k) == key {
			return true
		}
	}
	return false
}
