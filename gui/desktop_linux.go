//go:build !server

package main

import (
	"bytes"
	_ "embed"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

//go:embed build/linux/io.github.domino14.macondo.desktop
var desktopTemplate string

//go:embed build/appicon.svg
var iconSVG []byte

// selfInstalled marks the desktop entries the app writes itself, which it
// may then rewrite. An entry without it (a package's, or one the user
// wrote) is left alone.
const selfInstalled = "X-Macondo-Self-Installed=true"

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
	return writeDesktopEntry(dataHome(), dataDirs(), exe)
}

func writeDesktopEntry(home string, system []string, exe string) error {
	if home == "" {
		return errors.New("no home directory")
	}
	name := ApplicationID + ".desktop"
	for _, dir := range system {
		if _, err := os.Stat(filepath.Join(dir, "applications", name)); err == nil {
			return nil // installed by a package
		}
	}
	entry := filepath.Join(home, "applications", name)
	if old, err := os.ReadFile(entry); err == nil && !bytes.Contains(old, []byte(selfInstalled)) {
		return nil
	}
	body := strings.Replace(desktopTemplate, "@EXEC@", execQuote(exe), 1)
	body = strings.TrimRight(body, "\n") + "\n" + selfInstalled + "\n"
	if err := writeIfChanged(filepath.Join(home, "icons", "hicolor", "scalable", "apps", ApplicationID+".svg"), iconSVG); err != nil {
		return err
	}
	return writeIfChanged(entry, []byte(body))
}

func writeIfChanged(path string, data []byte) error {
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, data) {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// execQuote quotes a path for a desktop entry's Exec key, as the Desktop
// Entry Specification asks of arguments with spaces or special characters.
func execQuote(path string) string {
	if !strings.ContainsAny(path, " \t\n\"'\\><~|&;$*?#()`") {
		return path
	}
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "`", "\\`", `$`, `\$`)
	// The key's value is itself unescaped once, so each backslash doubles.
	return strings.ReplaceAll(`"`+r.Replace(path)+`"`, `\`, `\\`)
}

func dataHome() string {
	if d := os.Getenv("XDG_DATA_HOME"); d != "" {
		return d
	}
	if h, err := os.UserHomeDir(); err == nil {
		return filepath.Join(h, ".local", "share")
	}
	return ""
}

func dataDirs() []string {
	if d := os.Getenv("XDG_DATA_DIRS"); d != "" {
		return filepath.SplitList(d)
	}
	return []string{"/usr/local/share", "/usr/share"}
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
