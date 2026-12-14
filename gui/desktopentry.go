//go:build !js

package main

import (
	"bytes"
	_ "embed"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// The desktop entry a Linux desktop finds the app by (desktop_linux.go),
// with the file types it opens; here, of every desktop build, to be
// tested anywhere.

//go:embed build/linux/io.github.domino14.macondo.desktop
var desktopTemplate string

//go:embed build/linux/io.github.domino14.macondo.xml
var mimeTypes []byte

//go:embed build/appicon.svg
var iconSVG []byte

// selfInstalled marks the desktop entries the app writes itself, which it
// may then rewrite. An entry without it (a package's, or one the user
// wrote) is left alone.
const selfInstalled = "X-Macondo-Self-Installed=true"

// wroteEntry says which of the desktop's files writeDesktopEntry changed:
// the entry, and the file types (whose caches then want refreshing).
type wroteEntry struct{ entry, mime bool }

// writeDesktopEntry writes, under home (the user's data directory), the
// app's desktop entry, pointing at exe, its icon, and the types of the
// files it opens (GCG and CGP: shared-mime-info's package). Nothing, if a
// package installed the entry (under one of system), or the user wrote
// their own.
func writeDesktopEntry(home string, system []string, exe string) (wroteEntry, error) {
	var w wroteEntry
	if home == "" {
		return w, errors.New("no home directory")
	}
	name := ApplicationID + ".desktop"
	for _, dir := range system {
		if _, err := os.Stat(filepath.Join(dir, "applications", name)); err == nil {
			return w, nil // installed by a package
		}
	}
	entry := filepath.Join(home, "applications", name)
	if old, err := os.ReadFile(entry); err == nil && !bytes.Contains(old, []byte(selfInstalled)) {
		return w, nil
	}
	body := strings.Replace(desktopTemplate, "@EXEC@", execQuote(exe), 1)
	body = strings.TrimRight(body, "\n") + "\n" + selfInstalled + "\n"
	if _, err := writeIfChanged(filepath.Join(home, "icons", "hicolor", "scalable", "apps", ApplicationID+".svg"), iconSVG); err != nil {
		return w, err
	}
	var err error
	if w.mime, err = writeIfChanged(filepath.Join(home, "mime", "packages", ApplicationID+".xml"), mimeTypes); err != nil {
		return w, err
	}
	w.entry, err = writeIfChanged(entry, []byte(body))
	return w, err
}

// writeIfChanged writes data to path, unless it holds it already; true if
// it wrote.
func writeIfChanged(path string, data []byte) (bool, error) {
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, data) {
		return false, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return false, err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return false, err
	}
	return true, os.Rename(tmp, path)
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
