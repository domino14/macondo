//go:build !js

package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"
)

func TestWriteDesktopEntry(t *testing.T) {
	is := is.New(t)
	home, system := t.TempDir(), t.TempDir()
	entry := filepath.Join(home, "applications", ApplicationID+".desktop")
	icon := filepath.Join(home, "icons", "hicolor", "scalable", "apps", ApplicationID+".svg")

	mime := filepath.Join(home, "mime", "packages", ApplicationID+".xml")

	w, err := writeDesktopEntry(home, []string{system}, "/opt/macondo/macondo-gui")
	is.NoErr(err)
	is.Equal(w, wroteEntry{entry: true, mime: true})
	b, err := os.ReadFile(entry)
	is.NoErr(err)
	is.True(strings.Contains(string(b), "\nExec=/opt/macondo/macondo-gui %f\n"))
	// The files it opens: their types, and the types themselves.
	is.True(strings.Contains(string(b), "\nMimeType=text/x-gcg;text/x-cgp;\n"))
	types, err := os.ReadFile(mime)
	is.NoErr(err)
	is.True(strings.Contains(string(types), `<glob pattern="*.gcg"/>`))
	is.True(strings.Contains(string(types), `<glob pattern="*.cgp"/>`))
	is.True(strings.Contains(string(b), "\nIcon="+ApplicationID+"\n"))
	is.True(strings.HasSuffix(string(b), selfInstalled+"\n"))
	svg, err := os.ReadFile(icon)
	is.NoErr(err)
	is.Equal(svg, iconSVG)

	// Again, nothing changed: nothing written (the desktop's caches left
	// alone).
	w, err = writeDesktopEntry(home, []string{system}, "/opt/macondo/macondo-gui")
	is.NoErr(err)
	is.Equal(w, wroteEntry{})

	// The program moved: the entry follows it, the types stay.
	w, err = writeDesktopEntry(home, []string{system}, "/home/me/My Apps/macondo-gui")
	is.NoErr(err)
	is.Equal(w, wroteEntry{entry: true})
	b, _ = os.ReadFile(entry)
	is.True(strings.Contains(string(b), `Exec="/home/me/My Apps/macondo-gui" %f`))

	// An entry the user wrote is theirs.
	is.NoErr(os.WriteFile(entry, []byte("[Desktop Entry]\nExec=mine\n"), 0o644))
	_, err = writeDesktopEntry(home, []string{system}, "/opt/macondo/macondo-gui")
	is.NoErr(err)
	b, _ = os.ReadFile(entry)
	is.Equal(string(b), "[Desktop Entry]\nExec=mine\n")

	// A package's entry: nothing is written for the user.
	home2 := t.TempDir()
	is.NoErr(os.MkdirAll(filepath.Join(system, "applications"), 0o755))
	is.NoErr(os.WriteFile(filepath.Join(system, "applications", ApplicationID+".desktop"), nil, 0o644))
	_, err = writeDesktopEntry(home2, []string{system}, "/opt/macondo/macondo-gui")
	is.NoErr(err)
	_, err = os.Stat(filepath.Join(home2, "applications"))
	is.True(os.IsNotExist(err))
	_, err = os.Stat(filepath.Join(home2, "mime"))
	is.True(os.IsNotExist(err))
}

func TestExecQuote(t *testing.T) {
	is := is.New(t)
	is.Equal(execQuote("/usr/bin/macondo-gui"), "/usr/bin/macondo-gui")
	is.Equal(execQuote("/a b/macondo-gui"), `"/a b/macondo-gui"`)
	is.Equal(execQuote(`/a$b/x`), `"/a\\$b/x"`)
	is.Equal(execQuote(`/a"b/x`), `"/a\\"b/x"`)
}
