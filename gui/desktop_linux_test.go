//go:build !server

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

	is.NoErr(writeDesktopEntry(home, []string{system}, "/opt/macondo/macondo-gui"))
	b, err := os.ReadFile(entry)
	is.NoErr(err)
	is.True(strings.Contains(string(b), "\nExec=/opt/macondo/macondo-gui %f\n"))
	is.True(strings.Contains(string(b), "\nIcon="+ApplicationID+"\n"))
	is.True(strings.HasSuffix(string(b), selfInstalled+"\n"))
	svg, err := os.ReadFile(icon)
	is.NoErr(err)
	is.Equal(svg, iconSVG)

	// The program moved: the entry follows it.
	is.NoErr(writeDesktopEntry(home, []string{system}, "/home/me/My Apps/macondo-gui"))
	b, _ = os.ReadFile(entry)
	is.True(strings.Contains(string(b), `Exec="/home/me/My Apps/macondo-gui" %f`))

	// An entry the user wrote is theirs.
	is.NoErr(os.WriteFile(entry, []byte("[Desktop Entry]\nExec=mine\n"), 0o644))
	is.NoErr(writeDesktopEntry(home, []string{system}, "/opt/macondo/macondo-gui"))
	b, _ = os.ReadFile(entry)
	is.Equal(string(b), "[Desktop Entry]\nExec=mine\n")

	// A package's entry: nothing is written for the user.
	home2 := t.TempDir()
	is.NoErr(os.MkdirAll(filepath.Join(system, "applications"), 0o755))
	is.NoErr(os.WriteFile(filepath.Join(system, "applications", ApplicationID+".desktop"), nil, 0o644))
	is.NoErr(writeDesktopEntry(home2, []string{system}, "/opt/macondo/macondo-gui"))
	_, err = os.Stat(filepath.Join(home2, "applications"))
	is.True(os.IsNotExist(err))
}

func TestExecQuote(t *testing.T) {
	is := is.New(t)
	is.Equal(execQuote("/usr/bin/macondo-gui"), "/usr/bin/macondo-gui")
	is.Equal(execQuote("/a b/macondo-gui"), `"/a b/macondo-gui"`)
	is.Equal(execQuote(`/a$b/x`), `"/a\\$b/x"`)
	is.Equal(execQuote(`/a"b/x`), `"/a\\"b/x"`)
}

// Whether the environment the program started with sets the DMA-BUF
// switch: only an entry of that very name does.
func TestSetIn(t *testing.T) {
	is := is.New(t)
	env := []byte("HOME=/home/a\x00WEBKIT_DISABLE_DMABUF_RENDERER=1\x00PATH=/bin\x00")
	is.True(setIn(env, dmabufKey))
	is.True(setIn([]byte("WEBKIT_DISABLE_DMABUF_RENDERER=\x00"), dmabufKey)) // set, if empty
	is.True(!setIn([]byte("HOME=/home/a\x00XWEBKIT_DISABLE_DMABUF_RENDERER=1\x00"), dmabufKey))
	is.True(!setIn([]byte("A=WEBKIT_DISABLE_DMABUF_RENDERER=1\x00"), dmabufKey))
	is.True(!setIn(nil, dmabufKey))
}
