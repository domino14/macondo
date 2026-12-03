package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/domino14/macondo/installer"
)

// unpacked is a release unpacked in a folder, as a download is.
func unpacked(t *testing.T, v string) string {
	t.Helper()
	dir := t.TempDir()
	for p, body := range map[string]string{
		installer.Exe("macondo"):           "shell " + v,
		installer.Exe("macondo-zig"):       "engine " + v,
		"data/letterdistributions/english": "english",
	} {
		full := filepath.Join(dir, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestOfferInstall(t *testing.T) {
	layout := func(t *testing.T) installer.Layout {
		base := t.TempDir()
		return installer.Layout{App: filepath.Join(base, "app"), Data: filepath.Join(base, "data")}
	}
	asked := 0
	answer := func(a string) func(string) string {
		return func(string) string { asked++; return a }
	}
	version := func(v string) func() string { return func() string { return v } }
	shellIn := func(l installer.Layout) string { return filepath.Join(l.App, installer.Exe("macondo")) }
	read := func(p string) string { b, _ := os.ReadFile(p); return string(b) }

	t.Run("a development build is never installed", func(t *testing.T) {
		l := layout(t)
		var out bytes.Buffer
		if got := offerInstall(unpacked(t, "x"), "v0.15.0-3-gabcdef0", l, version(""), answer("y"), &out); got != "" || l.Installed() {
			t.Errorf("installed a dev build: %q", got)
		}
	})
	t.Run("a build in a git checkout at a release's tag is never installed", func(t *testing.T) {
		checkout := unpacked(t, "x")
		if err := os.Mkdir(filepath.Join(checkout, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		bin := filepath.Join(checkout, "bin")
		if err := os.Mkdir(bin, 0o755); err != nil {
			t.Fatal(err)
		}
		for _, dir := range []string{checkout, bin} {
			l := layout(t)
			var out bytes.Buffer
			asked = 0
			if got := offerInstall(dir, "v0.15.0-rc.3", l, version("v0.15.0-rc.2"), answer("y"), &out); got != "" || l.Installed() || asked != 0 || out.Len() != 0 {
				t.Errorf("%s: offered to install a checkout's build: %q %q", dir, got, out.String())
			}
		}
	})
	t.Run("with no one at a terminal, only the hint", func(t *testing.T) {
		l := layout(t)
		var out bytes.Buffer
		got := offerInstall(unpacked(t, "1"), "v0.15.0", l, version(""), nil, &out)
		if got != "" || l.Installed() || !strings.Contains(out.String(), "install") {
			t.Errorf("%q %q", got, out.String())
		}
	})
	t.Run("not installed: yes installs and starts the installed copy", func(t *testing.T) {
		l := layout(t)
		var out bytes.Buffer
		got := offerInstall(unpacked(t, "1"), "v0.15.0", l, version(""), answer(""), &out)
		if got != shellIn(l) || read(got) != "shell 1" {
			t.Fatalf("%q, %s", got, out.String())
		}
		if !strings.Contains(out.String(), "Next time") {
			t.Errorf("no word on starting it again: %s", out.String())
		}
		if read(filepath.Join(l.Data, "letterdistributions", "english")) != "english" {
			t.Error("the data wasn't installed")
		}
	})
	t.Run("not installed: no runs from here", func(t *testing.T) {
		l := layout(t)
		var out bytes.Buffer
		if got := offerInstall(unpacked(t, "1"), "v0.15.0", l, version(""), answer("n"), &out); got != "" || l.Installed() {
			t.Errorf("%q", got)
		}
	})
	t.Run("installed, the same or newer: started without asking", func(t *testing.T) {
		for _, iv := range []string{"v0.15.0", "v0.16.0"} {
			l := layout(t)
			if err := installer.Install(unpacked(t, "old"), l, false, &bytes.Buffer{}); err != nil {
				t.Fatal(err)
			}
			asked = 0
			var out bytes.Buffer
			got := offerInstall(unpacked(t, "new"), "v0.15.0", l, version(iv), answer("y"), &out)
			if got != shellIn(l) || asked != 0 || read(got) != "shell old" {
				t.Errorf("installed %s: %q, asked %d, %q", iv, got, asked, read(got))
			}
		}
	})
	t.Run("installed and older: yes replaces it", func(t *testing.T) {
		l := layout(t)
		if err := installer.Install(unpacked(t, "old"), l, false, &bytes.Buffer{}); err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		got := offerInstall(unpacked(t, "new"), "v0.15.0", l, version("v0.15.0-rc.1"), answer("y"), &out)
		if got != shellIn(l) || read(got) != "shell new" {
			t.Errorf("%q %q", got, read(got))
		}
		// No: this one runs from where it is, the installed one untouched.
		l2 := layout(t)
		if err := installer.Install(unpacked(t, "old"), l2, false, &bytes.Buffer{}); err != nil {
			t.Fatal(err)
		}
		got = offerInstall(unpacked(t, "new"), "v0.15.0", l2, version("v0.14.0"), answer("n"), &out)
		if got != "" || read(shellIn(l2)) != "shell old" {
			t.Errorf("%q %q", got, read(shellIn(l2)))
		}
	})
}
