//go:build !js

package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/installer"
)

// A fake GitHub whose latest release is tag, its files for this system
// (its zip and SHA256SUMS) up: a release is offered only then.
func fakeReleases(t *testing.T, tag string) installer.Client {
	zip, err := installer.AssetName(tag)
	if err != nil {
		t.Skip(err)
	}
	release := fmt.Sprintf(`{"tag_name": %q, "assets": [{"name": %q, "state": "uploaded"}, {"name": "SHA256SUMS", "state": "uploaded"}]}`, tag, zip)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/repos/" + installer.Repo + "/releases/latest":
			w.Write([]byte(release))
		case "/repos/" + installer.Repo + "/releases":
			w.Write([]byte("[" + release + "]"))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return installer.Client{HTTP: srv.Client(), APIBase: srv.URL}
}

// A release unpacked somewhere offers to install itself and finds a newer
// release; the installed copy doesn't offer; a development build does
// neither.
func TestUpdateStatus(t *testing.T) {
	is := is.New(t)
	base := t.TempDir()
	l := installer.Layout{App: filepath.Join(base, "app"), Data: filepath.Join(base, "data")}
	unpacked := filepath.Join(base, "Downloads", "macondo-v0.15.0")
	is.NoErr(os.MkdirAll(unpacked, 0o755))

	s := &GameService{}
	// As on Linux or Windows (macOS's offer is TestUpdateStatusMac's).
	s.updater = updater{client: fakeReleases(t, "v0.16.0"), layout: &l, exe: filepath.Join(unpacked, installer.Exe("macondo-gui")), version: "v0.15.0", goos: "linux"}
	st, err := s.CheckUpdate()
	is.NoErr(err)
	is.True(st.Release)
	is.True(st.CanInstall)
	is.Equal(st.Installed, "")
	is.Equal(st.InstallDir, l.App)
	is.Equal(st.Latest, "v0.16.0")

	// The latest is this one: nothing newer.
	s.updater.client = fakeReleases(t, "v0.15.0")
	st, err = s.CheckUpdate()
	is.NoErr(err)
	is.Equal(st.Latest, "")

	// The installed copy: nothing to install.
	s.updater.exe = filepath.Join(l.App, installer.Exe("macondo-gui"))
	is.True(!s.UpdateStatus().CanInstall)

	// A development build, or a checkout's: neither.
	s.updater.version = "v0.15.0-12-gabcdef1"
	st, err = s.CheckUpdate()
	is.NoErr(err)
	is.True(!st.Release && !st.CanInstall && st.Latest == "")
	is.True(s.Update() != nil)
	s.updater.version = "v0.15.0"
	checkout := filepath.Join(base, "macondo")
	is.NoErr(os.MkdirAll(filepath.Join(checkout, ".git"), 0o755))
	s.updater.exe = filepath.Join(checkout, "bin", installer.Exe("macondo-gui"))
	is.True(!s.UpdateStatus().CanInstall)
}

// On macOS the app offers to add itself to Applications from the disk
// image or from where it was downloaded, and nowhere else.
func TestUpdateStatusMac(t *testing.T) {
	is := is.New(t)
	base := t.TempDir()
	l := installer.Layout{App: filepath.Join(base, "Applications"), Data: filepath.Join(base, "data")}
	s := &GameService{}
	s.updater = updater{client: fakeReleases(t, "v0.15.0"), layout: &l, version: "v0.15.0", goos: "darwin"}
	const program = "Macondo.app/Contents/MacOS/macondo-gui"

	s.updater.exe = "/private/var/folders/x1/abc/T/AppTranslocation/0F3E-11/d/" + program
	st := s.UpdateStatus()
	is.True(st.CanInstall)
	is.Equal(st.From, installer.FromDownload)

	s.updater.exe = filepath.Join(base, "Desktop", program)
	st = s.UpdateStatus()
	is.True(!st.CanInstall)
	is.Equal(st.From, "")
}
