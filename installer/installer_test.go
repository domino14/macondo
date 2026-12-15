package installer

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestNewer(t *testing.T) {
	for _, c := range []struct {
		tag, running string
		want         bool
		err          error
	}{
		{"v0.15.0", "v0.14.0", true, nil},
		{"v0.14.1", "v0.14.0", true, nil},
		{"v1.0.0", "v0.99.9", true, nil},
		{"v0.14.0", "v0.14.0", false, nil},
		{"v0.13.9", "v0.14.0", false, nil}, // never a downgrade
		{"v0.15.0", "v0.14.0-248-gcb37fefb", false, ErrDevBuild},
		{"v0.15.0", "", false, ErrDevBuild},
		// Previews.
		{"v0.15.0", "v0.15.0-rc.1", true, nil},
		{"v0.15.0-rc.2", "v0.15.0-rc.1", true, nil},
		{"v0.15.0-rc.10", "v0.15.0-rc.9", true, nil},
		{"v0.15.0-rc.1", "v0.15.0", false, nil},
		{"v0.15.0-beta", "v0.15.0-alpha", true, nil},
		{"v0.15.0-rc.1", "v0.15.0-rc", true, nil},
		{"v0.15.1-rc.1", "v0.15.0", true, nil},
		{"v0.15.0", "v0.15.0-rc.1-3-gabcdef0", false, ErrDevBuild},
	} {
		got, err := Newer(c.tag, c.running)
		if got != c.want || !errors.Is(err, c.err) {
			t.Errorf("Newer(%q, %q) = %v, %v; want %v, %v", c.tag, c.running, got, err, c.want, c.err)
		}
	}
	if _, err := Newer("nightly", "v0.14.0"); err == nil {
		t.Error("a tag that isn't a version was taken")
	}
}

// writeFiles creates files (path -> contents) under dir.
func writeFiles(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for p, body := range files {
		full := filepath.Join(dir, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func readFile(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// release is a release's files, at version v.
func release(v string) map[string]string {
	return map[string]string{
		Exe("macondo"):                     "shell " + v,
		Exe("macondo-zig"):                 "engine " + v,
		"scripts/lua/script.lua":           "lua " + v,
		"data/letterdistributions/english": "english " + v,
	}
}

// useGOOS installs as if on the system g for the test.
func useGOOS(t *testing.T, g string) {
	old := goos
	goos = g
	t.Cleanup(func() { goos = old })
}

// testLayout is a layout in a temporary folder, for Linux or Windows (on
// macOS the tests install as if on Linux, but for the bundle's).
func testLayout(t *testing.T) Layout {
	if goos == "darwin" {
		useGOOS(t, "linux")
	}
	base := t.TempDir()
	l := Layout{App: filepath.Join(base, "app"), Data: filepath.Join(base, "data")}
	if runtime.GOOS == "linux" {
		l.Link = filepath.Join(base, "bin", "macondo")
	}
	return l
}

func TestInstall(t *testing.T) {
	l := testLayout(t)
	// Data there before: a download and the user's own file.
	writeFiles(t, l.Data, map[string]string{
		"lexica/gaddag/NWL23.kwg": "a download",
		"analysis.db":             "the user's",
	})
	v1 := t.TempDir()
	writeFiles(t, v1, release("1"))
	var out bytes.Buffer
	if err := Install(v1, l, false, &out); err != nil {
		t.Fatal(err)
	}
	if !l.Installed() {
		t.Fatal("not installed")
	}
	for p, want := range map[string]string{
		filepath.Join(l.App, Exe("macondo")):                    "shell 1",
		filepath.Join(l.App, Exe("macondo-zig")):                "engine 1",
		filepath.Join(l.App, "scripts", "lua", "script.lua"):    "lua 1",
		filepath.Join(l.Data, "letterdistributions", "english"): "english 1",
		filepath.Join(l.Data, "lexica", "gaddag", "NWL23.kwg"):  "a download",
		filepath.Join(l.Data, "analysis.db"):                    "the user's",
	} {
		if got := readFile(t, p); got != want {
			t.Errorf("%s: %q, want %q", p, got, want)
		}
	}
	if fi, err := os.Stat(filepath.Join(l.App, Exe("macondo"))); err != nil || runtime.GOOS != "windows" && fi.Mode().Perm()&0o100 == 0 {
		t.Errorf("the shell isn't executable: %v %v", fi, err)
	}
	if l.Link != "" {
		if target, err := os.Readlink(l.Link); err != nil || target != filepath.Join(l.App, "macondo") {
			t.Errorf("link %q %v", target, err)
		}
		// No app in this release: no link to one.
		if _, err := os.Lstat(l.GUILink()); err == nil {
			t.Errorf("%s linked, with no app installed", l.GUILink())
		}
	}

	// Again: refused without replace; with it, the new version's files.
	v2 := t.TempDir()
	writeFiles(t, v2, release("2"))
	if err := Install(v2, l, false, &out); !errors.Is(err, ErrInstalled) {
		t.Fatalf("installing over an installation: %v", err)
	}
	// An older release's explainer/, no longer shipped, goes.
	writeFiles(t, l.App, map[string]string{"explainer/prompt.md": "old"})
	if err := Install(v2, l, true, &out); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(l.App, "explainer")); err == nil {
		t.Error("the retired explainer/ was kept")
	}
	if got := readFile(t, filepath.Join(l.App, Exe("macondo-zig"))); got != "engine 2" {
		t.Errorf("engine %q after the update", got)
	}
	if got := readFile(t, filepath.Join(l.Data, "lexica", "gaddag", "NWL23.kwg")); got != "a download" {
		t.Errorf("the download after the update: %q", got)
	}
	// No temporary files left beside the program.
	entries, _ := os.ReadDir(l.App)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".") {
			t.Errorf("left behind: %s", e.Name())
		}
	}

	// A folder that isn't a release.
	if err := Install(t.TempDir(), testLayout(t), false, &out); err == nil {
		t.Error("an empty folder was installed")
	}
}

// zipOf zips files (path -> contents).
func zipOf(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var b bytes.Buffer
	zw := zip.NewWriter(&b)
	for p, body := range files {
		w, err := zw.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		io.WriteString(w, body)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// fakeGitHub serves one release, tag, with the zip for this system and
// SHA256SUMS (sums, or the zip's true one if empty).
func fakeGitHub(t *testing.T, tag string, zipBytes []byte, sums string) Client {
	t.Helper()
	name, err := AssetName(tag)
	if err != nil {
		t.Skip(err)
	}
	if sums == "" {
		h := sha256.Sum256(zipBytes)
		sums = hex.EncodeToString(h[:]) + "  " + name + "\n"
	}
	mux := http.NewServeMux()
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	mux.HandleFunc("/repos/"+Repo+"/releases", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode([]map[string]any{{
			"tag_name": tag,
			"assets": []map[string]string{
				{"name": name, "browser_download_url": srv.URL + "/dl/" + name, "state": "uploaded"},
				{"name": "SHA256SUMS", "browser_download_url": srv.URL + "/dl/SHA256SUMS", "state": "uploaded"},
			},
		}})
	})
	mux.HandleFunc("/dl/"+name, func(w http.ResponseWriter, r *http.Request) { w.Write(zipBytes) })
	mux.HandleFunc("/dl/SHA256SUMS", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, sums) })
	return Client{HTTP: srv.Client(), APIBase: srv.URL}
}

func TestFetch(t *testing.T) {
	ctx := context.Background()
	zipBytes := zipOf(t, release("2"))
	c := fakeGitHub(t, "v0.15.0", zipBytes, "")
	rel, err := c.LatestFor(ctx, "v0.14.0")
	if err != nil {
		t.Fatal(err)
	}
	if rel.Tag != "v0.15.0" {
		t.Fatalf("tag %q", rel.Tag)
	}
	var last int64
	u, err := c.Fetch(ctx, rel, func(done, total int64) { last = done })
	if err != nil {
		t.Fatal(err)
	}
	defer u.Cleanup()
	if last != int64(len(zipBytes)) {
		t.Errorf("progress ended at %d of %d", last, len(zipBytes))
	}
	if got := readFile(t, filepath.Join(u.Dir, Exe("macondo-zig"))); got != "engine 2" {
		t.Errorf("unpacked engine %q", got)
	}
	// It installs like any release.
	if err := Install(u.Dir, testLayout(t), false, io.Discard); err != nil {
		t.Fatal(err)
	}
	u.Cleanup()
	if _, err := os.Stat(u.Dir); err == nil {
		t.Error("the update's files were kept")
	}

	// A zip that isn't the one the release lists is refused.
	bad := fakeGitHub(t, "v0.15.0", zipBytes, strings.Repeat("0", 64)+"  "+mustAsset(t, "v0.15.0")+"\n")
	rel, err = bad.LatestFor(ctx, "v0.14.0")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bad.Fetch(ctx, rel, nil); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("a zip with the wrong checksum: %v", err)
	}
}

func mustAsset(t *testing.T, tag string) string {
	name, err := AssetName(tag)
	if err != nil {
		t.Skip(err)
	}
	return name
}

func TestIsRelease(t *testing.T) {
	for v, want := range map[string]bool{
		"v0.15.0":                true,
		"v0.15.0-rc.1":           true,
		"v0.14.0-248-gcb37fefb":  false,
		"v0.15.0-rc.1-3-gabcdef": false,
		"0.15.0":                 false,
		"v0.15":                  false,
		"v0.15.0-":               false,
		"v0.15.0-rc..1":          false,
		"cb37fefb":               false,
	} {
		if got := IsRelease(v); got != want {
			t.Errorf("IsRelease(%q) = %v", v, got)
		}
	}
}

func TestLatestFor(t *testing.T) {
	// A release's files for this system: whole, missing, or one still
	// uploading.
	files := func(tag, sumsState string) string {
		name := mustAsset(t, tag)
		if sumsState == "missing" {
			return fmt.Sprintf(`[{"name": %q, "state": "uploaded"}]`, name)
		}
		return fmt.Sprintf(`[{"name": %q, "state": "uploaded"}, {"name": "SHA256SUMS", "state": %q}]`, name, sumsState)
	}
	serve := func(releases string) Client {
		mux := http.NewServeMux()
		srv := httptest.NewServer(mux)
		t.Cleanup(srv.Close)
		mux.HandleFunc("/repos/"+Repo+"/releases", func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, releases)
		})
		return Client{HTTP: srv.Client(), APIBase: srv.URL}
	}
	c := serve(`[{"tag_name": "v0.16.0-rc.2", "draft": true, "assets": ` + files("v0.16.0-rc.2", "uploaded") + `},
		{"tag_name": "v0.16.0-rc.1", "prerelease": true, "assets": ` + files("v0.16.0-rc.1", "uploaded") + `},
		{"tag_name": "v0.15.0", "assets": ` + files("v0.15.0", "uploaded") + `},
		{"tag_name": "v0.15.0-rc.1", "prerelease": true, "assets": ` + files("v0.15.0-rc.1", "uploaded") + `},
		{"tag_name": "nightly", "assets": []}]`)
	for running, want := range map[string]string{
		"v0.14.0":               "v0.15.0",      // a release: releases only
		"v0.15.0-rc.1":          "v0.16.0-rc.1", // a preview: previews too, never drafts
		"v0.14.0-248-gcb37fefb": "v0.15.0",
	} {
		rel, err := c.LatestFor(context.Background(), running)
		if err != nil {
			t.Fatal(err)
		}
		if rel.Tag != want {
			t.Errorf("running %s: offered %s, want %s", running, rel.Tag, want)
		}
	}

	// A release published but whose files aren't all up yet isn't offered:
	// the newest one whose files are is.
	for _, state := range []string{"open", "missing"} {
		c := serve(`[{"tag_name": "v0.16.0-rc.2", "prerelease": true, "assets": ` + files("v0.16.0-rc.2", state) + `},
			{"tag_name": "v0.16.0", "assets": ` + files("v0.16.0", state) + `},
			{"tag_name": "v0.16.0-rc.1", "prerelease": true, "assets": ` + files("v0.16.0-rc.1", "uploaded") + `},
			{"tag_name": "v0.15.0", "assets": ` + files("v0.15.0", "uploaded") + `}]`)
		for running, want := range map[string]string{
			"v0.15.0":      "v0.15.0", // not newer: nothing to offer yet
			"v0.16.0-rc.1": "v0.16.0-rc.1",
		} {
			rel, err := c.LatestFor(context.Background(), running)
			if err != nil {
				t.Fatal(err)
			}
			if rel.Tag != want {
				t.Errorf("SHA256SUMS %s, running %s: offered %s, want %s", state, running, rel.Tag, want)
			}
		}
	}
}

func TestExtractStaysInItsFolder(t *testing.T) {
	p := filepath.Join(t.TempDir(), "evil.zip")
	if err := os.WriteFile(p, zipOf(t, map[string]string{"../outside": "x"}), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Extract(p, t.TempDir()); err == nil {
		t.Fatal("a zip writing outside its folder was unpacked")
	}
}

// A release with the app: installed beside the shell, replaced by the
// next; one without it (an older release) leaves the installed app alone.
func TestInstallGUI(t *testing.T) {
	l := testLayout(t)
	gui := func(v string) map[string]string {
		files := release(v)
		files[Exe("macondo-gui")] = "app " + v
		return files
	}
	v1 := t.TempDir()
	writeFiles(t, v1, gui("1"))
	var out bytes.Buffer
	if err := Install(v1, l, false, &out); err != nil {
		t.Fatal(err)
	}
	if got := readFile(t, l.GUI()); got != "app 1" {
		t.Fatalf("the app: %q", got)
	}
	if !strings.Contains(out.String(), "Installed the app in") {
		t.Errorf("not said: %s", out.String())
	}
	// On Linux the app is on the PATH beside the shell: macondo-gui.
	if l.Link != "" {
		if target, err := os.Readlink(l.GUILink()); err != nil || target != l.GUI() {
			t.Errorf("the app's link %q %v, want %s", target, err, l.GUI())
		}
		if filepath.Base(l.GUILink()) != "macondo-gui" || filepath.Dir(l.GUILink()) != filepath.Dir(l.Link) {
			t.Errorf("the app's link is %s", l.GUILink())
		}
	}
	v2 := t.TempDir()
	writeFiles(t, v2, gui("2"))
	if err := Install(v2, l, true, &out); err != nil {
		t.Fatal(err)
	}
	if got := readFile(t, l.GUI()); got != "app 2" {
		t.Errorf("the app after the update: %q", got)
	}
	v3 := t.TempDir()
	writeFiles(t, v3, release("3"))
	if err := Install(v3, l, true, &out); err != nil {
		t.Fatal(err)
	}
	if got := readFile(t, l.GUI()); got != "app 2" {
		t.Errorf("a release without the app changed it: %q", got)
	}
	entries, _ := os.ReadDir(l.App)
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".new") || strings.HasSuffix(e.Name(), ".old") || strings.HasPrefix(e.Name(), ".") {
			t.Errorf("left behind: %s", e.Name())
		}
	}
}

// The release a program runs from: its folder, or for the app in a macOS
// bundle, the bundle's.
func TestReleaseDir(t *testing.T) {
	rel := filepath.Join(string(filepath.Separator)+"x", "macondo-v1")
	for exe, want := range map[string]string{
		filepath.Join(rel, "macondo-gui"):                                     rel,
		filepath.Join(rel, "Macondo.app", "Contents", "MacOS", "macondo-gui"): rel,
	} {
		if got := ReleaseDir(exe); got != want {
			t.Errorf("%s: %s, want %s", exe, got, want)
		}
	}
}

// bundle is a macOS release's files at version v: Macondo.app, which holds
// the app, the shell, the engine and the shipped files.
func bundle(v string) map[string]string {
	return map[string]string{
		"Macondo.app/Contents/Info.plist":                                 "plist " + v,
		"Macondo.app/Contents/MacOS/macondo-gui":                          "app " + v,
		"Macondo.app/Contents/MacOS/macondo":                              "shell " + v,
		"Macondo.app/Contents/MacOS/macondo-zig":                          "engine " + v,
		"Macondo.app/Contents/Resources/scripts/lua/script.lua":           "lua " + v,
		"Macondo.app/Contents/Resources/data/letterdistributions/english": "english " + v,
	}
}

// On macOS the app bundle is installed whole in an Applications folder,
// its shipped data copied out to the data directory; an older release's
// program folder is retired, its shell a link to the new one.
func TestInstallBundle(t *testing.T) {
	useGOOS(t, "darwin")
	oldVersion := Version
	Version = "v1.0.0"
	t.Cleanup(func() { Version = oldVersion })
	base := t.TempDir()
	l := Layout{App: filepath.Join(base, "Applications"), Data: filepath.Join(base, "Macondo", "data")}
	old := filepath.Join(base, "Macondo", "app")
	writeFiles(t, old, release("0"))
	writeFiles(t, l.Data, map[string]string{"analysis.db": "the user's"})

	v1 := t.TempDir()
	writeFiles(t, v1, bundle("1"))
	if err := os.Chmod(filepath.Join(v1, "Macondo.app/Contents/MacOS/macondo"), 0o755); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := Install(v1, l, false, &out); err != nil {
		t.Fatal(err)
	}
	for p, want := range map[string]string{
		l.GUI():                               "app 1",
		l.Shell():                             "shell 1",
		filepath.Join(l.Bin(), "macondo-zig"): "engine 1",
		filepath.Join(l.App, "Macondo.app/Contents/Resources/scripts/lua/script.lua"): "lua 1",
		filepath.Join(l.Data, "letterdistributions", "english"):                       "english 1",
		filepath.Join(l.Data, "analysis.db"):                                          "the user's",
		filepath.Join(l.Data, dataMark):                                               "v1.0.0\n",
	} {
		if got := readFile(t, p); got != want {
			t.Errorf("%s: %q, want %q", p, got, want)
		}
	}
	if fi, err := os.Stat(l.Shell()); err != nil || fi.Mode().Perm()&0o100 == 0 {
		t.Errorf("the shell isn't executable: %v", err)
	}
	if target, err := os.Readlink(filepath.Join(old, "macondo")); err != nil || target != l.Shell() {
		t.Errorf("the old shell: %q, %v; want a link to %s", target, err, l.Shell())
	}
	for _, f := range []string{"macondo-zig", "scripts"} {
		if _, err := os.Stat(filepath.Join(old, f)); err == nil {
			t.Errorf("the old %s is still there", f)
		}
	}
	if err := Install(v1, l, false, &out); !errors.Is(err, ErrInstalled) {
		t.Errorf("installed twice: %v", err)
	}

	// The next release replaces it, and the installed bundle installs
	// over itself as a no-op.
	v2 := t.TempDir()
	writeFiles(t, v2, bundle("2"))
	if err := Install(v2, l, true, &out); err != nil {
		t.Fatal(err)
	}
	if err := Install(l.App, l, true, &out); err != nil {
		t.Fatal(err)
	}
	if got := readFile(t, l.Shell()); got != "shell 2" {
		t.Errorf("the shell after the update: %q", got)
	}
	entries, _ := os.ReadDir(l.App)
	if len(entries) != 1 || entries[0].Name() != "Macondo.app" {
		t.Errorf("Applications has %v", entries)
	}

	// A release without the bundle isn't one for macOS.
	flat := t.TempDir()
	writeFiles(t, flat, release("3"))
	if err := Install(flat, l, true, &out); err == nil {
		t.Error("installed a release without Macondo.app")
	}
}

// The app run without being installed (from the disk image) copies its
// shipped data to the data directory, once for each newer release (or
// each other test build), never from a checkout.
func TestSyncData(t *testing.T) {
	oldVersion := Version
	t.Cleanup(func() { Version = oldVersion })
	l := testLayout(t)
	src := t.TempDir()
	writeFiles(t, src, release("1"))
	for _, c := range []struct {
		version string
		copied  bool
	}{
		{"", false},
		{"v1.0.0", true},
		{"v1.0.0", false},
		{"v0.9.0", false}, // never older files over newer ones
		{"v1.1.0", true},
		{"v1.1.0-48-gabcdef0", true}, // a test build
		{"v1.1.0-48-gabcdef0", false},
	} {
		Version = c.version
		os.Remove(filepath.Join(l.Data, "letterdistributions", "english"))
		copied, err := SyncData(src, l)
		if err != nil || copied != c.copied {
			t.Errorf("%s: copied %v, %v; want %v", c.version, copied, err, c.copied)
		}
		if _, err := os.Stat(filepath.Join(l.Data, "letterdistributions", "english")); (err == nil) != c.copied {
			t.Errorf("%s: the shipped data copied: %v", c.version, err == nil)
		}
	}
	writeFiles(t, src, map[string]string{".git/HEAD": "ref"})
	Version = "v2.0.0"
	if copied, err := SyncData(src, l); copied || err != nil {
		t.Errorf("a checkout's build copied: %v", err)
	}
}

// Macondo.app goes in the Applications folder that has it, else the
// system's if it can be written, else the user's.
func TestMacApplications(t *testing.T) {
	home, system := t.TempDir(), t.TempDir()
	user := filepath.Join(home, "Applications")
	if got := macApplications(home, system); got != system {
		t.Errorf("a writable system folder: %s", got)
	}
	if got := macApplications(home, filepath.Join(system, "none")); got != user {
		t.Errorf("an unwritable system folder: %s", got)
	}
	writeFiles(t, user, map[string]string{"Macondo.app/Contents/Info.plist": "plist"})
	if got := macApplications(home, system); got != user {
		t.Errorf("installed in the user's: %s", got)
	}
}

// An update runs the new release's own shell to install it: on macOS the
// one in its bundle.
func TestUpdateInstallRunsTheBundledShell(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("runs a shell script")
	}
	useGOOS(t, "darwin")
	dir := t.TempDir()
	said := filepath.Join(dir, "said")
	script := "#!/bin/sh\necho \"$@\" > " + said + "\n"
	writeFiles(t, dir, map[string]string{"release/Macondo.app/Contents/MacOS/macondo": script})
	if err := os.Chmod(filepath.Join(dir, "release/Macondo.app/Contents/MacOS/macondo"), 0o755); err != nil {
		t.Fatal(err)
	}
	u := &Update{Release: &Release{Tag: "v2.0.0"}, Dir: filepath.Join(dir, "release")}
	if err := u.Install(io.Discard); err != nil {
		t.Fatal(err)
	}
	if got := readFile(t, said); got != "install --replace\n" {
		t.Errorf("the shell was run with %q", got)
	}
}

// A macOS app offers to add itself to Applications only from the disk
// image or from where it was downloaded, never from where the user put it.
func TestMacPlace(t *testing.T) {
	old := readOnlyVolume
	t.Cleanup(func() { readOnlyVolume = old })
	readOnlyVolume = func(p string) bool { return strings.HasPrefix(p, "/Volumes/Macondo/") }
	const program = "Macondo.app/Contents/MacOS/macondo-gui"
	for exe, want := range map[string]string{
		"/Volumes/Macondo/" + program:                                         FromDiskImage,
		"/private/var/folders/x1/abc/T/AppTranslocation/0F3E-11/d/" + program: FromDownload,
		"/Volumes/USB stick/" + program:                                       "",
		"/Applications/" + program:                                            "",
		"/Users/someone/Desktop/" + program:                                   "",
	} {
		if got := MacPlace(exe); got != want {
			t.Errorf("%s: %q, want %q", exe, got, want)
		}
	}
}

// The installed version is read from what the install left, never by
// running the installed shell (a console window on Windows): the version
// file beside the program, or on macOS the bundle's Info.plist.
func TestInstalledVersion(t *testing.T) {
	oldVersion := Version
	t.Cleanup(func() { Version = oldVersion })

	l := testLayout(t)
	if got := l.InstalledVersion(); got != "" {
		t.Errorf("nothing installed: %q", got)
	}
	src := t.TempDir()
	writeFiles(t, src, release("1"))
	Version = "v1.2.3"
	if err := Install(src, l, false, io.Discard); err != nil {
		t.Fatal(err)
	}
	if got := l.InstalledVersion(); got != "v1.2.3" {
		t.Errorf("installed v1.2.3: %q", got)
	}
	// A development build's version isn't a release's.
	Version = "v1.2.3-4-gabcdef0"
	if err := Install(src, l, true, io.Discard); err != nil {
		t.Fatal(err)
	}
	if got := l.InstalledVersion(); got != "" {
		t.Errorf("a development build: %q", got)
	}
	// An older release's install, with no version file, can't be told.
	Version = ""
	if err := Install(src, l, true, io.Discard); err != nil {
		t.Fatal(err)
	}
	if got := l.InstalledVersion(); got != "" {
		t.Errorf("no version file: %q", got)
	}

	useGOOS(t, "darwin")
	mac := Layout{App: t.TempDir()}
	writeFiles(t, mac.App, map[string]string{"Macondo.app/Contents/Info.plist": `<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
    <key>CFBundleVersion</key>
    <string>1.4.0-rc.2</string>
    <key>CFBundleShortVersionString</key>
    <string>1.4.0-rc.2</string>
</dict>
</plist>
`})
	if got := mac.InstalledVersion(); got != "v1.4.0-rc.2" {
		t.Errorf("the bundle's: %q", got)
	}
}
