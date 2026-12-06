package installer

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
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

func testLayout(t *testing.T) Layout {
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

// fakeGitHub serves a latest release tag with the zip for this system and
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
	mux.HandleFunc("/repos/"+Repo+"/releases/latest", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{
			"tag_name": tag,
			"assets": []map[string]string{
				{"name": name, "browser_download_url": srv.URL + "/dl/" + name},
				{"name": "SHA256SUMS", "browser_download_url": srv.URL + "/dl/SHA256SUMS"},
			},
		})
	})
	mux.HandleFunc("/dl/"+name, func(w http.ResponseWriter, r *http.Request) { w.Write(zipBytes) })
	mux.HandleFunc("/dl/SHA256SUMS", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, sums) })
	return Client{HTTP: srv.Client(), APIBase: srv.URL}
}

func TestFetch(t *testing.T) {
	ctx := context.Background()
	zipBytes := zipOf(t, release("2"))
	c := fakeGitHub(t, "v0.15.0", zipBytes, "")
	rel, err := c.Latest(ctx)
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
	rel, err = bad.Latest(ctx)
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
	mux := http.NewServeMux()
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	mux.HandleFunc("/repos/"+Repo+"/releases/latest", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"tag_name": "v0.15.0"}`)
	})
	mux.HandleFunc("/repos/"+Repo+"/releases", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `[{"tag_name": "v0.16.0-rc.2", "draft": true},
			{"tag_name": "v0.16.0-rc.1"}, {"tag_name": "v0.15.0"},
			{"tag_name": "v0.15.0-rc.1"}, {"tag_name": "nightly"}]`)
	})
	c := Client{HTTP: srv.Client(), APIBase: srv.URL}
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
		if runtime.GOOS == "darwin" {
			files["Macondo.app/Contents/MacOS/macondo-gui"] = "app " + v
			files["Macondo.app/Contents/Info.plist"] = "plist " + v
		} else {
			files[Exe("macondo-gui")] = "app " + v
		}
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
