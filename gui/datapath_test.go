package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
)

// A release unpacked in dir (the app, and its data unless noData).
func release(t *testing.T, dir string, noData bool) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	exe := filepath.Join(dir, "macondo-gui.exe")
	if err := os.WriteFile(exe, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	if !noData {
		ld := filepath.Join(dir, "data", "letterdistributions")
		if err := os.MkdirAll(ld, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(ld, "english"), []byte("A,9,1,1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return exe
}

// A new user's config (no config file) and per-user data directory.
func newUser(t *testing.T) (*config.Config, func() (installer.Layout, error), string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("MACONDO_DATA_PATH", "")
	os.Unsetenv("MACONDO_DATA_PATH")
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, "config"))
	t.Setenv("HOME", home)
	t.Setenv("APPDATA", filepath.Join(home, "config"))
	cfg := &config.Config{}
	if err := cfg.Load(); err != nil {
		t.Fatal(err)
	}
	data := filepath.Join(home, "local", "Macondo", "data")
	layout := func() (installer.Layout, error) {
		return installer.Layout{App: filepath.Join(home, "local", "Programs", "Macondo"), Data: data}, nil
	}
	return cfg, layout, data
}

func chdir(t *testing.T, dir string) {
	t.Helper()
	wd, _ := os.Getwd()
	if err := os.Chdir(dir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chdir(wd) })
}

// Started from a folder that has some other data folder in it (as a
// Windows user's was): the release's data, not that folder.
func TestDataPathNotFromWhereStarted(t *testing.T) {
	is := is.New(t)
	cfg, layout, _ := newUser(t)
	root := t.TempDir()
	exe := release(t, filepath.Join(root, "Downloads", "macondo-v0.99.0-win64"), false)
	docs := filepath.Join(root, "Documents")
	is.NoErr(os.MkdirAll(filepath.Join(docs, "data"), 0o755))
	chdir(t, docs)

	problem := setDataPath(cfg, exe, layout)
	is.Equal(problem, "")
	is.Equal(cfg.GetString(config.ConfigDataPath), filepath.Join(filepath.Dir(exe), "data"))
}

// Unzipped and double-clicked: the data beside it, wherever it was started.
func TestDataPathBesideTheApp(t *testing.T) {
	is := is.New(t)
	cfg, layout, _ := newUser(t)
	exe := release(t, filepath.Join(t.TempDir(), "Macondo stuff"), false)
	chdir(t, t.TempDir())

	is.Equal(setDataPath(cfg, exe, layout), "")
	is.Equal(cfg.GetString(config.ConfigDataPath), filepath.Join(filepath.Dir(exe), "data"))
}

// Installed (no data beside it): the per-user data directory.
func TestDataPathInstalled(t *testing.T) {
	is := is.New(t)
	cfg, layout, data := newUser(t)
	exe := release(t, filepath.Join(t.TempDir(), "Programs", "Macondo"), true)
	ld := filepath.Join(data, "letterdistributions")
	is.NoErr(os.MkdirAll(ld, 0o755))
	is.NoErr(os.WriteFile(filepath.Join(ld, "english"), []byte("A,9,1,1\n"), 0o644))

	is.Equal(setDataPath(cfg, exe, layout), "")
	is.Equal(cfg.GetString(config.ConfigDataPath), data)
}

// Run from inside its zip, Windows having copied out the programs but not
// the data folder: told to unzip it.
func TestDataPathFromZip(t *testing.T) {
	is := is.New(t)
	cfg, layout, _ := newUser(t)
	exe := release(t, filepath.Join(t.TempDir(), "Temp", "Temp1_macondo-v0.99.0-win64.zip"), true)

	problem := setDataPath(cfg, exe, layout)
	is.True(strings.Contains(problem, "inside its zip file"))
	is.True(strings.Contains(problem, "Extract All"))
}

// No data anywhere, not from a zip: says where it looked.
func TestDataPathMissing(t *testing.T) {
	is := is.New(t)
	cfg, layout, data := newUser(t)
	exe := release(t, filepath.Join(t.TempDir(), "macondo"), true)

	problem := setDataPath(cfg, exe, layout)
	is.True(strings.Contains(problem, filepath.Join(data, "letterdistributions")))
	is.True(!strings.Contains(problem, "zip file"))
}

// data-path set: used, "./" from the program's folder.
func TestDataPathSet(t *testing.T) {
	is := is.New(t)
	cfg, layout, _ := newUser(t)
	exe := release(t, filepath.Join(t.TempDir(), "rel"), false)
	is.NoErr(os.Rename(filepath.Join(filepath.Dir(exe), "data"), filepath.Join(filepath.Dir(exe), "mydata")))
	t.Setenv("MACONDO_DATA_PATH", "./mydata")
	chdir(t, t.TempDir())

	is.Equal(setDataPath(cfg, exe, layout), "")
	is.Equal(cfg.GetString(config.ConfigDataPath), filepath.Join(filepath.Dir(exe), "mydata"))
}

func TestFromZip(t *testing.T) {
	is := is.New(t)
	is.True(fromZip(filepath.Join("C:", "Users", "w", "AppData", "Local", "Temp", "Temp1_macondo-v0.99.0-win64.zip", "macondo-gui.exe")))
	is.True(fromZip(filepath.Join("C:", "Temp", "Temp2_macondo.ZIP", "macondo-v1-win64", "macondo-gui.exe")))
	is.True(!fromZip(filepath.Join("C:", "Users", "w", "Desktop", "macondo-v0.99.0-win64", "macondo-gui.exe")))
}
