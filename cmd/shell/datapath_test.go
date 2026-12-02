package main

import (
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
)

// A machine for setDataPath: an executable folder, a per-user layout, and
// maybe old data beside the executable (in a git checkout or not).
type dataCase struct {
	exPath string
	layout installer.Layout
	old    string
}

func newDataCase(t *testing.T, oldData, checkout bool) dataCase {
	t.Setenv("MACONDO_DATA_PATH", "")
	base := t.TempDir()
	c := dataCase{
		exPath: filepath.Join(base, "unpacked"),
		layout: installer.Layout{App: filepath.Join(base, "home", "app"), Data: filepath.Join(base, "home", "data")},
	}
	if err := os.MkdirAll(c.exPath, 0o755); err != nil {
		t.Fatal(err)
	}
	if oldData {
		c.old = filepath.Join(c.exPath, "data")
		if err := os.MkdirAll(filepath.Join(c.old, "lexica"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(c.old, "lexica", "NWL23.kwg"), []byte("kwg"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if checkout {
		if err := os.Mkdir(filepath.Join(c.exPath, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return c
}

func answer(a string) func(string) string {
	return func(string) string { return a }
}

func noSave(t *testing.T) func() error {
	return func() error { t.Fatal("saved the config"); return nil }
}

func TestSetDataPath(t *testing.T) {
	t.Run("a fresh machine gets the per-user directory", func(t *testing.T) {
		c := newDataCase(t, false, false)
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, answer("y"), noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != c.layout.Data || !isDir(got) {
			t.Fatalf("data path %q", got)
		}
	})
	t.Run("MACONDO_DATA_PATH wins", func(t *testing.T) {
		c := newDataCase(t, true, false)
		mine := t.TempDir()
		t.Setenv("MACONDO_DATA_PATH", mine)
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, answer("y"), noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != mine {
			t.Fatalf("data path %q, want %q", got, mine)
		}
	})
	t.Run("old data moved on yes", func(t *testing.T) {
		c := newDataCase(t, true, false)
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, answer("\n"), noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != c.layout.Data {
			t.Fatalf("data path %q", got)
		}
		if b, err := os.ReadFile(filepath.Join(c.layout.Data, "lexica", "NWL23.kwg")); err != nil || string(b) != "kwg" {
			t.Fatalf("moved data: %q %v", b, err)
		}
		if isDir(c.old) {
			t.Fatal("the old folder is still there after a move on one disk")
		}
		// Asked once: the next start finds the per-user directory.
		setDataPath(cfg, c.exPath, c.layout, func(string) string { t.Fatal("asked again"); return "" }, noSave(t), io.Discard)
	})
	t.Run("old data kept on no, saved as data-path", func(t *testing.T) {
		c := newDataCase(t, true, false)
		cfg := config.DefaultConfig()
		saved := ""
		setDataPath(cfg, c.exPath, c.layout, answer("n"), func() error {
			saved = cfg.GetString(config.ConfigDataPath)
			return nil
		}, io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != c.old || saved != c.old {
			t.Fatalf("data path %q, saved %q, want %q", got, saved, c.old)
		}
		if isDir(c.layout.Data) {
			t.Fatal("made the per-user directory though the data stayed")
		}
	})
	t.Run("not interactive: the old data, nothing moved or saved", func(t *testing.T) {
		c := newDataCase(t, true, false)
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, nil, noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != c.old || !isDir(c.old) {
			t.Fatalf("data path %q", got)
		}
	})
	t.Run("a data folder that isn't Macondo's, or further up, is no old data", func(t *testing.T) {
		c := newDataCase(t, false, false)
		// ~/data of something else beside the executable, and Macondo-like
		// data two folders up (not a checkout).
		if err := os.MkdirAll(filepath.Join(c.exPath, "data", "results"), 0o755); err != nil {
			t.Fatal(err)
		}
		up := filepath.Join(filepath.Dir(c.exPath), "data", "lexica")
		if err := os.MkdirAll(up, 0o755); err != nil {
			t.Fatal(err)
		}
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, func(string) string { t.Fatal("asked"); return "" }, noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != c.layout.Data {
			t.Fatalf("data path %q", got)
		}
	})
	t.Run("a checkout's bin/ uses the checkout's data", func(t *testing.T) {
		c := newDataCase(t, false, false)
		checkout := filepath.Dir(c.exPath)
		for _, d := range []string{".git", filepath.Join("data", "strategy")} {
			if err := os.MkdirAll(filepath.Join(checkout, d), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, func(string) string { t.Fatal("asked"); return "" }, noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != filepath.Join(checkout, "data") {
			t.Fatalf("data path %q", got)
		}
	})
	t.Run("a checkout's data is used where it is", func(t *testing.T) {
		c := newDataCase(t, true, true)
		cfg := config.DefaultConfig()
		setDataPath(cfg, c.exPath, c.layout, func(string) string { t.Fatal("asked"); return "" }, noSave(t), io.Discard)
		if got := cfg.GetString(config.ConfigDataPath); got != c.old || !isDir(c.old) {
			t.Fatalf("data path %q", got)
		}
	})
}
