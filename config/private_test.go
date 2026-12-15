package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// The config folder and file are the user's alone, even as an older
// Macondo left them, and after each write.
func TestConfigIsPrivate(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no Unix modes")
	}
	for _, kv := range os.Environ() {
		if k, _, _ := strings.Cut(kv, "="); strings.HasPrefix(k, "MACONDO_") {
			t.Setenv(k, "")
			os.Unsetenv(k)
		}
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	dir, err := os.UserConfigDir()
	if err != nil {
		t.Fatal(err)
	}
	dir = filepath.Join(dir, "macondo")
	file := filepath.Join(dir, "config.yaml")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("data-path: "+t.TempDir()+"\ngemini-api-key: secret\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mode := func(p string) os.FileMode {
		fi, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		return fi.Mode().Perm()
	}

	c := &Config{}
	if err := c.Load(); err != nil {
		t.Fatal(err)
	}
	if mode(dir) != 0o700 || mode(file) != 0o600 {
		t.Errorf("after loading: folder %o, file %o", mode(dir), mode(file))
	}
	if err := os.Chmod(file, 0o644); err != nil {
		t.Fatal(err)
	}
	c.Persist(ConfigDefaultLexicon, "CSW24")
	if err := c.Write(); err != nil {
		t.Fatal(err)
	}
	if mode(file) != 0o600 {
		t.Errorf("after writing: file %o", mode(file))
	}
}
