package main

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"
)

// failRenames makes the next n renames fail, as Windows does where another
// program has the file open; the count of those tried.
func failRenames(t *testing.T, n int) *int {
	t.Helper()
	tried := 0
	rename, waits := renameFile, replaceWaits
	t.Cleanup(func() { renameFile, replaceWaits = rename, waits })
	replaceWaits = []time.Duration{0, 0, 0}
	renameFile = func(from, to string) error {
		if tried++; tried <= n {
			return &os.LinkError{Op: "rename", Old: from, New: to, Err: errors.New("Access is denied.")}
		}
		return rename(from, to)
	}
	return &tried
}

func TestReplaceFile(t *testing.T) {
	long, short := strings.Repeat("long ", 100), "short"
	for _, tc := range []struct {
		name  string
		fails int
		tried int
	}{
		{"renamed", 0, 1},
		{"held for a moment", 2, 3},
		{"held: written over in place", 100, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			is := is.New(t)
			path := filepath.Join(t.TempDir(), "game.gcg")
			is.NoErr(os.WriteFile(path, []byte(long), 0o600))
			tried := failRenames(t, tc.fails)
			is.NoErr(replaceFile(path, []byte(short), 0o644))
			is.Equal(*tried, tc.tried)
			b, err := os.ReadFile(path)
			is.NoErr(err)
			is.Equal(string(b), short) // nothing of the longer one left
			if runtime.GOOS != "windows" {
				fi, err := os.Stat(path)
				is.NoErr(err)
				is.Equal(fi.Mode().Perm(), os.FileMode(0o600)) // its own
			}
			_, err = os.Stat(path + ".tmp")
			is.True(os.IsNotExist(err))
		})
	}
}

// A new file that can't be renamed into place is an error, and leaves
// nothing behind.
func TestReplaceFileNew(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "game.gcg")
	failRenames(t, 100)
	is.True(replaceFile(path, []byte("x"), 0o644) != nil)
	_, err := os.Stat(path)
	is.True(os.IsNotExist(err))
	_, err = os.Stat(path + ".tmp")
	is.True(os.IsNotExist(err))
}

func TestReplaceFileReadOnly(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "game.gcg")
	is.NoErr(os.WriteFile(path, []byte("kept"), 0o444))
	err := replaceFile(path, []byte("x"), 0o644)
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "read-only"))
	b, err := os.ReadFile(path)
	is.NoErr(err)
	is.Equal(string(b), "kept")
	is.NoErr(os.Chmod(path, 0o644)) // for Windows to remove it
}

func TestReplaceFileLink(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	file, link := filepath.Join(dir, "game.gcg"), filepath.Join(dir, "link.gcg")
	is.NoErr(os.WriteFile(file, []byte("old"), 0o644))
	if err := os.Symlink(file, link); err != nil {
		t.Skip(err)
	}
	is.NoErr(replaceFile(link, []byte("new"), 0o644))
	b, err := os.ReadFile(file)
	is.NoErr(err)
	is.Equal(string(b), "new")
	fi, err := os.Lstat(link)
	is.NoErr(err)
	is.True(fi.Mode()&os.ModeSymlink != 0)
}
