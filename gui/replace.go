package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"time"
)

// renameFile is os.Rename, and replaceWaits the waits between tries of it
// where another program may hold the file it replaces (Windows): variables,
// for tests.
var (
	renameFile   = os.Rename
	replaceWaits = func() []time.Duration {
		if runtime.GOOS != "windows" {
			return nil
		}
		return []time.Duration{20 * time.Millisecond, 50 * time.Millisecond, 100 * time.Millisecond, 250 * time.Millisecond, 500 * time.Millisecond}
	}()
)

// replaceFile writes data to path, over the file there if there is one:
// to a temporary file beside it, renamed to path, so that path is written
// whole or not at all. Windows refuses to replace a file another program
// has open ("Access is denied"), be it an antivirus or the shell for a
// moment: the rename is tried again for a while, and then the file there
// is written over in place, which most programs that have it open allow.
// A file marked read-only is left as it is. perm is a new file's; one
// there keeps its own.
func replaceFile(path string, data []byte, perm fs.FileMode) error {
	// Through a symbolic link, to the file it's a link to: a rename would
	// replace the link.
	if fi, err := os.Lstat(path); err == nil && fi.Mode()&fs.ModeSymlink != 0 {
		if p, err := filepath.EvalSymlinks(path); err == nil {
			path = p
		}
	}
	exists := false
	if fi, err := os.Stat(path); err == nil {
		if fi.Mode().Perm()&0o200 == 0 {
			return fmt.Errorf("%s is read-only: save it as another file", path)
		}
		exists, perm = true, fi.Mode().Perm()
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, perm); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	err := renameFile(tmp, path)
	for _, wait := range replaceWaits {
		if err == nil {
			break
		}
		time.Sleep(wait)
		err = renameFile(tmp, path)
	}
	if err == nil {
		return nil
	}
	if !exists {
		_ = os.Remove(tmp)
		return err
	}
	began, werr := overwrite(path, data)
	if werr != nil && began {
		// The file there may be cut short: tmp is the whole of it.
		return fmt.Errorf("couldn't finish writing %s (all of it is in %s): %w", path, tmp, werr)
	}
	_ = os.Remove(tmp)
	if werr != nil {
		return fmt.Errorf("couldn't write over %s; another program may have it open: %w", path, errors.Join(err, werr))
	}
	return nil
}

// overwrite writes data over the file at path, in place; began is whether
// it may have changed the file.
func overwrite(path string, data []byte) (began bool, err error) {
	f, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		return false, err
	}
	_, err = f.Write(data)
	if err == nil {
		err = f.Truncate(int64(len(data)))
	}
	return true, errors.Join(err, f.Close())
}
