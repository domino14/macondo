package installer

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
)

// ErrInstalled means Macondo is already installed there: update it, or
// install with replace.
var ErrInstalled = errors.New("macondo is already installed")

// Install copies a release, unpacked in src (the binaries, the app if it
// has one, scripts/ and data/), into the layout: the program into l.App, the
// shipped data files into l.Data (the downloads and the user's own files
// there are left alone), and on Linux a link to the shell in ~/.local/bin.
// Without replace an existing installation is an error (ErrInstalled).
// Binaries are replaced by renaming, never written over, so a running copy
// keeps working; on Windows the running one is moved aside (.old, removed
// by CleanOld on a later start). Progress goes to out.
func Install(src string, l Layout, replace bool, out io.Writer) error {
	if l.Installed() && !replace {
		return ErrInstalled
	}
	for _, b := range Binaries() {
		if _, err := os.Stat(filepath.Join(src, b)); err != nil {
			return fmt.Errorf("%s is not a Macondo release: no %s", src, b)
		}
	}
	if err := os.MkdirAll(l.App, 0o755); err != nil {
		return err
	}
	for _, b := range Binaries() {
		if err := placeFile(filepath.Join(src, b), filepath.Join(l.App, b), 0o755); err != nil {
			return fmt.Errorf("installing %s: %w", b, err)
		}
	}
	for _, d := range programDirs {
		if err := syncDir(filepath.Join(src, d), filepath.Join(l.App, d)); err != nil {
			return fmt.Errorf("installing %s: %w", d, err)
		}
	}
	for _, d := range retiredDirs {
		os.RemoveAll(filepath.Join(l.App, d))
	}
	fmt.Fprintf(out, "Installed the program in %s\n", l.App)
	if err := installGUI(src, l, out); err != nil {
		return err
	}
	if err := syncDir(filepath.Join(src, "data"), l.Data); err != nil {
		return fmt.Errorf("installing the data: %w", err)
	}
	fmt.Fprintf(out, "Installed the shipped data in %s\n", l.Data)
	if l.Link != "" {
		if err := linkShell(l); err != nil {
			fmt.Fprintf(out, "Could not link %s: %v\n", l.Link, err)
		} else {
			fmt.Fprintf(out, "Linked %s (make sure %s is on your PATH)\n", l.Link, filepath.Dir(l.Link))
		}
	}
	return nil
}

// placeFile copies src to dst through a temporary file beside dst, then
// renames it into place. On Windows a running dst can't be replaced but can
// be renamed: it is moved to dst.old first.
func placeFile(src, dst string, perm fs.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp, err := os.CreateTemp(filepath.Dir(dst), "."+filepath.Base(dst)+"-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := io.Copy(tmp, in); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmp.Name(), perm); err != nil {
		return err
	}
	if runtime.GOOS == "windows" {
		if _, err := os.Stat(dst); err == nil {
			old := dst + ".old"
			os.Remove(old)
			if err := os.Rename(dst, old); err != nil {
				return err
			}
		}
	}
	return os.Rename(tmp.Name(), dst)
}

// syncDir copies every file under src to the same place under dst,
// replacing files of the same name and leaving the others. A missing src
// copies nothing.
func syncDir(src, dst string) error {
	if _, err := os.Stat(src); errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	return filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, p)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		if !d.Type().IsRegular() {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		return placeFile(p, target, info.Mode().Perm()|0o644)
	})
}

// linkShell points l.Link at the installed shell, replacing an older link
// but never a file that isn't one.
func linkShell(l Layout) error {
	if err := os.MkdirAll(filepath.Dir(l.Link), 0o755); err != nil {
		return err
	}
	target := filepath.Join(l.App, Exe("macondo"))
	if fi, err := os.Lstat(l.Link); err == nil {
		if fi.Mode()&fs.ModeSymlink == 0 {
			return fmt.Errorf("%s exists and isn't a link", l.Link)
		}
		if err := os.Remove(l.Link); err != nil {
			return err
		}
	}
	return os.Symlink(target, l.Link)
}

// CleanOld removes binaries a Windows update moved aside (.old), once
// they no longer run.
func CleanOld(l Layout) {
	for _, b := range append(Binaries(), GUIFile()) {
		os.RemoveAll(filepath.Join(l.App, b+".old"))
	}
}

// MoveData moves the data folder old to dst (which mustn't exist): a
// rename on the same disk, else a copy, old then left in place. copied
// says which.
func MoveData(old, dst string) (copied bool, err error) {
	if _, err := os.Stat(dst); err == nil {
		return false, fmt.Errorf("%s already exists", dst)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return false, err
	}
	if err := os.Rename(old, dst); err == nil {
		return false, nil
	}
	// Another disk: copy, through a temporary name so that dst is never
	// half there.
	tmp := dst + ".partial"
	os.RemoveAll(tmp)
	if err := syncDir(old, tmp); err != nil {
		os.RemoveAll(tmp)
		return false, err
	}
	return true, os.Rename(tmp, dst)
}
