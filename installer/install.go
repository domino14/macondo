package installer

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// ErrInstalled means Macondo is already installed there: update it, or
// install with replace.
var ErrInstalled = errors.New("macondo is already installed")

// Install copies a release, unpacked in src (the binaries, the app if it
// has one, scripts/ and data/; on macOS the app bundle Macondo.app, which
// holds them all), into the layout: the program into l.App, the shipped
// data files into l.Data (the downloads and the user's own files there are
// left alone), and on Linux links to the shell and the app in
// ~/.local/bin (macondo, macondo-gui). Without
// replace an existing installation is an error (ErrInstalled). Binaries
// are replaced by renaming, never written over, so a running copy keeps
// working; on Windows the running one is moved aside (.old, removed by
// CleanOld on a later start). Progress goes to out.
func Install(src string, l Layout, replace bool, out io.Writer) error {
	if l.Installed() && !replace {
		return ErrInstalled
	}
	var err error
	if goos == "darwin" {
		err = installBundle(src, l, out)
	} else {
		err = installProgram(src, l, out)
	}
	if err != nil {
		return err
	}
	if err := syncDir(ShippedData(src), l.Data); err != nil {
		return fmt.Errorf("installing the data: %w", err)
	}
	markData(l.Data)
	fmt.Fprintf(out, "Installed the shipped data in %s\n", l.Data)
	if l.Link != "" {
		if err := link(l.Link, l.Shell()); err != nil {
			fmt.Fprintf(out, "Could not link %s: %v\n", l.Link, err)
		} else {
			fmt.Fprintf(out, "Linked %s (make sure %s is on your PATH)\n", l.Link, filepath.Dir(l.Link))
		}
	}
	// The app beside it, where it's installed: a terminal or a launcher
	// that reads the PATH (dmenu, say) starts it as macondo-gui.
	if gl := l.GUILink(); gl != "" {
		if _, err := os.Stat(l.GUI()); err == nil {
			if err := link(gl, l.GUI()); err != nil {
				fmt.Fprintf(out, "Could not link %s: %v\n", gl, err)
			} else {
				fmt.Fprintf(out, "Linked %s\n", gl)
			}
		}
	}
	return nil
}

// installProgram installs the binaries, the shipped scripts and the app
// (Linux, Windows).
func installProgram(src string, l Layout, out io.Writer) error {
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
	// The installed version, for InstalledVersion; one that can't be
	// told is none.
	mark := filepath.Join(l.App, programMark)
	if Version != "" {
		if err := os.WriteFile(mark, []byte(Version+"\n"), 0o644); err != nil {
			return fmt.Errorf("installing the version file: %w", err)
		}
	} else {
		os.Remove(mark)
	}
	fmt.Fprintf(out, "Installed the program in %s\n", l.App)
	return installGUI(src, l, out)
}

// installBundle puts the release's Macondo.app in the layout's
// Applications folder (macOS), in place of an older one, unless it is
// that one. The copy has none of the download's quarantine, so macOS
// opens it without asking again and doesn't run it from a temporary
// copy. Older releases installed the shell and the engine in
// ~/Library/Application Support/Macondo/app; they are retired.
func installBundle(src string, l Layout, out io.Writer) error {
	from := filepath.Join(src, "Macondo.app")
	for _, b := range Binaries() {
		if _, err := os.Stat(filepath.Join(from, "Contents", "MacOS", b)); err != nil {
			return fmt.Errorf("%s is not a Macondo release: no Macondo.app with %s", src, b)
		}
	}
	to := filepath.Join(l.App, "Macondo.app")
	a, _ := filepath.EvalSymlinks(from)
	b, _ := filepath.EvalSymlinks(to)
	if a == "" || a != b {
		if err := os.MkdirAll(l.App, 0o755); err != nil {
			return err
		}
		if err := replaceDir(from, to); err != nil {
			return fmt.Errorf("installing Macondo.app: %w", err)
		}
	}
	fmt.Fprintf(out, "Installed Macondo in %s\n", to)
	retireOldProgram(l, out)
	return nil
}

// retireOldProgram retires the program folder older releases installed on
// macOS (beside the data): its engine, scripts and app go, and its shell
// becomes a link to the installed one, for those who start it by that
// path (and for an older release's update, which restarts it there). A
// link to its app in ~/Applications goes too.
func retireOldProgram(l Layout, out io.Writer) {
	old := filepath.Join(filepath.Dir(l.Data), "app")
	shell := filepath.Join(old, "macondo")
	fi, err := os.Lstat(shell)
	if err != nil || fi.Mode()&fs.ModeSymlink != 0 {
		return
	}
	for _, f := range []string{"macondo-zig", "Macondo.app", "scripts"} {
		os.RemoveAll(filepath.Join(old, f))
	}
	if err := os.Remove(shell); err == nil {
		os.Symlink(l.Shell(), shell)
	}
	if home, err := os.UserHomeDir(); err == nil {
		link := filepath.Join(home, "Applications", "Macondo.app")
		if target, err := os.Readlink(link); err == nil && strings.HasPrefix(target, old) {
			os.Remove(link)
		}
	}
	fmt.Fprintf(out, "Retired the older installation in %s\n", old)
}

// ShippedData is the data folder of a release unpacked in src: data/, or
// on macOS the app bundle's Contents/Resources/data.
func ShippedData(src string) string {
	bundled := filepath.Join(src, "Macondo.app", "Contents", "Resources", "data")
	if fi, err := os.Stat(bundled); err == nil && fi.IsDir() {
		return bundled
	}
	return filepath.Join(src, "data")
}

// The file in the data directory that names the release whose shipped
// data it has.
const dataMark = ".macondo-version"

// markData notes in the data directory that it has the running
// version's shipped data.
func markData(data string) {
	if Version != "" {
		os.WriteFile(filepath.Join(data, dataMark), []byte(Version+"\n"), 0o644)
	}
}

// SyncData copies the shipped data of the release unpacked in src (the
// running one) into the data directory when that doesn't have this
// version's: an app that runs without being installed (from the disk
// image, or where it was unpacked) has its letter distributions and
// strategy files too. A release never copies over a newer release's; a
// test build (a CI build between releases) copies whenever its version
// differs; a build in a git checkout copies nothing (it uses the
// checkout's data). It says whether it copied.
func SyncData(src string, l Layout) (bool, error) {
	shipped := ShippedData(src)
	if Version == "" || FromCheckout(src) {
		return false, nil
	}
	if fi, err := os.Stat(shipped); err != nil || !fi.IsDir() {
		return false, nil
	}
	if b, err := os.ReadFile(filepath.Join(l.Data, dataMark)); err == nil {
		had := strings.TrimSpace(string(b))
		if had == Version {
			return false, nil
		}
		if IsRelease(Version) && IsRelease(had) {
			if newer, err := Newer(Version, had); err == nil && !newer {
				return false, nil
			}
		}
	}
	if err := syncDir(shipped, l.Data); err != nil {
		return false, err
	}
	markData(l.Data)
	return true, nil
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

// link points the link at path at target, replacing an older link
// but never a file that isn't one.
func link(path, target string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if fi, err := os.Lstat(path); err == nil {
		if fi.Mode()&fs.ModeSymlink == 0 {
			return fmt.Errorf("%s exists and isn't a link", path)
		}
		if err := os.Remove(path); err != nil {
			return err
		}
	}
	return os.Symlink(target, path)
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
