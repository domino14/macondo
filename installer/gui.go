package installer

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/domino14/macondo/internal/nowindow"
)

// The app (the GUI) is a program on Linux and Windows, beside the shell
// and the engine in a release (an older one may not have it), installed
// with them and put where the system's menus find it. On macOS it is the
// app bundle Macondo.app, which holds the shell and the engine.

// GUIFile is the app's file in a release and in an installation:
// macondo-gui (macondo-gui.exe), or the bundle Macondo.app on macOS.
func GUIFile() string {
	if goos == "darwin" {
		return "Macondo.app"
	}
	return Exe("macondo-gui")
}

// GUI is the installed app's program.
func (l Layout) GUI() string {
	return filepath.Join(l.Bin(), Exe("macondo-gui"))
}

// ReleaseDir is the folder of the release a program runs from: the folder
// it is in, or for the app in a macOS bundle, the folder the bundle is in.
func ReleaseDir(exe string) string {
	dir := filepath.Dir(exe)
	if bundle, ok := strings.CutSuffix(dir, filepath.Join(".app", "Contents", "MacOS")); ok {
		return filepath.Dir(bundle + ".app")
	}
	return dir
}

// FromCheckout reports whether a program in dir was built in a git
// checkout (its bin/, or the checkout itself): a developer's build, which
// names a release when the checkout is at its tag, and is never installed.
func FromCheckout(dir string) bool {
	for _, d := range []string{dir, filepath.Dir(dir)} {
		if _, err := os.Stat(filepath.Join(d, ".git")); err == nil {
			return true
		}
	}
	return false
}

// installGUI installs the release's app, if it has one, and adds it to the
// system's menus: on Windows a Start menu shortcut; on Linux the app adds
// its own desktop entry when it first starts.
func installGUI(src string, l Layout, out io.Writer) error {
	from := filepath.Join(src, GUIFile())
	fi, err := os.Stat(from)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	to := filepath.Join(l.App, GUIFile())
	if fi.IsDir() {
		err = replaceDir(from, to)
	} else {
		err = placeFile(from, to, 0o755)
	}
	if err != nil {
		return fmt.Errorf("installing the app: %w", err)
	}
	fmt.Fprintf(out, "Installed the app in %s\n", to)
	if where, err := addToMenus(l); err != nil {
		fmt.Fprintf(out, "Could not add the app to the system's menus: %v\n", err)
	} else if where != "" {
		fmt.Fprintf(out, "Added the app to %s\n", where)
	}
	return nil
}

// replaceDir puts a copy of the folder src at dst in one rename, the old
// one moved aside and then removed: a running app keeps its files.
func replaceDir(src, dst string) error {
	tmp, old := dst+".new", dst+".old"
	os.RemoveAll(tmp)
	if err := syncDir(src, tmp); err != nil {
		os.RemoveAll(tmp)
		return err
	}
	os.RemoveAll(old)
	if _, err := os.Stat(dst); err == nil {
		if err := os.Rename(dst, old); err != nil {
			os.RemoveAll(tmp)
			return err
		}
	}
	if err := os.Rename(tmp, dst); err != nil {
		return err
	}
	os.RemoveAll(old)
	return nil
}

// addToMenus puts the installed app where the system lists apps, and
// says where ("" where the app does it itself).
func addToMenus(l Layout) (string, error) {
	if goos == "windows" {
		dir := filepath.Join(os.Getenv("APPDATA"), "Microsoft", "Windows", "Start Menu", "Programs")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", err
		}
		return "the Start menu", shortcut(filepath.Join(dir, "Macondo.lnk"), l.GUI(), l.App)
	}
	return "", nil
}

// shortcut writes a Windows shortcut (.lnk) to target, through the
// shell's own COM object (WScript.Shell), from PowerShell.
func shortcut(lnk, target, dir string) error {
	q := func(s string) string { return "'" + strings.ReplaceAll(s, "'", "''") + "'" }
	script := fmt.Sprintf("$s = (New-Object -ComObject WScript.Shell).CreateShortcut(%s); $s.TargetPath = %s; $s.WorkingDirectory = %s; $s.Save()",
		q(lnk), q(target), q(dir))
	cmd := exec.Command("powershell", "-NoProfile", "-NonInteractive", "-Command", script)
	nowindow.Hide(cmd)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("%w: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}
