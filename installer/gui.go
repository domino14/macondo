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
// says where ("" where the app does it itself): on Windows the Start
// menu, and Explorer's Open with for GCG and CGP files.
func addToMenus(l Layout) (string, error) {
	if goos == "windows" {
		dir := filepath.Join(os.Getenv("APPDATA"), "Microsoft", "Windows", "Start Menu", "Programs")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", err
		}
		if err := shortcut(filepath.Join(dir, "Macondo.lnk"), l.GUI(), l.App); err != nil {
			return "", err
		}
		if err := registerFileTypes(l.GUI()); err != nil {
			return "the Start menu", fmt.Errorf("the app is in the Start menu, but GCG and CGP files don't open with it: %w", err)
		}
		return "the Start menu, and to Open with for GCG and CGP files", nil
	}
	return "", nil
}

// fileTypes are the files the app opens on Windows: their extension, the
// app's name for the type (its ProgID), and the type's description.
var fileTypes = [][3]string{
	{".gcg", "Macondo.gcg", "GCG game"},
	{".cgp", "Macondo.cgp", "CGP position"},
}

// registerFileTypes makes the app at exe one that opens GCG and CGP files,
// in the user's own registry (no administrator): listed in Explorer's
// Open with, and opening them on a double-click where no other app does.
// Installed again (an update, the app moved), it says where the app is now.
func registerFileTypes(exe string) error {
	for _, args := range fileTypeCommands(exe, defaultFree) {
		cmd := exec.Command("reg", args...)
		nowindow.Hide(cmd)
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("reg %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(string(out)))
		}
	}
	return nil
}

// fileTypeCommands are reg's commands for registerFileTypes: each type's
// ProgID (its description, the app's icon, and the command that opens a
// file, "exe" "%1"), listed among those that open the extension; and the
// extension's default, where free says no other app has it.
func fileTypeCommands(exe string, free func(ext, progID string) bool) [][]string {
	const classes = `HKCU\Software\Classes\`
	var out [][]string
	for _, t := range fileTypes {
		ext, id, desc := t[0], t[1], t[2]
		out = append(out,
			[]string{"add", classes + id, "/ve", "/d", desc, "/f"},
			[]string{"add", classes + id + `\DefaultIcon`, "/ve", "/d", `"` + exe + `",0`, "/f"},
			[]string{"add", classes + id + `\shell\open\command`, "/ve", "/d", `"` + exe + `" "%1"`, "/f"},
			[]string{"add", classes + ext + `\OpenWithProgids`, "/v", id, "/t", "REG_NONE", "/f"},
		)
		if free(ext, id) {
			out = append(out, []string{"add", classes + ext, "/ve", "/d", id, "/f"})
		}
	}
	return out
}

// defaultFree is whether no other app opens files of ext by default (in
// the user's registry or the machine's: HKCR is both), or this one does.
func defaultFree(ext, progID string) bool {
	cmd := exec.Command("reg", "query", `HKCR\`+ext, "/ve")
	nowindow.Hide(cmd)
	out, err := cmd.Output()
	if err != nil {
		return true // no key
	}
	for _, line := range strings.Split(string(out), "\n") {
		f := strings.Fields(line)
		// "    (Default)    REG_SZ    Some.ProgID"
		if len(f) >= 3 && strings.HasPrefix(f[1], "REG_") {
			v := strings.Join(f[2:], " ")
			return v == "" || v == progID || strings.Contains(v, "value not set")
		}
	}
	return true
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
