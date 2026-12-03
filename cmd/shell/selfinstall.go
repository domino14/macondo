package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/domino14/macondo/installer"
)

// offerInstall is what a release does when it runs from where it was
// unpacked (double-clicked in the download folder) rather than installed:
// installs itself for the user, on a yes, or starts the installed copy
// when that is this version or a newer one. It returns the installed shell
// to start in place of this process, or "" to run from here. ask is nil
// when no one is at a terminal: then it only says how to install.
// installedVersion is the installed shell's version ("" if unknown).
func offerInstall(src, version string, l installer.Layout, installedVersion func() string,
	ask func(string) string, out io.Writer) string {
	if !installer.IsRelease(version) || l.Runs() || fromCheckout(src) {
		return ""
	}
	shell := filepath.Join(l.App, installer.Exe("macondo"))
	installed := l.Installed()
	if ask == nil {
		if !installed {
			fmt.Fprintf(out, "To install Macondo for your user (in %s): %s install\n", l.App,
				filepath.Join(src, installer.Exe("macondo")))
		}
		return ""
	}
	replace := false
	if installed {
		iv := installedVersion()
		if newer, err := installer.Newer(version, iv); err == nil && !newer {
			// The installed copy is this version or a newer one: start it.
			fmt.Fprintf(out, "Starting the installed Macondo (%s, in %s).\n", iv, l.App)
			return shell
		}
		if iv == "" {
			iv = "another version"
		}
		if !yes(ask(fmt.Sprintf("Macondo %s is installed in %s.\nReplace it with this version, %s? [Y/n] ", iv, l.App, version))) {
			return ""
		}
		replace = true
	} else if !yes(ask(fmt.Sprintf("Install Macondo %s for your user, in %s? [Y/n] ", version, l.App))) {
		fmt.Fprintf(out, "Running it from here. To install it later: %s install\n",
			filepath.Join(src, installer.Exe("macondo")))
		return ""
	}
	if err := installer.Install(src, l, replace, out); err != nil {
		fmt.Fprintf(out, "Could not install Macondo: %v. Running it from here.\n", err)
		return ""
	}
	fmt.Fprintf(out, "Macondo is installed. %s\n", nextTime(src, l))
	return shell
}

// fromCheckout reports whether a program in dir was built in a git
// checkout (its bin/, or the checkout itself): a developer's build, which
// names a release when the checkout is at its tag, and is never installed.
func fromCheckout(dir string) bool {
	for _, d := range []string{dir, filepath.Dir(dir)} {
		if _, err := os.Stat(filepath.Join(d, ".git")); err == nil {
			return true
		}
	}
	return false
}

// nextTime says how to start the installed Macondo later.
func nextTime(src string, l installer.Layout) string {
	shell := filepath.Join(l.App, installer.Exe("macondo"))
	here := filepath.Join(src, installer.Exe("macondo"))
	switch runtime.GOOS {
	case "linux":
		return fmt.Sprintf("Next time, type macondo in a terminal (it is linked from %s), or open %s.", l.Link, shell)
	default:
		return fmt.Sprintf("Next time, open %s, or this download's %s again: it starts the installed copy.", shell, here)
	}
}

// yes: an answer that isn't no (empty is yes).
func yes(answer string) bool {
	a := strings.ToLower(strings.TrimSpace(answer))
	return a != "n" && a != "no"
}
