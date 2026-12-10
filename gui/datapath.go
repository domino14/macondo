package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
)

// setDataPath sets the app's data path and says what is wrong with it, ""
// if nothing: the problem is shown when the app starts and given for any
// search instead of the engine's error. The data path is, in order:
//
//   - data-path (the config or MACONDO_DATA_PATH), if set and a folder
//     that is there ("./" in it from the program's folder);
//   - a data folder beside the program, Macondo's (with letter
//     distributions, lexica or strategy in it), as a release unpacks; or in
//     a git checkout, the checkout's data/ (the program in its bin/);
//   - the per-user data directory (installer.DefaultLayout), which gets the
//     shipped data of the release the program runs from if it hasn't had
//     it (an app run before it is installed, as from the macOS disk image).
//
// Never a data folder in the folder the app was started from: it can be
// anything (and was: a Windows user's, started from such a folder, got
// "data-not-found letterdistributions/english").
func setDataPath(cfg *config.Config, exe string, layout func() (installer.Layout, error)) string {
	use := func(p string) string {
		if abs, err := filepath.Abs(p); err == nil {
			p = abs
		}
		cfg.Set(config.ConfigDataPath, p)
		log.Info().Str("data-path", p).Msg("data path")
		return dataProblem(p, exe)
	}
	dir := filepath.Dir(exe)
	explicit := os.Getenv("MACONDO_DATA_PATH") != "" || cfg.InConfig(config.ConfigDataPath)
	if p := cfg.GetString(config.ConfigDataPath); explicit && p != "" {
		if strings.HasPrefix(p, "./") {
			p = filepath.Join(dir, p)
		}
		if isDir(p) {
			return use(p)
		}
		log.Warn().Str("data-path", p).Msg("the data-path isn't there; looking elsewhere")
	}
	if d := filepath.Join(dir, "data"); macondoData(d) {
		return use(d)
	}
	if installer.FromCheckout(dir) {
		if d := filepath.Join(filepath.Dir(dir), "data"); macondoData(d) {
			return use(d)
		}
	}
	l, err := layout()
	if err != nil {
		log.Err(err).Msg("no per-user data directory")
		return dataProblem("", exe)
	}
	if err := os.MkdirAll(l.Data, 0o755); err != nil {
		log.Err(err).Str("dir", l.Data).Msg("could not make the data directory")
	}
	if _, err := installer.SyncData(installer.ReleaseDir(exe), l); err != nil {
		log.Warn().Err(err).Msg("could not copy the shipped data")
	}
	return use(l.Data)
}

// macondoData says whether d looks like Macondo's data folder.
func macondoData(d string) bool {
	for _, sub := range []string{"letterdistributions", "lexica", "strategy"} {
		if isDir(filepath.Join(d, sub)) {
			return true
		}
	}
	return false
}

func isDir(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.IsDir()
}

// dataProblem is what keeps the app from working with the data in dp, ""
// if nothing: no letter distributions there. Run from inside a zip, as
// Windows lets a program be (it copies some of the zip's files to a
// temporary folder, not all), the answer is to unzip it.
func dataProblem(dp, exe string) string {
	if dp != "" {
		if entries, err := os.ReadDir(filepath.Join(dp, "letterdistributions")); err == nil {
			for _, e := range entries {
				if e.Type().IsRegular() {
					return ""
				}
			}
		}
	}
	if fromZip(exe) {
		return "Macondo is running from inside its zip file, so it can't find its data. " +
			"Right-click the zip file, choose Extract All, and start Macondo from the folder that makes."
	}
	return fmt.Sprintf("Macondo can't find its data (the letter distributions, in %s). "+
		"Unzip the whole Macondo download and start Macondo from the unzipped folder.",
		filepath.Join(dp, "letterdistributions"))
}

// The temporary folder Windows Explorer runs a program in a zip from:
// Temp1_<the zip's name>.
var zipTemp = regexp.MustCompile(`(?i)^temp\d+_.+\.zip$`)

// fromZip says whether exe was run from inside a zip.
func fromZip(exe string) bool {
	for d := filepath.Dir(exe); ; d = filepath.Dir(d) {
		if zipTemp.MatchString(filepath.Base(d)) {
			return true
		}
		if filepath.Dir(d) == d {
			return false
		}
	}
}
