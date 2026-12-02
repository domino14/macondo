package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/installer"
)

// setDataPath sets the shell's data path: data-path (the config, or
// MACONDO_DATA_PATH) when it names a folder that is there; else a git
// checkout's data/ when the shell runs from one (left where it is); else
// the per-user data directory (installer.DefaultLayout). When that doesn't
// exist yet but old data does (a data/ beside the executable, as releases
// used to unpack), an interactive shell offers once to move it there;
// declined, the old folder becomes data-path, saved with save. ask reads
// the answer, nil when the shell isn't interactive (it then uses the old
// folder).
func setDataPath(cfg *config.Config, exPath string, layout installer.Layout, ask func(prompt string) string, save func() error, out io.Writer) {
	use := func(p string) {
		abs, err := filepath.Abs(p)
		if err == nil {
			p = abs
		}
		cfg.Set(config.ConfigDataPath, p)
		log.Info().Str("data-path", p).Msg("data path")
	}
	explicit := os.Getenv("MACONDO_DATA_PATH") != "" || cfg.InConfig(config.ConfigDataPath)
	if p := cfg.GetString(config.ConfigDataPath); explicit && p != "" {
		if strings.HasPrefix(p, "./") {
			p = filepath.Join(exPath, p)
		}
		if isDir(p) {
			use(p)
			return
		}
		fmt.Fprintf(out, "The data-path %s isn't there; using %s.\n", p, layout.Data)
	}
	old := oldDataDir(exPath)
	if old != "" && inCheckout(old) {
		use(old)
		return
	}
	if isDir(layout.Data) || old == "" {
		if err := os.MkdirAll(layout.Data, 0o755); err != nil {
			log.Err(err).Str("dir", layout.Data).Msg("could not make the data directory")
		}
		use(layout.Data)
		return
	}
	if ask == nil {
		fmt.Fprintf(out, "Using the data in %s. Start Macondo in a terminal to move it to %s.\n", old, layout.Data)
		use(old)
		return
	}
	answer := ask(fmt.Sprintf("Macondo now keeps its data (lexica, nets, your files) in %s.\nMove it there from %s? [Y/n] ", layout.Data, old))
	if a := strings.ToLower(strings.TrimSpace(answer)); a == "n" || a == "no" {
		cfg.Set(config.ConfigDataPath, old)
		if err := save(); err != nil {
			fmt.Fprintf(out, "Could not save data-path %s in the config: %v\n", old, err)
		} else {
			fmt.Fprintf(out, "Kept %s (it is now data-path in the config).\n", old)
		}
		use(old)
		return
	}
	copied, err := installer.MoveData(old, layout.Data)
	if err != nil {
		fmt.Fprintf(out, "Could not move the data: %v. Using %s.\n", err, old)
		use(old)
		return
	}
	if copied {
		fmt.Fprintf(out, "Copied the data to %s; %s can be deleted.\n", layout.Data, old)
	} else {
		fmt.Fprintf(out, "Moved the data to %s.\n", layout.Data)
	}
	use(layout.Data)
}

// oldDataDir is a data folder of the old layout, "" if none: data/
// beside the executable (as releases unpacked), or above it in a git
// checkout (its bin/). Only a folder that looks like Macondo's data
// (letterdistributions/, lexica/ or strategy/ in it) counts: a data/
// further up (~/data) could be anything.
func oldDataDir(exPath string) string {
	for _, dir := range []string{exPath, filepath.Dir(exPath)} {
		d := filepath.Join(dir, "data")
		if dir != exPath && !inCheckout(d) {
			continue
		}
		if macondoData(d) {
			return d
		}
	}
	return ""
}

func macondoData(d string) bool {
	for _, sub := range []string{"letterdistributions", "lexica", "strategy"} {
		if isDir(filepath.Join(d, sub)) {
			return true
		}
	}
	return false
}

// inCheckout says whether the data folder is a git checkout's.
func inCheckout(data string) bool {
	_, err := os.Stat(filepath.Join(filepath.Dir(data), ".git"))
	return err == nil
}

func isDir(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.IsDir()
}

// terminalAsk asks on the terminal (stdin), nil when stdin isn't one.
func terminalAsk() func(string) string {
	fi, err := os.Stdin.Stat()
	if err != nil || fi.Mode()&os.ModeCharDevice == 0 {
		return nil
	}
	r := bufio.NewReader(os.Stdin)
	return func(prompt string) string {
		fmt.Print(prompt)
		line, _ := r.ReadString('\n')
		return line
	}
}
