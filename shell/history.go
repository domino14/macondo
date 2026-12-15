package shell

import (
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/domino14/macondo/config"
)

// historyFile is where the shell keeps the lines typed in it: Macondo's
// config folder, readable by the user only ("" with no folder: no history
// kept). It was /tmp/readline.tmp, a path every user of a computer shares,
// made readable by all.
func historyFile(dir string) string {
	if dir == "" {
		return ""
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return ""
	}
	path := filepath.Join(dir, "shell-history")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDONLY, 0o600)
	if err != nil {
		return ""
	}
	f.Close()
	// One made before, by readline, is readable by all.
	if err := os.Chmod(path, 0o600); err != nil {
		return ""
	}
	return path
}

// keepInHistory is whether a line typed goes to the history: not one that
// sets an API key (setconfig gemini-api-key ..., an alias's included).
func (sc *ShellController) keepInHistory(line string) bool {
	fields := strings.Fields(line)
	if len(fields) > 0 {
		if a, ok := sc.aliases[fields[0]]; ok {
			fields = append(strings.Fields(a), fields[1:]...)
		}
	}
	return !slices.ContainsFunc(fields, isAPIKey)
}

// isAPIKey is whether a word names one of the config's API keys.
func isAPIKey(w string) bool {
	return strings.HasSuffix(w, "-api-key") && slices.Contains(config.Keys, w)
}
