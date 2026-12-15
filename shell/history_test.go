package shell

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/matryer/is"
)

func TestHistoryFile(t *testing.T) {
	is := is.New(t)
	is.Equal(historyFile(""), "")
	dir := filepath.Join(t.TempDir(), "macondo")
	path := historyFile(dir)
	is.Equal(path, filepath.Join(dir, "shell-history"))
	// One left readable by all is made the user's alone.
	is.NoErr(os.Chmod(path, 0o644))
	is.Equal(historyFile(dir), path)
	if runtime.GOOS != "windows" {
		fi, err := os.Stat(path)
		is.NoErr(err)
		is.Equal(fi.Mode().Perm(), os.FileMode(0o600))
	}
}

func TestKeepInHistory(t *testing.T) {
	is := is.New(t)
	sc := &ShellController{aliases: map[string]string{"key": "setconfig openai-api-key"}}
	is.True(sc.keepInHistory("sim -plies 3"))
	is.True(sc.keepInHistory("setconfig openai-model gpt-5"))
	is.True(!sc.keepInHistory("setconfig gemini-api-key AIzaSecret"))
	is.True(!sc.keepInHistory("setconfig   woogles-api-key  abc"))
	is.True(!sc.keepInHistory("key sk-secret"))
	// Only the config's keys: a word that merely ends so is kept.
	is.True(sc.keepInHistory("note my-api-key"))
}
