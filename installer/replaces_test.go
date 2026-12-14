//go:build !windows

package installer

import (
	"os"
	"os/exec"
	"strconv"
	"testing"
	"time"

	"github.com/matryer/is"
)

// An app started to replace another waits for it to quit, up to the
// limit; one started otherwise doesn't wait.
func TestWaitReplaced(t *testing.T) {
	is := is.New(t)
	old := exec.Command("sleep", "1")
	is.NoErr(old.Start())
	go old.Wait() // reaped when it quits (a zombie still answers signal 0)
	t.Setenv(ReplacesEnv, strconv.Itoa(old.Process.Pid))
	start := time.Now()
	WaitReplaced(10 * time.Second)
	waited := time.Since(start)
	is.True(waited > 500*time.Millisecond) // until it quit
	is.True(waited < 5*time.Second)
	is.Equal(os.Getenv(ReplacesEnv), "") // not passed on

	// One that doesn't quit: the limit.
	stays := exec.Command("sleep", "30")
	is.NoErr(stays.Start())
	defer stays.Process.Kill()
	t.Setenv(ReplacesEnv, strconv.Itoa(stays.Process.Pid))
	start = time.Now()
	WaitReplaced(300 * time.Millisecond)
	is.True(time.Since(start) < 2*time.Second)

	// Started otherwise: at once.
	t.Setenv(ReplacesEnv, "")
	start = time.Now()
	WaitReplaced(10 * time.Second)
	is.True(time.Since(start) < 100*time.Millisecond)
}
