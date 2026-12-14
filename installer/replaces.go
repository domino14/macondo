package installer

import (
	"os"
	"strconv"
	"time"
)

// ReplacesEnv names, in the environment of an app StartGUI starts, the
// process id of the app it replaces: the one that started it, which quits
// next (after an update). The app runs as one instance (the desktop's
// single-instance lock), so the new one waits for the old to be gone
// before it takes the lock; otherwise it would find the old one running,
// hand it its arguments and quit, and no app would be left.
const ReplacesEnv = "MACONDO_REPLACES"

// WaitReplaced waits, in an app StartGUI started, for the app it replaces
// to quit, up to limit (an app asked to quit may not: changes it holds
// unsaved, its user cancelling). Nothing for an app started otherwise.
func WaitReplaced(limit time.Duration) {
	v := os.Getenv(ReplacesEnv)
	_ = os.Unsetenv(ReplacesEnv)
	pid, err := strconv.Atoi(v)
	if err != nil || pid <= 0 || pid == os.Getpid() {
		return
	}
	for end := time.Now().Add(limit); alive(pid) && time.Now().Before(end); {
		time.Sleep(100 * time.Millisecond)
	}
}

// replacing is the environment of an app started to replace this one.
func replacing() []string {
	return append(os.Environ(), ReplacesEnv+"="+strconv.Itoa(os.Getpid()))
}
