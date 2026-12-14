//go:build !windows

package installer

import (
	"os/exec"
	"runtime"
	"syscall"
)

// StartGUI starts the installed app on its own, for this one to quit:
// on macOS by its bundle, as Finder starts it.
func StartGUI(l Layout) error {
	cmd := exec.Command(l.GUI())
	if runtime.GOOS == "darwin" {
		cmd = exec.Command("open", "-n", l.App+"/Macondo.app")
	}
	cmd.Env = replacing() // open passes no environment: macOS has no lock to wait for
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	return cmd.Start()
}
