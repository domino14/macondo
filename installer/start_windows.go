//go:build windows

package installer

import "os/exec"

// StartGUI starts the installed app on its own, for this one to quit.
func StartGUI(l Layout) error {
	cmd := exec.Command(l.GUI())
	cmd.Env = replacing()
	return cmd.Start()
}
