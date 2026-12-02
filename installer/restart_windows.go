//go:build windows

package installer

import (
	"errors"
	"os"
	"os/exec"
)

// Restart runs the shell at exe in this console, with the same arguments,
// and exits with its status when it ends (Windows has no exec in place).
func Restart(exe string) error {
	cmd := exec.Command(exe, os.Args[1:]...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	err := cmd.Run()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		os.Exit(exit.ExitCode())
	}
	if err != nil {
		return err
	}
	os.Exit(0)
	return nil
}
