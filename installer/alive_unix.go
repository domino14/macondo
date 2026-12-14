//go:build !windows

package installer

import (
	"errors"
	"syscall"
)

// alive is whether process pid is running: signal 0 checks, sending none
// (EPERM: it runs, as another user).
func alive(pid int) bool {
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
