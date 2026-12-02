//go:build !windows

package installer

import (
	"os"
	"syscall"
)

// Restart replaces this process with the shell at exe, given the same
// arguments.
func Restart(exe string) error {
	return syscall.Exec(exe, append([]string{exe}, os.Args[1:]...), os.Environ())
}
