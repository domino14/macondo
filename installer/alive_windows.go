//go:build windows

package installer

import "syscall"

const (
	processQueryLimitedInformation = 0x1000
	stillActive                    = 259
)

// alive is whether process pid is running: it opens, and has no exit code
// yet.
func alive(pid int) bool {
	h, err := syscall.OpenProcess(processQueryLimitedInformation, false, uint32(pid))
	if err != nil {
		return false
	}
	defer syscall.CloseHandle(h)
	var code uint32
	if err := syscall.GetExitCodeProcess(h, &code); err != nil {
		return false
	}
	return code == stillActive
}
