//go:build windows

// Package nowindow starts console programs without a console window.
package nowindow

import (
	"os/exec"
	"syscall"
)

// createNoWindow is CREATE_NO_WINDOW: the process gets a console, so its
// standard handles work, but no window for it.
const createNoWindow = 0x08000000

// Hide makes cmd start without a console window. The app has no console,
// so Windows would otherwise open a new window for each console program
// it starts (the engine, the shell); a program started from a console
// gets no window of its own either way. cmd's standard handles work as
// before.
func Hide(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.HideWindow = true
	cmd.SysProcAttr.CreationFlags |= createNoWindow
}
