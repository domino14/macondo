//go:build !windows

// Package nowindow starts console programs without a console window.
package nowindow

import "os/exec"

// Hide makes cmd start without a console window: only Windows opens one,
// so elsewhere it does nothing.
func Hide(cmd *exec.Cmd) {}
