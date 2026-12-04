//go:build !linux

package main

// installDesktopEntry: Windows and macOS take an app's name and icon from
// the program itself.
func installDesktopEntry() error { return nil }
