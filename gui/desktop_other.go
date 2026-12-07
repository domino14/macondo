//go:build !linux || server

package main

// installDesktopEntry: Windows and macOS take an app's name and icon from
// the program itself; a server build (a browser's page, for tests) has no
// window to name, and leaves the desktop's entry to the app.
func installDesktopEntry() error { return nil }

// keepDMABufRenderer: only WebKitGTK has the DMA-BUF renderer Wails turns
// off (see the Linux one).
func keepDMABufRenderer() {}
