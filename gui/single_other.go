//go:build !linux && !js

package main

// lockable: Windows' lock (a named mutex) can always be had.
func lockable() bool { return true }
