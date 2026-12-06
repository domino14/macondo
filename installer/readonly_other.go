//go:build !darwin

package installer

// readOnlyVolume: only macOS asks (its disk images).
var readOnlyVolume = func(string) bool { return false }
