package config

import "testing"

// A release's Windows zip has macondo-zig.exe beside macondo.exe.
func TestEngineFile(t *testing.T) {
	for goos, want := range map[string]string{
		"windows": "macondo-zig.exe",
		"linux":   "macondo-zig",
		"darwin":  "macondo-zig",
	} {
		if got := engineFile(goos); got != want {
			t.Errorf("%s: %s, want %s", goos, got, want)
		}
	}
}
