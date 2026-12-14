//go:build !js

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"
)

// A second start's file: absolute as given, relative made absolute from
// where that start ran (if it's there), other sources as they are.
func TestGivenFile(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	is.NoErr(os.WriteFile(filepath.Join(dir, "game.gcg"), []byte("#player1 a a\n"), 0o600))
	is.Equal(givenFile([]string{"macondo-gui"}, dir), "")
	is.Equal(givenFile([]string{"macondo-gui", "game.gcg"}, dir), filepath.Join(dir, "game.gcg"))
	abs := filepath.Join(dir, "game.gcg")
	is.Equal(givenFile([]string{"macondo-gui", abs}, "/elsewhere"), abs)
	is.Equal(givenFile([]string{"macondo-gui", "woog:AbCdEfGh"}, dir), "woog:AbCdEfGh")
	is.Equal(givenFile([]string{"macondo-gui", "https://woogles.io/game/AbCdEfGh"}, dir), "https://woogles.io/game/AbCdEfGh")
}
