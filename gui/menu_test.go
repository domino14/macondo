//go:build !js

package main

import (
	"os"
	"regexp"
	"slices"
	"testing"

	"github.com/matryer/is"
)

// Every action a menu item sends is one the page handles, and every one
// listed is sent.
func TestMenuActions(t *testing.T) {
	is := is.New(t)
	src, err := os.ReadFile("menu.go")
	is.NoErr(err)
	app, err := os.ReadFile("frontend/src/App.tsx")
	is.NoErr(err)
	sent := map[string]bool{}
	for _, m := range regexp.MustCompile(`send\("([a-z-]+)"\)`).FindAllStringSubmatch(string(src), -1) {
		sent[m[1]] = true
	}
	for a := range sent {
		is.True(slices.Contains(menuActions, a)) // sent, not listed
	}
	for _, a := range menuActions {
		is.True(sent[a]) // listed, not sent
		if !regexp.MustCompile(`case "` + a + `":`).Match(app) {
			t.Errorf("App.tsx doesn't handle the menu's %q", a)
		}
	}
}
