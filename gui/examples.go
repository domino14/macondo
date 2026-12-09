package main

import (
	"bytes"
	"embed"
	"fmt"
	"strings"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gcgio"
	"github.com/domino14/macondo/session"
)

// The guide's examples (frontend/src/guide): positions and games built
// into the app, loaded as example:<name> (a file's name without its
// extension), so that a chapter opens the same position on every
// computer, with no file or network.
//
//go:embed examples
var examples embed.FS

// exampleName is the example source names, and false if it names none.
func exampleName(source string) (string, bool) {
	return strings.CutPrefix(strings.TrimSpace(source), "example:")
}

// loadExample makes a session of the example: a CGP's position, or a
// GCG's game.
func loadExample(cfg *config.Config, name string) (*session.Session, error) {
	if b, err := examples.ReadFile("examples/" + name + ".cgp"); err == nil {
		return session.FromCGP(cfg, strings.TrimSpace(string(b)))
	}
	b, err := examples.ReadFile("examples/" + name + ".gcg")
	if err != nil {
		return nil, fmt.Errorf("there's no example %q", name)
	}
	h, err := gcgio.ParseGCGFromReader(cfg, bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("the example %s: %w", name, err)
	}
	return session.FromHistory(cfg, h)
}
