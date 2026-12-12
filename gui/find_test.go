package main

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A list needs its site, its kind on Woogles, and a name where it's by one.
func TestFindGamesAsks(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig(), storeDir: t.TempDir()}
	for _, q := range []FindQuery{
		{Site: "nowhere"},
		{Site: "woogles", Kind: "everything"},
		{Site: "woogles", Kind: "annotator", User: " "},
		{Site: "woogles", Kind: "played"},
		{Site: "woogles", Kind: "collections"},
	} {
		_, err := s.FindGames(q)
		is.True(err != nil)
	}
}
