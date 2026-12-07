package main

import (
	"os"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// Notes and names, shown and written in the GCG, which reads back the
// same; a game from a position isn't a GCG; the file suggested.
func TestNotesAndGCG(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	n := len(v.Turns)
	v, err = s.SetNote(0, "WINDY or WIDEN?")
	is.NoErr(err)
	is.Equal(v.Turns[0].Note, "WINDY or WIDEN?")
	v, err = s.SetScoredAs(0, 30)
	is.NoErr(err)
	is.Equal(v.Turns[0].Note, "WINDY or WIDEN?") // the "scored as" line is shown apart
	v, err = s.SetPlayers([]string{"Doug Smith", "Emely Jones"})
	is.NoErr(err)
	is.Equal(v.Players, []string{"Doug Smith", "Emely Jones"})
	is.Equal(eventsKey(s.game.History()), s.loaded) // still as loaded
	_, err = s.SetPlayers([]string{"x", "X"})
	is.True(err != nil)

	gcg, err := s.GCG()
	is.NoErr(err)
	is.True(strings.Contains(gcg, "#player1 Doug_Smith Doug Smith\n"))
	is.True(strings.Contains(gcg, "#lexicon NWL23\n")) // the default: the file names none
	is.True(strings.Contains(gcg, "#note WINDY or WIDEN?\n#note scored as 30\n"))

	// Read back.
	path := t.TempDir() + "/out.gcg"
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
	v, err = s.Load(path)
	is.NoErr(err)
	is.Equal(len(v.Turns), n)
	is.Equal(v.Turns[0].Note, "WINDY or WIDEN?")
	is.Equal(*v.Turns[0].ScoredAs, 30)
	is.Equal(v.Players, []string{"Doug Smith", "Emely Jones"})

	_, err = s.Load("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NWL20;")
	is.NoErr(err)
	_, err = s.GCG()
	is.True(err != nil)

	dir, name := gcgName("../gcgio/testdata/doug_v_emely.gcg", nil)
	is.Equal(name, "doug_v_emely.gcg")
	is.Equal(dir, "../gcgio/testdata")
	dir, name = gcgName("woog:abc", []string{"Doug Smith", "Émely/J"})
	is.Equal(dir, "")
	is.Equal(name, "Doug_Smith-vs-Émely_J.gcg")
}

// The position at a turn as a CGP reads back as the same position.
func TestCGP(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	cgp, err := s.CGP(4)
	is.NoErr(err)
	is.True(strings.Contains(cgp, " lex NWL23;"))
	g, _, err := s.at(4)
	is.NoErr(err)

	s2 := &GameService{cfg: config.DefaultConfig()}
	_, err = s2.Load(cgp)
	is.NoErr(err)
	g2, _, err := s2.at(0)
	is.NoErr(err)
	is.Equal(g2.Board().ToFEN(g2.Alphabet()), g.Board().ToFEN(g.Alphabet()))
	is.Equal(g2.PointsFor(0), g.PointsFor(g.PlayerOnTurn()))
	is.Equal(g2.PointsFor(1), g.PointsFor(1-g.PlayerOnTurn()))

	_, err = (&GameService{cfg: config.DefaultConfig()}).CGP(0)
	is.True(err != nil) // no game
}
