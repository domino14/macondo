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
	g, _, err := s.at(lookPosition, 4)
	is.NoErr(err)

	s2 := &GameService{cfg: config.DefaultConfig()}
	_, err = s2.Load(cgp)
	is.NoErr(err)
	g2, _, err := s2.at(lookPosition, 0)
	is.NoErr(err)
	is.Equal(g2.Board().ToFEN(g2.Alphabet()), g.Board().ToFEN(g.Alphabet()))
	is.Equal(g2.PointsFor(0), g.PointsFor(g.PlayerOnTurn()))
	is.Equal(g2.PointsFor(1), g.PointsFor(1-g.PlayerOnTurn()))

	_, err = (&GameService{cfg: config.DefaultConfig()}).CGP(0)
	is.True(err != nil) // no game
}

// A game whose record stops just after a player went out: loaded, the
// play stands, the rack points counted; the turn before them waits for
// the final pass. Made move by move, the game waits there for Akshay to
// let it stand or challenge it, and its GCG has the play stand.
func TestGoingOut(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	src := "../session/testdata/going_out_no_end.gcg"
	v, err := s.Load(src)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(len(v.Turns), 26)
	is.Equal(v.Turns[25].Kind, "end")
	is.Equal(v.Turns[25].Score, 6)
	is.Equal(v.Turns[25].Cumulative, 388)
	is.True(v.Positions[25].Waiting)
	is.True(!v.Positions[25].Playing)
	is.Equal(v.Positions[25].OnTurn, 1)
	is.Equal(v.Positions[25].Rack, "INR")
	is.True(!v.Positions[26].Waiting)
	is.Equal(v.Positions[26].Scores, []int{388, 520})
	gcg, err := s.GCG()
	is.NoErr(err)
	is.True(strings.Contains(gcg, ">Matthew_Tunnicliffe: OPSU C12 OPUS +22 382\n>Matthew_Tunnicliffe: (INR) +6 388\n"))

	// Saved and read back: the same.
	path := t.TempDir() + "/out.gcg"
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
	v, err = s.Load(path)
	is.NoErr(err)
	is.Equal(len(v.Turns), 26)
	is.Equal(v.Positions[26].Scores, []int{388, 520})

	// Move by move: back to before OPUS, in a record without it.
	b, err := os.ReadFile(src)
	is.NoErr(err)
	text, _, _ := strings.Cut(string(b), ">Matthew_Tunnicliffe: OPSU C12 OPUS")
	path = t.TempDir() + "/cut.gcg"
	is.NoErr(os.WriteFile(path, []byte(text), 0o600))
	_, err = s.Load(path)
	is.NoErr(err)
	v, err = s.Play(24, "", "C12", "OPUS")
	is.NoErr(err)
	is.Equal(len(v.Turns), 25)
	is.True(v.Positions[25].Waiting)
	is.Equal(v.Positions[25].Rack, "INR")
	gcg, err = s.GCG()
	is.NoErr(err)
	is.True(strings.Contains(gcg, ">Matthew_Tunnicliffe: (INR) +6 388\n"))
	v, err = s.Pass(25, "")
	is.NoErr(err)
	is.Equal(len(v.Turns), 27)
	is.Equal(v.Turns[25].Kind, "pass")
	is.Equal(v.Turns[26].Kind, "end")
	is.Equal(v.Positions[27].Scores, []int{388, 520})
	is.True(!v.Positions[27].Waiting && !v.Positions[27].Playing)
	gcg, err = s.GCG()
	is.NoErr(err)
	is.True(strings.Contains(gcg, ">Matthew_Tunnicliffe: OPSU C12 OPUS +22 382\n>Matthew_Tunnicliffe: (INR) +6 388\n"))
}
