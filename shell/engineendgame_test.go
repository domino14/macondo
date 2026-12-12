package shell

import (
	"testing"

	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/testhelpers"
	"github.com/matryer/is"
)

// The engine's outcome lines name `outcome` twice (`info outcome move ...
// outcome win`); each ordering goes under its own result, not all under
// losses.
func TestGroupOutcomes(t *testing.T) {
	lines := []string{
		"info outcome move 10I.X(I) bag EI outcome win count 1",
		"info outcome move 10I.X(I) bag IE outcome loss count 2",
		"info outcome move 10I.X(I) bag OT outcome draw count 1",
	}
	got, err := groupOutcomes(siuengine.PegOutcomes(lines), testhelpers.EnglishAlphabet(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if want := "👍: EI 🤝: OT 👎: IE"; got != want {
		t.Errorf("one tile drawn: got %q, want %q", got, want)
	}
	// One that hangs on a tie, with the win percentage after it.
	got, err = groupOutcomes(siuengine.PegOutcomes([]string{
		"info outcome move 14C.S(I) bag OS outcome mixed count 2 win 0.3333 draw 0 loss 0.6667",
		"info outcome move 14C.S(I) bag OT outcome mixed count 2 win 0.6667 draw 0.3333 loss 0",
		"info outcome move 14C.S(I) bag SI outcome win count 1",
	}), testhelpers.EnglishAlphabet(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if want := "👍: SI 🎲: OS(33%) OT(83%)"; got != want {
		t.Errorf("tied plays: got %q, want %q", got, want)
	}
	// Two drawn: in brackets, each set once.
	lines = []string{
		"info outcome move 14B.FA(I)X bag EI outcome win count 1",
		"info outcome move 14B.FA(I)X bag IE outcome win count 1",
		"info outcome move 14B.FA(I)X bag OO outcome loss count 1",
	}
	got, err = groupOutcomes(siuengine.PegOutcomes(lines), testhelpers.EnglishAlphabet(), 2)
	if err != nil {
		t.Fatal(err)
	}
	if want := "👍: [EI] 👎: [OO]"; got != want {
		t.Errorf("two tiles drawn: got %q, want %q", got, want)
	}
}

// How far through its depth a running pre-endgame is: from the engine's
// last progress report, once it has shared out its jobs.
func TestPegProgress(t *testing.T) {
	is := is.New(t)
	is.Equal(pegProgress(nil), "")
	is.Equal(pegProgress([]string{"info progress time 1000 nodes 5 nps 5 endgames 12"}), "")
	lines := []string{
		"info progress time 1000 nodes 5 nps 5 endgames 12 searching 4 stage solve done 7 total 358 unit orderings",
		"info progress time 2000 nodes 9 nps 4 endgames 20 searching 4 stage solve done 80 total 358 unit orderings",
		"info string something else",
	}
	is.Equal(pegProgress(lines), "Solving depth 4: 80 of 358 orderings done (22%), 20 endgames so far.")
	lines = append(lines, "info progress time 3000 nodes 9 nps 3 endgames 30 searching 4 stage tiebreak done 1 total 4 unit orderings depth 3 points 2 best 8D.QI")
	is.Equal(pegProgress(lines), "Solving depth 4, the tiebreak: 1 of 4 orderings done (25%), 30 endgames so far.")
}

// A pre-endgame deepens unless -disable-id turns it off, but not for one
// order of the bag, nor for plays named with -only-solve unless asked.
func TestPegDeepens(t *testing.T) {
	is := is.New(t)
	for _, c := range []struct {
		line   string
		deepen bool
	}{
		{`peg`, true},
		{`peg -disable-id true`, false},
		{`peg -only-solve "13M P.."`, false},
		{`peg -only-solve "13M P.." -disable-id false`, true},
		{`peg -only-solve "13M P.." -disable-id true`, false},
		{`peg -only-solve "13M P.." -eventuality GRL -disable-id false`, false},
	} {
		cmd, err := extractFields(c.line)
		is.NoErr(err)
		is.Equal(pegDeepens(cmd.options), c.deepen) // c.line
	}
}
