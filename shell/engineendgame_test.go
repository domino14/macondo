package shell

import (
	"testing"

	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/testhelpers"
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
