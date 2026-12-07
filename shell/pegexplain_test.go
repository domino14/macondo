package shell

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// The manual's 13M P(AH) with G, R and L in the bag in that order: the
// box gives each move of the line in Macondo's notation with its score,
// and marks the tile actually in the bag.
func TestPegVerdictBox(t *testing.T) {
	is := is.New(t)
	sc := &ShellController{config: config.DefaultConfig(), options: NewShellOptions()}
	cgp := "BEDEL10/R1R9U2/O1IT1Q5OM2/W1BIDI4YUM2/N2XI5AT3/E3G4T1R3/S1VOILE2OKA3/T3T1DISPACED1/9AWE1O1/9Z1s1FA/14R/13GO/13AH/3JUVIE4UTA/INRO3FLENCHES ?ANNOPY/AEGILNS 344/368 0 lex CSW21;"
	if _, err := sc.load(&shellcmd{args: append([]string{"cgp"}, strings.Fields(cgp)...)}); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	x := siuengine.ParsePegExplanation([]string{
		"play move 13M.P(AH) outcome loss rack ?ANNOPY opprack AEEEINS bag GRL",
		"drawn rack ?AGNNOY bag RL",
		"reply move 10J.(Z)A(s) tried 9 opprack EEEINRS bag L",
		"nested depth 1 rack ?AGNNOY opprack EEEINRS bag L unseen EEEILNRS best 1H.ANONYm verdict loss",
		"nested depth 1 bag E count 3 outcome win",
		"nested depth 1 bag L count 1 outcome loss actual 1",
	})
	is.True(x != nil)
	box := pegVerdictBox(sc.game.Game, "GRL", x)
	for _, want := range []string{
		" Eventuality verdict: LOSS for 13M P(AH)\n",
		" We play  13M P(AH) +32\n",
		"   Rack before: ?ANNOPY   Bag before: [GRL]   Opp: AEEEINS\n",
		" Opp replies checked: 9\n",
		" Decisive reply: 10J (Z)A(s) +22\n",
		"   Unseen pool: E×3 I L N R S\n",
		"   Best play under uncertainty:  1H ANONYm +43\n",
		"     E ×3       → WIN\n",
		"     L          → LOSS   ← actual bag content\n",
		"   Verdict at depth 1: LOSS\n",
	} {
		if !strings.Contains(box, want) {
			t.Errorf("no %q in\n%s", want, box)
		}
	}
	// The game itself is left as it was.
	is.Equal(sc.game.RackLettersFor(sc.game.PlayerOnTurn()), "?ANNOPY")
}
