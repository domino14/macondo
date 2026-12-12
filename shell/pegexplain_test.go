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

// The practical model's box: each side's turn with tiles in the bag, what it
// can't see, and our chances after each of the plays tied for best, with
// the turn one leads to below it.
func TestPegVerdictBoxPractical(t *testing.T) {
	is := is.New(t)
	sc := &ShellController{config: config.DefaultConfig(), options: NewShellOptions()}
	cgp := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;"
	if _, err := sc.load(&shellcmd{args: append([]string{"cgp"}, strings.Fields(cgp)...)}); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	x := siuengine.ParsePegExplanation([]string{
		"play move 14C.S(I) outcome mixed rack AEFGSTX opprack EEIORRT bag OS model practical win 0.3333 draw 0 loss 0.6667",
		"drawn rack AEFGOTX bag S",
		"turn id 0 side opp rack EEIORRT opprack AEFGOTX bag S unseen AEFGOSTX points 1 of 8 tied 2",
		"turn id 1 from 1 side us rack AEFGOTX opprack EEIORRT bag S unseen EEIORRST points 8 of 8 tied 1",
		"choice id 0 turn 0 move 15A.TRO(K)E win 0 draw 0 loss 1",
		"choice id 1 turn 0 move pass win 0.6667 draw 0 loss 0.3333",
		"choice id 2 turn 1 move 9B.FA win 0.6667 draw 0 loss 0.3333",
	})
	is.True(x != nil)
	box := pegVerdictBox(sc.game.Game, "OS", x)
	for _, want := range []string{
		" Eventuality verdict: WIN 33% LOSS 67% for 14C S(I)\n",
		" Opp holds EEIORRT, bag [S]; can't see A E F G O S T X\n",
		"   Best (2 tied, each as likely): 1 of the 8 orderings they can't tell apart\n",
		"     15A TRO(K)E +",
		" → LOSS for us\n",
		"       We hold AEFGOTX, bag [S]; can't see E×2 I O R×2 S T\n",
		"         Best: 8 of the 8 orderings we can't tell apart\n",
		"           9B FA +",
		" → WIN 67% LOSS 33% for us\n",
	} {
		if !strings.Contains(box, want) {
			t.Errorf("no %q in\n%s", want, box)
		}
	}
	is.Equal(sc.game.RackLettersFor(sc.game.PlayerOnTurn()), "AEFGSTX")
}
