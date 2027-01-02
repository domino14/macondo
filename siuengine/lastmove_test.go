package siuengine

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
)

// The opponent has just made WO, down from J11, into WOE.
const woePosition = "VIRGA2O3V3/4BARITONES2/2J4D3GO2/2UMMA1I2HAW2/2D1a2AG1ON3/2Y1C3OHO4/4A3PEER3/4BARFI1YE3/4R3K2P3/4EXIT2QUIZ1/4r4WIT1OF/8LOSE1NU/9E1D1EN/13S1/15 AEELLNT/ 379/326 0 -lex NWL23"

func TestLastMove(t *testing.T) {
	is := is.New(t)
	p, err := cgp.ParseCGP(config.DefaultConfig(), woePosition)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	for _, tc := range []struct {
		lm     string
		placed [][2]int // for a tile play read
		ok     bool
		right  string // as repaired, if it can be
	}{
		{"J11.(WO)E 6", [][2]int{{12, 9}}, true, ""},
		{"J11.(WO)E", [][2]int{{12, 9}}, true, ""},
		{"J11.(WO)E 7", nil, false, ""}, // another score
		{"J11.WOE 6", nil, false, "J11.(WO)E 6"},
		{"J11.WOE", nil, false, ""},     // no score to tell by
		{"J11.WOE 99", nil, false, ""},  // no choice scores it
		{"J11.(WO)S 6", nil, false, ""}, // not the board's
		{"J12.(O)E 6", nil, false, ""},  // not the whole word
		{"J13.E 6", nil, false, ""},
		{"J11.(WOE) 0", nil, false, ""}, // no tile placed
		{"J14.(WO)E 6", nil, false, ""}, // off the board
		{"WOE 6", nil, false, ""},
		{"J11.(WO)E six", nil, false, ""},
		{"exch.ABC 0", nil, false, ""},
		{"ex.8 0", nil, false, ""},
		{"ex.3 0", nil, true, ""},
		{"ex.ABC", nil, true, ""},
		{"pass 0", nil, true, ""},
		{"phony.J13.EX 0", nil, true, ""},
	} {
		m, err := ReadLastMove(p.Game, tc.lm)
		if (err == nil) != tc.ok {
			t.Errorf("%s: read %v, %v", tc.lm, m, err)
			continue
		}
		if err != nil {
			right, ok := RepairLastMove(p.Game, tc.lm)
			if right != tc.right || ok != (tc.right != "") {
				t.Errorf("%s: repaired as %q, not %q", tc.lm, right, tc.right)
			}
			continue
		}
		is.Equal(m.Move, strings.Fields(tc.lm)[0])
		is.Equal(m.Placed, tc.placed)
	}
}
