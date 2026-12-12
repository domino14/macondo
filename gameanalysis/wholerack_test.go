package gameanalysis

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
)

// A recorded game's racks are whole, short ones at its end too (the bag
// empty); a move recorded with only the tiles it played isn't.
func TestWholeRacks(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	h, err := gcgio.ParseGCG(cfg, "../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	layout, ld, variant := game.HistoryToVariant(h)
	rules, err := game.NewBasicGameRules(cfg, h.Lexicon, layout, ld, variant)
	is.NoErr(err)
	for _, w := range WholeRacks(h, rules) {
		is.True(w)
	}
	last := h.Events[len(h.Events)-1]
	is.True(len(last.Rack) < game.RackTileLimit) // the game's end: a short rack, the bag empty

	is.Equal(h.Events[1].Rack, "ADEEGIL")
	h.Events[1].Rack = "AEGL" // GALE's tiles alone
	w := WholeRacks(h, rules)
	is.True(!w[1])
	is.True(w[0] && w[2])
	whole, moves := RackCounts(h, rules)
	is.Equal(whole[0], moves[0])
	is.Equal(whole[1], moves[1]-1)
}
