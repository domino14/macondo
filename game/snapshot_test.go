package game_test

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
)

// A position after WINDY at 8D and GALE at 7C, doug (on turn) with
// AEJNOSV, 32-16, one scoreless turn before it.
const windyCGP = "15/15/15/15/15/15/2GALE9/3WINDY7/15/15/15/15/15/15/15 AEJNOSV/ 32/16 1 lex NWL23;"

// A game made from a CGP counts each tile on its board once.
func TestSnapshotTilesPlayed(t *testing.T) {
	is := is.New(t)
	g, err := cgp.ParseCGP(DefaultConfig, windyCGP)
	is.NoErr(err)
	is.Equal(g.Board().TilesPlayed(), 9)
}
