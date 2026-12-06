package game_test

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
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

// A game made from a CGP goes back to the CGP's position, not the empty
// board: its tiles, scores and scoreless turns; and replays its moves from
// there.
func TestPlayToTurnFromSnapshot(t *testing.T) {
	is := is.New(t)
	g, err := cgp.ParseCGP(DefaultConfig, windyCGP)
	is.NoErr(err)
	g.SetBackupMode(0)
	m, err := g.CreateAndScorePlacementMove("E3", "JAVE..N", "AEJNOSV", false)
	is.NoErr(err)
	is.Equal(m.Score(), 34)
	is.NoErr(g.PlayMove(m, true, 0))
	is.Equal(g.PointsFor(0), 66)
	is.Equal(len(g.History().Events), 1)

	is.NoErr(g.PlayToTurn(0))
	is.Equal(g.Board().TilesPlayed(), 9)
	is.Equal(g.Board().GetLetter(7, 3).UserVisible(g.Alphabet(), false), "W") // 8D
	is.Equal(g.PointsFor(0), 32)
	is.Equal(g.PointsFor(1), 16)
	is.Equal(g.ScorelessTurns(), 1)
	is.Equal(g.Bag().TilesRemaining(), 100-9-14)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)

	is.NoErr(g.PlayToTurn(1))
	is.Equal(g.Board().TilesPlayed(), 14)
	is.Equal(g.PointsFor(0), 66)
	is.Equal(g.ScorelessTurns(), 0)
	is.Equal(g.History().Events[0].Type, pb.GameEvent_TILE_PLACEMENT_MOVE)
}
