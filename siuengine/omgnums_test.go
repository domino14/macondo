package siuengine

import (
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/move"
)

const omgnumsOpening = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 123+=?×5/4567−=÷0 0/0 0 lex OMGNums; var omgnums;"

// OMGNums' moves in SIU's notation (zigcore/SIU.md): a blank on a tile
// with no lowercase written ?17, digit tiles bracketed in an exchange.
func TestMoveFromSIUOMGNums(t *testing.T) {
	is := is.New(t)
	g, err := cgp.ParseCGP(config.DefaultConfig(), omgnumsOpening)
	is.NoErr(err)
	g.RecalculateBoard()
	is.Equal(g.RackSize(), 8)

	m, err := MoveFromSIU(g.Game, "8A.1+2×?[17]=35")
	is.NoErr(err)
	is.Equal(m.TilesPlayed(), 8)
	is.Equal(m.Score(), 88)
	is.Equal(MoveToSIU(m, g.Board(), g.Alphabet()), "8A.1+2×?[17]=35")

	m, err = MoveFromSIU(g.Game, "ex.[1][2]?×")
	is.NoErr(err)
	is.Equal(m.Action(), move.MoveTypeExchange)
	is.Equal(m.TilesPlayed(), 4)
	is.Equal(m.Leave().UserVisible(g.Alphabet()), "35+=")
	is.Equal(MoveToSIU(m, g.Board(), g.Alphabet()), "ex.[1][2]?×")
}

// The engine finds OMGNums' moves for a game Macondo keeps: its best
// opening, and the reply through it.
func TestEngineOMGNums(t *testing.T) {
	is := is.New(t)
	path := enginePath(t)
	dataPath := config.DefaultConfig().GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	e, err := Start(path, Options{DataPath: dataPath, Threads: 2})
	is.NoErr(err)
	defer e.Close()

	g, err := cgp.ParseCGP(config.DefaultConfig(), omgnumsOpening)
	is.NoErr(err)
	g.RecalculateBoard()
	best, _, err := e.Search(g.ToCGP(true), "gen", 10*time.Second)
	is.NoErr(err)
	// One of the bingos of 88, which tie.
	m, err := MoveFromSIU(g.Game, best)
	is.NoErr(err)
	is.Equal(m.TilesPlayed(), 8)
	is.Equal(m.Score(), 88)
	is.NoErr(g.PlayMove(m, true, 0))
	is.Equal(g.PointsFor(0), 88)

	// The other player's rack, as the opening's CGP gives it.
	best, _, err = e.Search(g.ToCGP(true), "gen", 10*time.Second)
	is.NoErr(err)
	m, err = MoveFromSIU(g.Game, best)
	is.NoErr(err)
	is.True(m.Score() > 0)
	is.NoErr(g.PlayMove(m, true, 0))
}
