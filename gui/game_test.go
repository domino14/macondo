package main

import (
	"os"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A GCG loads with every position, and the engine lists the moves of one.
func TestLoadAndMoves(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	is.Equal(v.Dim, 15)
	is.Equal(len(v.Positions), len(v.Turns)+1)
	is.Equal(len(v.Positions[0].Tiles), 0)
	is.Equal(v.Bonuses[7][7], "DWS")
	is.Equal(v.Bonuses[0][0], "TWS")
	// After the first play: its tiles, all of them last.
	p1 := v.Positions[1]
	is.True(len(p1.Tiles) > 0)
	is.Equal(len(p1.Last), len(p1.Tiles))
	is.Equal(p1.Scores[v.Turns[0].Player], v.Turns[0].Cumulative)
	// Unseen: everything but the board and the rack on turn.
	n := len(p1.Tiles) + len([]rune(p1.Rack))
	for _, c := range p1.Unseen {
		n += c
	}
	is.Equal(n, 100)

	moves, err := s.Moves(1, 10)
	is.NoErr(err)
	is.Equal(len(moves), 10)
	is.True(moves[0].Equity >= moves[9].Equity)
	is.True(len(moves[0].Tiles) > 0 || moves[0].Move != "")
}
