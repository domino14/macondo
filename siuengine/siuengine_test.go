package siuengine

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/move"
)

// enginePath is the Zig engine to test: MACONDO_ZIG_ENGINE, or the one
// `zig build` makes in zigcore/. The tests that run it skip without one.
func enginePath(t *testing.T) string {
	t.Helper()
	if p := os.Getenv("MACONDO_ZIG_ENGINE"); p != "" {
		return p
	}
	p, err := filepath.Abs(filepath.Join("..", "zigcore", "zig-out", "bin", "macondo-zig"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(p); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	return p
}

func TestMoveFromSIU(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	g, err := cgp.ParseCGP(cfg, "15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15 AEIRST?/ 0/0 0 lex NWL20;")
	is.NoErr(err)
	g.RecalculateBoard()

	m, err := MoveFromSIU(g.Game, "8F.S(CAT)TER")
	is.NoErr(err)
	is.Equal(m.Action(), move.MoveTypePlay)
	is.Equal(m.ShortDescription(), " 8F S...TER")
	is.Equal(m.Score(), 10)
	// Macondo's dots read too.
	m, err = MoveFromSIU(g.Game, "8F.S...TER")
	is.NoErr(err)
	is.Equal(m.Score(), 10)
	// An exchange, a blank among its tiles.
	m, err = MoveFromSIU(g.Game, "ex.?ST")
	is.NoErr(err)
	is.Equal(m.Action(), move.MoveTypeExchange)
	is.Equal(m.TilesPlayed(), 3)
	is.Equal(m.Leave().UserVisible(g.Alphabet()), "AEIR")
	m, err = MoveFromSIU(g.Game, "exch.A")
	is.NoErr(err)
	is.Equal(m.Leave().UserVisible(g.Alphabet()), "?EIRST")
	m, err = MoveFromSIU(g.Game, "pass")
	is.NoErr(err)
	is.Equal(m.Action(), move.MoveTypePass)

	// Tiles not on the rack, and no move at all.
	_, err = MoveFromSIU(g.Game, "ex.QQ")
	is.True(err != nil)
	_, err = MoveFromSIU(g.Game, "nonsense")
	is.True(err != nil)
}

func TestEngineSearch(t *testing.T) {
	is := is.New(t)
	path := enginePath(t)
	dataPath := config.DefaultConfig().GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	e, err := Start(path, Options{DataPath: dataPath, Threads: 2})
	is.NoErr(err)
	defer e.Close()
	is.True(e.Name != "")

	const opening = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NWL20;"
	best, lines, err := e.Search(opening, "gen", time.Second)
	is.NoErr(err)
	is.Equal(len(lines) > 0, true)
	g, err := cgp.ParseCGP(config.DefaultConfig(), opening)
	is.NoErr(err)
	g.RecalculateBoard()
	m, err := MoveFromSIU(g.Game, best)
	is.NoErr(err)
	is.Equal(m.TilesPlayed(), 7)

	// Refused: the engine goes on.
	_, _, err = e.Search("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NOSUCH;", "gen", time.Second)
	var refused *RefusedError
	is.True(errors.As(err, &refused))

	// A search that runs past its limit is stopped and answers.
	e.StopGrace = 300 * time.Millisecond
	best, _, err = e.Search(opening, "sim", 100*time.Millisecond)
	is.NoErr(err)
	is.True(best != "")
	// And the session goes on.
	_, _, err = e.Search(opening, "gen", time.Second)
	is.NoErr(err)
}
