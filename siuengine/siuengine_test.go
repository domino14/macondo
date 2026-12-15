package siuengine

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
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
	// An exchange, a blank among its tiles.
	m, err = MoveFromSIU(g.Game, "ex.?ST")
	is.NoErr(err)
	is.Equal(m.Action(), move.MoveTypeExchange)
	is.Equal(m.TilesPlayed(), 3)
	is.Equal(m.Leave().UserVisible(g.Alphabet()), "AEIR")
	m, err = MoveFromSIU(g.Game, "pass")
	is.NoErr(err)
	is.Equal(m.Action(), move.MoveTypePass)

	// Tiles not on the rack, no move at all, and what isn't SIU's notation:
	// Macondo's dots and exch., through tiles unmarked or the wrong letters,
	// a through square empty.
	for _, bad := range []string{"ex.QQ", "nonsense", "8F.S...TER", "exch.A", "8F.SCATTER", "8F.S(COT)TER", "8E.(S)CAT", "8F.S(CAT"} {
		_, err = MoveFromSIU(g.Game, bad)
		is.True(err != nil)
	}
}

// Catalan's QU, L·L and NY are written bare (the CGP spec's rule), a
// square each: JONQUET is six tiles, not seven.
func TestMoveFromSIUCatalan(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	g, err := cgp.ParseCGP(cfg, "15/15/15/15/15/15/15/4I10/15/15/15/15/15/15/15 EJNOQUT/ 0/0 0 lex DISC2; ld catalan;")
	is.NoErr(err)
	g.RecalculateBoard()
	m, err := MoveFromSIU(g.Game, "E2.JONQUET(I)")
	is.NoErr(err)
	is.Equal(m.TilesPlayed(), 6)
	is.Equal(m.Tiles().UserVisiblePlayedTiles(g.Alphabet()), "JONQUET.")
	// And played through, bare or bracketed, and a blank's.
	g, err = cgp.ParseCGP(cfg, "15/15/15/15/15/15/15/4QU10/15/15/15/15/15/15/15 AEL?/ 0/0 0 lex DISC2; ld catalan;")
	is.NoErr(err)
	g.RecalculateBoard()
	for _, play := range []string{"E7.A(QU)EL", "E7.A([QU])EL", "E7.A(QU)El·l"} {
		m, err = MoveFromSIU(g.Game, play)
		is.NoErr(err)
		is.Equal(m.TilesPlayed(), 3)
	}
	_, err = MoveFromSIU(g.Game, "E7.AQUEL")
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
	is.True(strings.HasPrefix(e.Name, "MacondoZig "))
	is.Equal(e.Author, "César del Solar")
	is.True(strings.HasPrefix(e.Protocol, "siu "))
	is.True(slices.Contains(e.Capabilities, "sim"))
	is.True(e.Pid() > 0)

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

func TestEngineCommandAndStream(t *testing.T) {
	is := is.New(t)
	path := enginePath(t)
	dataPath := config.DefaultConfig().GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	e, err := Start(path, Options{DataPath: dataPath, Threads: 2})
	is.NoErr(err)
	defer e.Close()

	_, err = e.SetPosition("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;")
	is.NoErr(err)
	_, err = e.Command("autoplayer 2 Level1 gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562")
	is.NoErr(err)
	_, err = e.Command("autoplayer 3 Nobody gen")
	var refused *RefusedError
	is.True(errors.As(err, &refused))

	// A run streamed to its end.
	games := 0
	var last string
	err = e.Stream(context.Background(), "autoplay games 4 seed 3 log pairs", "autoplayok", func(l string) {
		if strings.HasPrefix(l, "loggame ") {
			games++
		}
		last = l
	})
	is.NoErr(err)
	is.Equal(games, 4)
	is.Equal(last, "autoplayok games 4")

	// Refused: no final line, and the session goes on.
	err = e.Stream(context.Background(), "autoplay games 3 seed 3 log pairs", "autoplayok", func(string) {})
	is.True(errors.As(err, &refused))

	// Cancelled: the engine is told to stop, and the run's lines still end.
	ctx, cancel := context.WithCancel(context.Background())
	start := time.Now()
	err = e.Stream(ctx, "autoplay games 100000000 seed 3 log", "autoplayok", func(l string) {
		if strings.HasPrefix(l, "loggame ") {
			cancel()
		}
		last = l
	})
	is.NoErr(err)
	is.True(strings.HasPrefix(last, "autoplayok games "))
	is.True(time.Since(start) < 30*time.Second)
	_, err = e.SetPosition("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NWL23;")
	is.NoErr(err)
}

// A call made while a run streams in the background is refused at once
// (it used to wait for answers the run's reader took), and the session
// goes on after the run.
func TestEngineBusy(t *testing.T) {
	is := is.New(t)
	path := enginePath(t)
	dataPath := config.DefaultConfig().GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	e, err := Start(path, Options{DataPath: dataPath, Threads: 2})
	is.NoErr(err)
	defer e.Close()
	const opening = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NWL23;"
	_, err = e.SetPosition(opening)
	is.NoErr(err)

	ctx, cancel := context.WithCancel(context.Background())
	started := make(chan struct{})
	done := make(chan error)
	go func() {
		once := false
		done <- e.Stream(ctx, "autoplay games 100000000 seed 3 log", "autoplayok", func(string) {
			if !once {
				once = true
				close(started)
			}
		})
	}()
	<-started
	start := time.Now()
	_, err = e.SetPosition(opening)
	is.True(errors.Is(err, ErrBusy))
	_, err = e.Command("setoption name Threads value 1")
	is.True(errors.Is(err, ErrBusy))
	_, _, err = e.Search(opening, "gen", time.Second)
	is.True(errors.Is(err, ErrBusy))
	err = e.Stream(context.Background(), "autoplay games 1 seed 3 log", "autoplayok", func(string) {})
	is.True(errors.Is(err, ErrBusy))
	is.True(time.Since(start) < time.Second)

	cancel()
	is.NoErr(<-done)
	_, _, err = e.Search(opening, "gen", time.Second)
	is.NoErr(err)
}

// A tile play's square: the row first across, the column letter first down,
// either case; 21x21 boards reach row 21 and column U.
func TestParseCoords(t *testing.T) {
	for _, c := range []struct {
		in       string
		row, col int
		vertical bool
	}{
		{"8G", 7, 6, false}, {"G8", 7, 6, true}, {"1A", 0, 0, false}, {"a1", 0, 0, true},
		{"15O", 14, 14, false}, {"U21", 20, 20, true}, {"08h", 7, 7, false},
	} {
		row, col, vertical, err := parseCoords(c.in)
		if err != nil || row != c.row || col != c.col || vertical != c.vertical {
			t.Errorf("%q: got %d,%d,%v,%v", c.in, row, col, vertical, err)
		}
	}
	for _, bad := range []string{"", "8", "G", "88", "GG", "0G", "G0", "8G8", "-1G", "8 G", "GG8"} {
		if _, _, _, err := parseCoords(bad); err == nil {
			t.Errorf("%q read", bad)
		}
	}
}

// ListTopMoves is the first n of ListMoves, and gives the move played its
// equity wherever it ranks.
func TestListTopMoves(t *testing.T) {
	is := is.New(t)
	dataPath := config.DefaultConfig().GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	e, err := Start(enginePath(t), Options{DataPath: dataPath, Threads: 1})
	is.NoErr(err)
	defer e.Close()
	g, err := cgp.ParseCGP(config.DefaultConfig(),
		"15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15 AEIRST?/ 0/0 0 lex NWL20;")
	is.NoErr(err)
	g.RecalculateBoard()

	start := time.Now()
	all, err := e.ListMoves(g.Game, nil)
	is.NoErr(err)
	allTook := time.Since(start)
	start = time.Now()
	top, err := e.ListTopMoves(g.Game, nil, 40)
	is.NoErr(err)
	t.Logf("%d moves in %v; the top 40 in %v", len(all), allTook, time.Since(start))
	is.Equal(len(top), 40)
	is.True(len(all) > 100)
	for i, m := range top {
		is.Equal(m.ShortDescription(), all[i].ShortDescription())
		is.Equal(m.Equity(), all[i].Equity())
	}

	// A move ranked below the n asked for: its equity, and it comes after them.
	low := all[len(all)/2]
	made, err := MoveFromSIU(g.Game, MoveToSIU(low, g.Board(), g.Alphabet()))
	is.NoErr(err)
	top, err = e.ListTopMoves(g.Game, made, 5)
	is.NoErr(err)
	is.Equal(len(top), 6)
	is.Equal(top[5].ShortDescription(), low.ShortDescription())
	is.Equal(made.Equity(), low.Equity())

	// A phony the engine places all the same (it doesn't check words it is
	// given): valued, and after the n best.
	phony, err := MoveFromSIU(g.Game, "8F.S(CAT)TRE") // SCATTRE
	is.NoErr(err)
	top, err = e.ListTopMoves(g.Game, phony, 5)
	is.NoErr(err)
	is.Equal(len(top), 6)
	is.Equal(top[5].ShortDescription(), phony.ShortDescription())
	is.Equal(phony.Equity(), top[5].Equity())

	top, err = e.ListTopMoves(g.Game, nil, 0)
	is.NoErr(err)
	is.Equal(len(top), 0)
}
