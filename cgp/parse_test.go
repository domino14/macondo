package cgp

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/testhelpers"
	"github.com/domino14/word-golib/tilemapping"
)

var DefaultConfig = config.DefaultConfig()

func TestRowToLetters(t *testing.T) {
	is := is.New(t)
	testcases := []struct {
		row    string
		parsed []tilemapping.MachineLetter
	}{
		{"15", []tilemapping.MachineLetter{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
		{"10AB3", []tilemapping.MachineLetter{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0}},
		{"A3B10", []tilemapping.MachineLetter{1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
		{"1A1B2C3D4", []tilemapping.MachineLetter{0, 1, 0, 2, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 0}},
	}
	for _, tc := range testcases {
		parsed, err := rowToLetters(tc.row, testhelpers.EnglishAlphabet())
		is.NoErr(err)
		is.Equal(parsed, tc.parsed)
	}
}

func TestRowToLettersMultichar(t *testing.T) {
	is := is.New(t)
	catalan, err := tilemapping.NamedLetterDistribution(DefaultConfig.WGLConfig(), "catalan")
	is.NoErr(err)
	testcases := []struct {
		row    string
		parsed []tilemapping.MachineLetter
	}{
		{"15", []tilemapping.MachineLetter{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
		{"10AB3", []tilemapping.MachineLetter{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0}},
		{"A3b10", []tilemapping.MachineLetter{1, 0, 0, 0, 2 | 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
		{"1A1B2C3D4", []tilemapping.MachineLetter{0, 1, 0, 2, 0, 0, 3, 0, 0, 0, 5, 0, 0, 0, 0}},
		{"[qu]3[L·L]5MA3", []tilemapping.MachineLetter{19 | 0x80, 0, 0, 0, 13, 0, 0, 0, 0, 0, 14, 1, 0, 0, 0}},
		{"[qu]3[L·L]5MA2Ç", []tilemapping.MachineLetter{19 | 0x80, 0, 0, 0, 13, 0, 0, 0, 0, 0, 14, 1, 0, 0, 4}},
		{"[QU]3[l·l]9[NY]", []tilemapping.MachineLetter{19, 0, 0, 0, 13 | 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16}},
		{"QU3l·l9NY", []tilemapping.MachineLetter{19, 0, 0, 0, 13 | 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16}},
	}
	for _, tc := range testcases {
		parsed, err := rowToLetters(tc.row, catalan.TileMapping())
		is.NoErr(err)
		is.Equal(parsed, tc.parsed)
	}
}

// OMGNums' digit tiles are bracketed, so as not to read as empty squares,
// and its blanks are marked with a ? (the engine's CGP, SIU.md).
func TestRowToLettersOMGNums(t *testing.T) {
	is := is.New(t)
	ld, err := tilemapping.NamedLetterDistribution(DefaultConfig.WGLConfig(), "omgnums")
	is.NoErr(err)
	tm := ld.TileMapping()
	val := func(s string) tilemapping.MachineLetter {
		ml, err := tm.Val(s)
		is.NoErr(err)
		return ml
	}
	parsed, err := rowToLetters("[5]?[13][?5]2+[1]=8", tm)
	is.NoErr(err)
	is.Equal(parsed, []tilemapping.MachineLetter{
		val("5"), val("[13]").Blank(), val("5").Blank(), 0, 0, val("+"), val("1"), val("="),
		0, 0, 0, 0, 0, 0, 0, 0,
	})

	// The board writes them so, and reads back.
	b := board.MakeBoard(board.OMGNumsBoard)
	for i, ml := range parsed[:8] {
		b.SetLetter(7, i, ml)
	}
	fen := b.ToFEN(tm)
	is.Equal(strings.Split(fen, "/")[7], "[5]?[13][?5]2+[1]=7")
	row, err := rowToLetters(strings.Split(fen, "/")[7], tm)
	is.NoErr(err)
	is.Equal(row, parsed[:15])
}

// A game's position as the engine is given it (its last move included)
// loads back as the same position: the move that led there comes from the
// CGP's lm opcode, and the record can't say when the opponent last
// bingoed.
func TestLastMoveSurvivesLoading(t *testing.T) {
	is := is.New(t)
	rules, err := game.NewBasicGameRules(DefaultConfig, "NWL23", board.CrosswordGameLayout, "english", game.VarClassic)
	is.NoErr(err)
	g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "a"}, {Nickname: "b"}})
	is.NoErr(err)
	g.SeedBag([32]byte{'l', 'm'})
	g.StartGame()
	is.NoErr(g.SetRackFor(0, tilemapping.RackFromString("AEINRST", g.Alphabet())))
	_, err = g.PlayScoringMove("8D", "RETAINS", true)
	is.NoErr(err)
	want := g.ToCGP(true)
	is.True(strings.Contains(want, " lm "))

	loaded, err := ParseCGP(DefaultConfig, want)
	is.NoErr(err)
	is.Equal(loaded.Game.ToCGP(true), want)
	// The opponent's last move, RETAINS, was a bingo: 0 turns ago, as the
	// game it came from knows.
	for _, gm := range []*game.Game{loaded.Game, g} {
		n, known := gm.MLTurnsSinceOppBingo()
		is.Equal(n, 0)
		is.True(known)
	}
	// Without the lm, or after a play that wasn't a bingo, the record
	// can't say.
	for _, c := range []struct {
		cgp  string
		want int
	}{
		{strings.Replace(want, " lm 8D.RETAINS 66;", "", 1), 0},
		{"15/15/15/15/15/15/15/7QI6/15/15/15/15/15/15/15 AEINRST/ 0/22 0 lex NWL23; ld english; lm 8H.QI 22;", 1},
		{"15/15/15/15/15/15/15/7QI6/15/15/15/15/15/15/15 AEINRST/ 0/0 1 lex NWL23; ld english; lm exch.ABC 0;", 1},
	} {
		p, err := ParseCGP(DefaultConfig, c.cgp)
		is.NoErr(err)
		n, known := p.Game.MLTurnsSinceOppBingo()
		is.Equal(n, c.want)
		is.True(!known)
	}
}
