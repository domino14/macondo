package gameanalysis

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/move"
)

// CAR down column A from row 10, as in the report of issue 649.
const carCGP = "15/15/15/15/15/15/15/15/15/C14/A14/R14/15/15/15 AEINRST/ 0/0 0 lex NWL23;"

// A play through letters names them: A10 (CAR)AT, not A10 ...AT, which
// hides the letters the play makes its word with.
func TestDescribeMoveNamesPlaythrough(t *testing.T) {
	is := is.New(t)
	g, err := cgp.ParseCGP(config.DefaultConfig(), carCGP)
	is.NoErr(err)
	alph := g.Alphabet()
	m := move.NewScoringMoveSimple(7, "A10", "...AT", "", alph)
	is.Equal(describeMove(m, g.Board()), "A10 (CAR)AT")
	is.Equal(describeMove(move.NewPassMove(nil, alph), g.Board()), "(Pass)")
	is.Equal(describeMove(nil, g.Board()), "")
}

// A line is written move by move, each on the board the ones before it
// left: the second move plays through the T the first put down.
func TestPvLineToResultWritesEachOnItsBoard(t *testing.T) {
	is := is.New(t)
	g, err := cgp.ParseCGP(config.DefaultConfig(), carCGP)
	is.NoErr(err)
	alph := g.Alphabet()
	line := []*move.Move{
		move.NewScoringMoveSimple(7, "A10", "...AT", "", alph),
		move.NewScoringMoveSimple(2, "14A", ".O", "", alph),
	}
	v := pvLineToResult(line, g.Board(), 5, 2)
	is.Equal(len(v.Moves), 2)
	is.Equal(v.Moves[0].MoveDescription, "A10 (CAR)AT")
	is.Equal(v.Moves[1].MoveDescription, "14A (T)O")
	// The game's own board is not played on: A14 is still empty.
	is.Equal(int(g.Board().GetLetter(13, 0)), 0)
}
