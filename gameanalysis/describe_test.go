package gameanalysis

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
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

// A play that empties the bag is scored by solving every endgame it can
// lead to: the engine says so, and the analysis keeps it, into the
// protobuf the app and Woogles read.
func TestExactPlaySaved(t *testing.T) {
	is := is.New(t)
	g, err := cgp.ParseCGP(config.DefaultConfig(), carCGP)
	is.NoErr(err)
	p, ok := siuengine.ParseSimPlay("info sim move A10.(CAR)AT score 7 leave EINRS wp 32.4 wpse 0 eq 67.0 eqse 0 iters 10018 endgames 10018 endgamewp 32.4 exact 1 exactendgames 988 exactlost 640 exacttied 3 exactlostpct 67.1 exacttiedpct 0.4")
	is.True(ok)
	m, err := siuengine.MoveFromSIU(g.Game, p.Move)
	is.NoErr(err)
	pp := simPlaysToProto([]*SimPlayResult{simPlayToResult(&p, m, g.Board(), true)})[0]
	is.Equal(pp.MoveDescription, "A10 (CAR)AT")
	is.True(pp.Exact)
	is.Equal(pp.ExactEndgames, int32(988))
	is.Equal(pp.ExactLost, int32(640))
	is.Equal(pp.ExactTied, int32(3))
	is.True(pp.ExactLossProb > 0.6709 && pp.ExactLossProb < 0.6711)
	is.True(pp.ExactTieProb > 0.0039 && pp.ExactTieProb < 0.0041)
	is.Equal(pp.EndgameRollouts, int32(10018))
}
