package move

import (
	"testing"

	"github.com/domino14/macondo/testhelpers"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"
)

type coordTestStruct struct {
	row      int
	col      int
	vertical bool
	output   string
}

var coordTests = []coordTestStruct{
	{0, 0, false, "1A"},
	{0, 0, true, "A1"},
	{14, 14, false, "15O"},
	{14, 14, true, "O15"},
	{9, 8, false, "10I"},
	{9, 8, true, "I10"},
	{1, 7, false, "2H"},
	{1, 7, true, "H2"},
}

func TestToBoardGameCoords(t *testing.T) {
	for _, tc := range coordTests {
		calc := ToBoardGameCoords(tc.row, tc.col, tc.vertical)
		if calc != tc.output {
			t.Errorf("For row=%v col=%v vertical=%v got %v, expected %v",
				tc.row, tc.col, tc.vertical, calc, tc.output)
		}
	}
}

func TestFromBoardGameCoords(t *testing.T) {
	for _, tc := range coordTests {
		row, col, vertical := FromBoardGameCoords(tc.output, false)
		if row != tc.row || col != tc.col || vertical != tc.vertical {
			t.Errorf("For coord %v expected (%v, %v, %v) got (%v, %v, %v)",
				tc.output, tc.row, tc.col, tc.vertical, row, col, vertical)
		}
	}
}

func TestEquals(t *testing.T) {
	is := is.New(t)
	m1 := NewScoringMoveSimple(35, "A7", "HELLO", "QI", testhelpers.EnglishAlphabet())
	m2 := NewScoringMoveSimple(35, "A7", "HELLO", "QI", testhelpers.EnglishAlphabet())
	is.True(m1.Equals(m2, false, false))
	m3 := NewScoringMoveSimple(35, "A7", "HELLO", "Q?", testhelpers.EnglishAlphabet())
	is.True(!m1.Equals(m3, false, false))
}

func TestEqualsWithTransposition(t *testing.T) {
	is := is.New(t)
	m1 := NewScoringMoveSimple(66, "H8", "TERTIAL", "", testhelpers.EnglishAlphabet())
	m2 := NewScoringMoveSimple(66, "8H", "TERTIAL", "", testhelpers.EnglishAlphabet())
	is.True(!m1.Equals(m2, false, false))
	is.True(m1.Equals(m2, true, false))

	m3 := NewScoringMoveSimple(24, "8H", "PHEW", "", testhelpers.EnglishAlphabet())
	m4 := NewScoringMoveSimple(24, "8F", "PHEW", "", testhelpers.EnglishAlphabet())
	is.True(!m3.Equals(m4, true, false))

}

func TestEqualsOneTilePlay(t *testing.T) {
	is := is.New(t)
	alph := testhelpers.EnglishAlphabet()
	// An O on G9 below an S and before OF: SO down, OOF across.
	down := NewScoringMoveSimple(10, "G8", ".O", "Q", alph)
	across := NewScoringMoveSimple(10, "9G", "O..", "Q", alph)
	is.True(down.Equals(across, false, false))
	is.True(across.Equals(down, false, true))
	// Another tile, or another square, is another play.
	is.True(!down.Equals(NewScoringMoveSimple(10, "9G", "Q..", "O", alph), false, true))
	is.True(!down.Equals(NewScoringMoveSimple(10, "9F", "O...", "Q", alph), false, true))
	// The leave still counts unless ignored.
	other := NewScoringMoveSimple(10, "9G", "O..", "Z", alph)
	is.True(!down.Equals(other, false, false))
	is.True(down.Equals(other, false, true))
	// Two tiles are never matched this way.
	is.True(!NewScoringMoveSimple(12, "G8", ".OO", "", alph).Equals(
		NewScoringMoveSimple(12, "9G", "OO.", "", alph), false, true))
}

func TestEqualsWithLeaveIgnore(t *testing.T) {
	is := is.New(t)
	m1 := NewScoringMoveSimple(66, "H8", "WHAT", "ABC", testhelpers.EnglishAlphabet())
	m2 := NewScoringMoveSimple(66, "8H", "WHAT", "F", testhelpers.EnglishAlphabet())
	is.True(!m1.Equals(m2, false, false))
	is.True(!m1.Equals(m2, false, true))
	is.True(m1.Equals(m2, true, true))
	is.True(!m1.Equals(m2, true, false))
}

func TestEqualsExchangeSameLettersDifferentOrder(t *testing.T) {
	is := is.New(t)
	alph := testhelpers.EnglishAlphabet()

	// Exchange DEF vs FED - same tiles, different order
	tiles1, _ := tilemapping.ToMachineWord("DEF", alph)
	tiles2, _ := tilemapping.ToMachineWord("FED", alph)
	leave, _ := tilemapping.ToMachineWord("ABC", alph)
	m1 := NewExchangeMove(tiles1, leave, alph)
	m2 := NewExchangeMove(tiles2, leave, alph)
	is.True(m1.Equals(m2, false, false)) // Should be equal for exchanges

	// Exchange ABC vs CBA - same tiles, different order
	tiles3, _ := tilemapping.ToMachineWord("ABC", alph)
	tiles4, _ := tilemapping.ToMachineWord("CBA", alph)
	leave2, _ := tilemapping.ToMachineWord("GH", alph)
	m3 := NewExchangeMove(tiles3, leave2, alph)
	m4 := NewExchangeMove(tiles4, leave2, alph)
	is.True(m3.Equals(m4, false, false)) // Should be equal for exchanges
}

// An exchange has no place on the board: the coordinates a reused move
// was last given (move generators reuse their moves) don't make two
// exchanges of the same tiles different. Autoplay called game pairs
// divergent for this.
func TestEqualsExchangeStaleCoordinates(t *testing.T) {
	is := is.New(t)
	alph := testhelpers.EnglishAlphabet()
	tiles, _ := tilemapping.ToMachineWord("GNNN", alph)
	leave, _ := tilemapping.ToMachineWord("AMN", alph)
	m1 := NewExchangeMove(tiles, leave, alph)
	m2 := &Move{}
	m2.Set(tiles, leave, 0, 7, 3, 4, true, MoveTypeExchange, alph)
	is.True(m1.Equals(m2, false, false))
	is.True(m2.Equals(m1, true, false))
	// Tile plays at different places still differ.
	word, _ := tilemapping.ToMachineWord("CAT", alph)
	p1, p2 := &Move{}, &Move{}
	p1.Set(word, leave, 10, 7, 3, 3, false, MoveTypePlay, alph)
	p2.Set(word, leave, 10, 7, 4, 3, false, MoveTypePlay, alph)
	is.True(!p1.Equals(p2, false, false))
}

func TestEqualsExchangeDifferentLetters(t *testing.T) {
	is := is.New(t)
	alph := testhelpers.EnglishAlphabet()

	// Exchange DEF vs DFG - different tiles
	tiles1, _ := tilemapping.ToMachineWord("DEF", alph)
	tiles2, _ := tilemapping.ToMachineWord("DFG", alph)
	leave, _ := tilemapping.ToMachineWord("ABC", alph)
	m1 := NewExchangeMove(tiles1, leave, alph)
	m2 := NewExchangeMove(tiles2, leave, alph)
	is.True(!m1.Equals(m2, false, false)) // Should not be equal

	// Exchange ABC vs ABD - different tiles
	tiles3, _ := tilemapping.ToMachineWord("ABC", alph)
	tiles4, _ := tilemapping.ToMachineWord("ABD", alph)
	leave2, _ := tilemapping.ToMachineWord("GH", alph)
	m3 := NewExchangeMove(tiles3, leave2, alph)
	m4 := NewExchangeMove(tiles4, leave2, alph)
	is.True(!m3.Equals(m4, false, false)) // Should not be equal
}
