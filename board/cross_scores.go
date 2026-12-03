package board

import (
	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/move"
)

// A square's cross-score in a direction is what the tiles beside it in the
// other direction add to a word played across it: the sum of their letter
// values, 0 when they are none. Scoring a move reads them.

// GenAllCrossScores works out every square's cross-scores from the tiles
// on the board.
func (g *GameBoard) GenAllCrossScores(ld *tilemapping.LetterDistribution) {
	n := g.Dim()
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			g.genCrossScore(i, j, HorizontalDirection, ld)
		}
	}
	g.Transpose()
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			g.genCrossScore(i, j, VerticalDirection, ld)
		}
	}
	g.Transpose()
}

// UpdateCrossScoresForMove updates the cross-scores a tile play just
// placed on the board changed: beside the word it made and beside each
// word it formed across it.
func (g *GameBoard) UpdateCrossScoresForMove(m *move.Move, ld *tilemapping.LetterDistribution) {
	row, col, vertical := m.CoordsAndVertical()
	if vertical {
		g.crossScoresAcross(row, col, HorizontalDirection, m, ld)
		g.Transpose()
		g.crossScoresBeside(col, row, VerticalDirection, m, ld)
		g.Transpose()
	} else {
		g.crossScoresBeside(row, col, HorizontalDirection, m, ld)
		g.Transpose()
		g.crossScoresAcross(col, row, VerticalDirection, m, ld)
		g.Transpose()
	}
}

// crossScoresAcross updates the squares at both ends of each word a
// vertical play (here read across) formed through its new tiles.
func (g *GameBoard) crossScoresAcross(rowStart, colStart int, dir BoardDirection, m *move.Move, ld *tilemapping.LetterDistribution) {
	for row := rowStart; row < m.PlayLength()+rowStart; row++ {
		if m.Tiles()[row-rowStart] == 0 {
			// A tile already on the board: no new word across it.
			continue
		}
		rightCol := g.WordEdge(row, colStart, RightDirection)
		leftCol := g.WordEdge(row, colStart, LeftDirection)
		g.genCrossScore(row, rightCol+1, dir, ld)
		g.genCrossScore(row, leftCol-1, dir, ld)
		g.genCrossScore(row, colStart, dir, ld)
	}
}

// crossScoresBeside updates the squares along a horizontal play's own row,
// from the square before it to the square after it.
func (g *GameBoard) crossScoresBeside(rowStart, colStart int, dir BoardDirection, m *move.Move, ld *tilemapping.LetterDistribution) {
	for col := colStart - 1; col <= colStart+m.PlayLength(); col++ {
		g.genCrossScore(rowStart, col, dir, ld)
	}
}

// genCrossScore works out one square's cross-score, reading the board as
// if dir were across.
func (g *GameBoard) genCrossScore(row, col int, dir BoardDirection, ld *tilemapping.LetterDistribution) {
	if row < 0 || row >= g.Dim() || col < 0 || col >= g.Dim() {
		return
	}
	if g.HasLetter(row, col) || g.LeftAndRightEmpty(row, col) {
		g.SetCrossScore(row, col, 0, dir)
		return
	}
	score := g.TraverseBackwardsForScore(row, col-1, ld)
	if rightCol := g.WordEdge(row, col+1, RightDirection); rightCol != col {
		score += g.TraverseBackwardsForScore(row, rightCol, ld)
	}
	g.SetCrossScore(row, col, score, dir)
}
