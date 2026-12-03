package siuengine

import (
	"fmt"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
)

// MoveFromSIU reads a move in SIU's notation as a move of the player on turn
// in g: `pass`, an exchange (`ex.ABC`, or Macondo's `exch.ABC`), or a tile
// play with the tiles it plays through in parentheses (`8G.S(CAT)TER`; a
// play written with Macondo's dots, `8G.S...TER`, reads too). The play is
// scored on g's board, which must be up to date (RecalculateBoard).
func MoveFromSIU(g *game.Game, text string) (*move.Move, error) {
	alph := g.Alphabet()
	rack := g.RackFor(g.PlayerOnTurn())
	switch {
	case text == "pass":
		return move.NewPassMove(rack.TilesOn(), alph), nil
	case strings.HasPrefix(text, "ex.") || strings.HasPrefix(text, "exch."):
		_, letters, _ := strings.Cut(text, ".")
		tiles, err := tilemapping.ToMachineLetters(letters, alph)
		if err != nil {
			return nil, fmt.Errorf("siuengine: exchange %q: %w", text, err)
		}
		// A blank is tile 0: not a tile played through here.
		leave, err := tilemapping.Leave(rack.TilesOn(), tiles, false)
		if err != nil {
			return nil, fmt.Errorf("siuengine: exchange %q from %s: %w", text, rack.String(), err)
		}
		return move.NewExchangeMove(tiles, leave, alph), nil
	}
	coords, word, ok := strings.Cut(text, ".")
	if !ok || word == "" {
		return nil, fmt.Errorf("siuengine: bad move %q", text)
	}
	m, err := g.CreateAndScorePlacementMove(coords, throughAsDots(word), rack.String(), false)
	if err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	return m, nil
}

// throughAsDots writes each tile in parentheses as a dot, a bracketed
// multi-character tile as one.
func throughAsDots(word string) string {
	var b strings.Builder
	depth, bracket := 0, false
	for _, r := range word {
		switch {
		case r == '(':
			depth++
		case r == ')':
			depth--
		case depth == 0:
			b.WriteRune(r)
		case r == '[':
			bracket = true
		case r == ']':
			bracket = false
			b.WriteByte('.')
		case !bracket:
			b.WriteByte('.')
		}
	}
	return b.String()
}

// MoveToSIU writes m in SIU's notation: a tile play with the tiles it
// plays through in parentheses, as the letters they are on b
// (`8G.S(CAT)TER`), `ex.ABC`, or `pass`. b holds the tiles played through,
// before or after the move.
func MoveToSIU(m *move.Move, b *board.GameBoard, alph *tilemapping.TileMapping) string {
	switch m.Action() {
	case move.MoveTypePlay:
	case move.MoveTypeExchange:
		return "ex." + m.Tiles().UserVisible(alph)
	default:
		return "pass"
	}
	row, col, vertical := m.CoordsAndVertical()
	var sb strings.Builder
	sb.WriteString(m.BoardCoords() + ".")
	through := false
	for i, ml := range m.Tiles() {
		r, c := row, col
		if vertical {
			r += i
		} else {
			c += i
		}
		if ml == 0 {
			if !through {
				sb.WriteByte('(')
				through = true
			}
			ml = b.GetLetter(r, c)
		} else if through {
			sb.WriteByte(')')
			through = false
		}
		sb.WriteString(tilemapping.MachineWord{ml}.UserVisible(alph))
	}
	if through {
		sb.WriteByte(')')
	}
	return sb.String()
}
