package siuengine

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
)

// MoveFromSIU reads a move in SIU's notation as a move of the player on turn
// in g: `pass`, an exchange (`ex.ABC`), or a tile play with the tiles it
// plays through in parentheses, as the letters they are (`8G.S(CAT)TER`).
// Nothing else reads: not Macondo's dots or exch., nor through tiles
// unmarked. The play is scored on g's board, which must be up to date
// (RecalculateBoard).
func MoveFromSIU(g *game.Game, text string) (*move.Move, error) {
	alph := g.Alphabet()
	rack := g.RackFor(g.PlayerOnTurn())
	switch {
	case text == "pass":
		return move.NewPassMove(rack.TilesOn(), alph), nil
	case strings.HasPrefix(text, "ex."):
		tiles, err := tilemapping.ToMachineLetters(strings.TrimPrefix(text, "ex."), alph)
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
	if err := checkSquares(g, coords, word); err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	m, err := g.CreateAndScorePlacementMove(coords, throughAsDots(word), rack.String(), false)
	if err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	return m, nil
}

// checkSquares checks a tile play's word against the board: each tile in
// parentheses is the letter on its square, and each other tile lands on an
// empty square.
func checkSquares(g *game.Game, coords, word string) error {
	row, col, vertical := move.FromBoardGameCoords(strings.ToUpper(coords), false)
	b := g.Board()
	dim := b.Dim()
	alph := g.Alphabet()
	i, through := 0, false
	for pos := 0; pos < len(word); {
		var tile string
		switch c := word[pos]; c {
		case '(':
			if through {
				return fmt.Errorf("nested parentheses")
			}
			through = true
			pos++
			continue
		case ')':
			if !through {
				return fmt.Errorf("unopened parenthesis")
			}
			through = false
			pos++
			continue
		case '.':
			return fmt.Errorf("a square played through is its letter in parentheses, not a dot")
		case '[':
			end := strings.IndexByte(word[pos:], ']')
			if end < 0 {
				return fmt.Errorf("unclosed bracket")
			}
			tile = word[pos : pos+end+1]
			pos += end + 1
		default:
			_, size := utf8.DecodeRuneInString(word[pos:])
			tile = word[pos : pos+size]
			pos += size
		}
		r, c := row, col+i
		if vertical {
			r, c = row+i, col
		}
		i++
		if r < 0 || c < 0 || r >= dim || c >= dim {
			return fmt.Errorf("off the board")
		}
		on := b.GetLetter(r, c)
		if !through {
			if on != 0 {
				return fmt.Errorf("a tile placed on a square holding one (through tiles go in parentheses)")
			}
			continue
		}
		mls, err := tilemapping.ToMachineLetters(strings.Trim(tile, "[]"), alph)
		if err != nil || len(mls) != 1 {
			mls, err = tilemapping.ToMachineLetters(tile, alph)
		}
		if err != nil || len(mls) != 1 {
			return fmt.Errorf("tile %q", tile)
		}
		if on == 0 || on != mls[0] {
			return fmt.Errorf("square played through holds %q, not %q", on.UserVisible(alph, false), tile)
		}
	}
	if through {
		return fmt.Errorf("unclosed parenthesis")
	}
	return nil
}

// throughAsDots writes each tile in parentheses as a dot, a bracketed
// multi-character tile as one: Macondo's notation, which the game reads.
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
