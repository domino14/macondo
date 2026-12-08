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
	tiles, _ := siuTiles(word, alph) // read by checkSquares
	m, err := g.CreateAndScorePlacementMove(coords, throughAsDots(tiles), rack.String(), false)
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
	tiles, err := siuTiles(word, alph)
	if err != nil {
		return err
	}
	for i, t := range tiles {
		r, c := row, col+i
		if vertical {
			r, c = row+i, col
		}
		if r < 0 || c < 0 || r >= dim || c >= dim {
			return fmt.Errorf("off the board")
		}
		on := b.GetLetter(r, c)
		if !t.through {
			if on != 0 {
				return fmt.Errorf("a tile placed on a square holding one (through tiles go in parentheses)")
			}
			continue
		}
		if on == 0 || on != t.ml {
			return fmt.Errorf("square played through holds %q, not %q", on.UserVisible(alph, false), t.text)
		}
	}
	return nil
}

// A tile of a play in SIU's notation: as written, the letter it is, and
// whether it's played through (in parentheses).
type siuTile struct {
	text    string
	ml      tilemapping.MachineLetter
	through bool
}

// siuTiles reads a tile play's word, a tile a square: a letter, a tile of
// several letters in brackets (`[CH]`), or one written bare where it can't
// be read as other tiles (Catalan's `QU`, `L·L`, `NY`: the CGP spec's
// rule), the longest tile of the alphabet first; those in parentheses are
// played through.
func siuTiles(word string, alph *tilemapping.TileMapping) ([]siuTile, error) {
	longest := 1
	for ml := tilemapping.MachineLetter(1); ml < tilemapping.MachineLetter(alph.NumLetters()); ml++ {
		longest = max(longest, utf8.RuneCountInString(alph.Letter(ml)))
	}
	var tiles []siuTile
	through := false
	for pos := 0; pos < len(word); {
		switch c := word[pos]; c {
		case '(':
			if through {
				return nil, fmt.Errorf("nested parentheses")
			}
			through = true
			pos++
			continue
		case ')':
			if !through {
				return nil, fmt.Errorf("unopened parenthesis")
			}
			through = false
			pos++
			continue
		case '.':
			return nil, fmt.Errorf("a square played through is its letter in parentheses, not a dot")
		case '[':
			end := strings.IndexByte(word[pos:], ']')
			if end < 0 {
				return nil, fmt.Errorf("unclosed bracket")
			}
			tile := word[pos : pos+end+1]
			// The alphabet's letter has its brackets (Spanish), or not.
			mls, err := tilemapping.ToMachineLetters(tile, alph)
			if err != nil || len(mls) != 1 {
				mls, err = tilemapping.ToMachineLetters(strings.Trim(tile, "[]"), alph)
			}
			if err != nil || len(mls) != 1 {
				return nil, fmt.Errorf("tile %q", tile)
			}
			tiles = append(tiles, siuTile{tile, mls[0], through})
			pos += end + 1
			continue
		}
		// The longest run of letters from here that is one tile.
		ends := make([]int, 0, longest)
		for e := pos; len(ends) < longest && e < len(word); {
			_, size := utf8.DecodeRuneInString(word[e:])
			e += size
			ends = append(ends, e)
		}
		found := false
		for k := len(ends) - 1; k >= 0; k-- {
			tile := word[pos:ends[k]]
			if mls, err := tilemapping.ToMachineLetters(tile, alph); err == nil && len(mls) == 1 && mls[0] != 0 {
				tiles = append(tiles, siuTile{tile, mls[0], through})
				pos = ends[k]
				found = true
				break
			}
		}
		if !found {
			_, size := utf8.DecodeRuneInString(word[pos:])
			return nil, fmt.Errorf("tile %q", word[pos:pos+size])
		}
	}
	if through {
		return nil, fmt.Errorf("unclosed parenthesis")
	}
	return tiles, nil
}

// throughAsDots writes each tile in parentheses as a dot, the others as
// written: Macondo's notation, which the game reads.
func throughAsDots(tiles []siuTile) string {
	var b strings.Builder
	for _, t := range tiles {
		if t.through {
			b.WriteByte('.')
		} else {
			b.WriteString(t.text)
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
