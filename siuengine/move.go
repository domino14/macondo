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
	return newMoveReader(g).read(text)
}

// moveReader reads moves of the player on turn in one position. ListMoves
// reads thousands of them in a position, so what is the same for all of them
// is worked out once: the rack, the alphabet's longest tile, and which runs of
// letters are a tile.
type moveReader struct {
	g       *game.Game
	alph    *tilemapping.TileMapping
	rack    tilemapping.MachineWord
	longest int
	// oneTile remembers whether a run of letters reads as a single tile, and
	// which.
	oneTile map[string]oneTileReading
	ends    []int // scratch for tiles
}

type oneTileReading struct {
	ml tilemapping.MachineLetter
	ok bool
}

func newMoveReader(g *game.Game) *moveReader {
	alph := g.Alphabet()
	longest := 1
	for ml := tilemapping.MachineLetter(1); ml < tilemapping.MachineLetter(alph.NumLetters()); ml++ {
		longest = max(longest, utf8.RuneCountInString(alph.Letter(ml)))
	}
	return &moveReader{
		g:       g,
		alph:    alph,
		rack:    g.RackFor(g.PlayerOnTurn()).TilesOn(),
		longest: longest,
		oneTile: map[string]oneTileReading{},
		ends:    make([]int, 0, longest),
	}
}

func (r *moveReader) read(text string) (*move.Move, error) {
	switch {
	case text == "pass":
		return move.NewPassMove(r.rack, r.alph), nil
	case strings.HasPrefix(text, "ex."):
		tiles, err := exchangeTiles(strings.TrimPrefix(text, "ex."), r.alph)
		if err != nil {
			return nil, fmt.Errorf("siuengine: exchange %q: %w", text, err)
		}
		// A blank is tile 0: not a tile played through here.
		leave, err := r.alph.Leave(r.rack, tiles, false)
		if err != nil {
			return nil, fmt.Errorf("siuengine: exchange %q from %s: %w", text,
				r.rack.UserVisible(r.alph), err)
		}
		return move.NewExchangeMove(tiles, leave, r.alph), nil
	}
	coords, word, ok := strings.Cut(text, ".")
	if !ok || word == "" {
		return nil, fmt.Errorf("siuengine: bad move %q", text)
	}
	row, col, vertical, err := parseCoords(coords)
	if err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	tiles, err := r.tiles(word)
	if err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	if err := r.checkSquares(row, col, vertical, tiles); err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	mw := make(tilemapping.MachineWord, len(tiles))
	for i, t := range tiles {
		if !t.through {
			mw[i] = t.ml
		}
	}
	m, err := r.g.ScorePlacementMove(row, col, vertical, mw, r.rack)
	if err != nil {
		return nil, fmt.Errorf("siuengine: move %q: %w", text, err)
	}
	return m, nil
}

// parseCoords reads a tile play's square and direction: a row number then a
// column letter across (`8G`), the letter first down (`G8`), either case.
func parseCoords(coords string) (row, col int, vertical bool, err error) {
	if len(coords) < 2 {
		return 0, 0, false, fmt.Errorf("bad coordinates %q", coords)
	}
	letter, digits := coords[len(coords)-1], coords[:len(coords)-1]
	if isLetter(coords[0]) {
		letter, digits, vertical = coords[0], coords[1:], true
	}
	if !isLetter(letter) {
		return 0, 0, false, fmt.Errorf("bad coordinates %q", coords)
	}
	n := 0
	for i := 0; i < len(digits); i++ {
		if digits[i] < '0' || digits[i] > '9' {
			return 0, 0, false, fmt.Errorf("bad coordinates %q", coords)
		}
		n = n*10 + int(digits[i]-'0')
	}
	if n < 1 {
		return 0, 0, false, fmt.Errorf("bad coordinates %q", coords)
	}
	return n - 1, int(letter|0x20) - 'a', vertical, nil
}

func isLetter(c byte) bool {
	return c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z'
}

// checkSquares checks a tile play's tiles against the board: each tile in
// parentheses is the letter on its square, and each other tile lands on an
// empty square.
func (r *moveReader) checkSquares(row, col int, vertical bool, tiles []siuTile) error {
	b := r.g.Board()
	dim := b.Dim()
	for i, t := range tiles {
		rr, cc := row, col+i
		if vertical {
			rr, cc = row+i, col
		}
		if rr < 0 || cc < 0 || rr >= dim || cc >= dim {
			return fmt.Errorf("off the board")
		}
		on := b.GetLetter(rr, cc)
		if !t.through {
			if on != 0 {
				return fmt.Errorf("a tile placed on a square holding one (through tiles go in parentheses)")
			}
			continue
		}
		if on == 0 || on != t.ml {
			return fmt.Errorf("square played through holds %q, not %q", on.UserVisible(r.alph, false), t.text)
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

// readOne reads text as a single tile of the alphabet, if it is one.
func (r *moveReader) readOne(text string) (tilemapping.MachineLetter, bool) {
	if got, seen := r.oneTile[text]; seen {
		return got.ml, got.ok
	}
	mls, err := tilemapping.ToMachineLetters(text, r.alph)
	got := oneTileReading{ok: err == nil && len(mls) == 1}
	if got.ok {
		got.ml = mls[0]
	}
	r.oneTile[text] = got
	return got.ml, got.ok
}

// tiles reads a tile play's word, a tile a square: a letter, a tile of
// several letters in brackets (`[CH]`), or one written bare where it can't
// be read as other tiles (Catalan's `QU`, `L·L`, `NY`: the CGP spec's
// rule), the longest tile of the alphabet first; those in parentheses are
// played through.
func (r *moveReader) tiles(word string) ([]siuTile, error) {
	tiles := make([]siuTile, 0, len(word))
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
		case '?':
			// A designated blank on a bracketed tile: ?[17] (one on a
			// tile without brackets, ?5, reads below as one tile).
			if pos+1 < len(word) && word[pos+1] == '[' {
				end := strings.IndexByte(word[pos:], ']')
				if end < 0 {
					return nil, fmt.Errorf("unclosed bracket")
				}
				tile := word[pos : pos+end+1]
				ml, ok := r.readOne(tile)
				if !ok || !ml.IsBlanked() {
					return nil, fmt.Errorf("tile %q", tile)
				}
				tiles = append(tiles, siuTile{tile, ml, through})
				pos += end + 1
				continue
			}
		case '[':
			end := strings.IndexByte(word[pos:], ']')
			if end < 0 {
				return nil, fmt.Errorf("unclosed bracket")
			}
			tile := word[pos : pos+end+1]
			// The alphabet's letter has its brackets (Spanish), or not.
			ml, ok := r.readOne(tile)
			if !ok {
				ml, ok = r.readOne(strings.Trim(tile, "[]"))
			}
			if !ok {
				return nil, fmt.Errorf("tile %q", tile)
			}
			tiles = append(tiles, siuTile{tile, ml, through})
			pos += end + 1
			continue
		}
		// The longest run of letters from here that is one tile.
		ends := r.ends[:0]
		for e := pos; len(ends) < r.longest && e < len(word); {
			_, size := utf8.DecodeRuneInString(word[e:])
			e += size
			ends = append(ends, e)
		}
		found := false
		for k := len(ends) - 1; k >= 0; k-- {
			tile := word[pos:ends[k]]
			if ml, ok := r.readOne(tile); ok && ml != 0 {
				tiles = append(tiles, siuTile{tile, ml, through})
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

// MoveToSIU writes m in SIU's notation: a tile play with the tiles it
// plays through in parentheses, as the letters they are on b
// (`8G.S(CAT)TER`), `ex.ABC`, or `pass`. b holds the tiles played through,
// before or after the move.
func MoveToSIU(m *move.Move, b *board.GameBoard, alph *tilemapping.TileMapping) string {
	switch m.Action() {
	case move.MoveTypePlay:
	case move.MoveTypeExchange:
		var sb strings.Builder
		sb.WriteString("ex.")
		for _, ml := range m.Tiles() {
			l := alph.Letter(ml)
			if isDigits(l) {
				// A digit tile (OMGNums'), bracketed: ex.5 is five
				// tiles not shown.
				l = "[" + l + "]"
			}
			sb.WriteString(l)
		}
		return sb.String()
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

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// exchangeTiles reads an exchange's tiles, as rack tiles (a blank is ?): a
// digit tile in brackets ([5]) where a bare digit would read as a count of
// tiles not shown.
func exchangeTiles(text string, alph *tilemapping.TileMapping) ([]tilemapping.MachineLetter, error) {
	var sb strings.Builder
	for len(text) > 0 {
		if text[0] == '[' {
			end := strings.IndexByte(text, ']')
			if end < 0 {
				return nil, fmt.Errorf("unclosed bracket")
			}
			if inner := text[1:end]; isDigits(inner) {
				if _, err := alph.Val(inner); err == nil {
					sb.WriteString(inner)
					text = text[end+1:]
					continue
				}
			}
			sb.WriteString(text[:end+1])
			text = text[end+1:]
			continue
		}
		sb.WriteByte(text[0])
		text = text[1:]
	}
	return tilemapping.ToRackLetters(sb.String(), alph)
}
