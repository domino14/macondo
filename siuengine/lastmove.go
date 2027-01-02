package siuengine

import (
	"errors"
	"fmt"
	"math/bits"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/game"
)

// LastMove is the move a CGP's lm operation says led to its position: the
// opponent's.
type LastMove struct {
	// Move is the move in SIU's notation (`J11.(WO)E`, `ex.3`, `pass`,
	// `phony.8D.WORD`).
	Move string
	// Placed are the squares a tile play put its tiles on, [row, column];
	// none for another move.
	Placed [][2]int
}

// ReadLastMove reads lm, the argument of a CGP's lm operation (the move,
// and its score if given), against g's board, which shows the move made.
// It refuses what the engine would (`bad-position bad-last-move`), saying
// why.
func ReadLastMove(g *game.Game, lm string) (*LastMove, error) {
	p, err := parseLastMove(g, lm)
	if err != nil {
		return nil, err
	}
	out := &LastMove{Move: p.text}
	score := 0
	if p.tiles != nil {
		placed := 0
		for i, t := range p.tiles {
			if !t.through {
				placed |= 1 << i
				r, c := p.square(i)
				out.Placed = append(out.Placed, [2]int{r, c})
			}
		}
		if score, err = p.score(placed); err != nil {
			return nil, err
		}
		// With no score to check it by, a play marking no tile as played
		// through, which no game's board could have had made on it.
		if !p.scored && len(out.Placed) == len(p.tiles) && !connected(p.before(placed)) {
			return nil, errors.New("it doesn't say which tiles it played through, nor its score")
		}
	}
	if p.scored && p.given != score {
		return nil, fmt.Errorf("it scores %d there, not %d", score, p.given)
	}
	return out, nil
}

// RepairLastMove is lm, a tile play ReadLastMove refuses, written without
// saying which tiles it played through, with those in parentheses: `J11.WOE
// 6` is `J11.(WO)E 6`. Only if its score is given, and just one choice of
// them is a legal play of that score, onto a board a game could have had;
// false otherwise.
func RepairLastMove(g *game.Game, lm string) (string, bool) {
	p, err := parseLastMove(g, lm)
	if err != nil || p.tiles == nil || !p.scored || strings.Contains(p.text, "(") {
		return "", false
	}
	found := 0
	for placed := 1; placed < 1<<len(p.tiles); placed++ {
		if bits.OnesCount(uint(placed)) > g.RackSize() {
			continue
		}
		score, err := p.score(placed)
		if err != nil || score != p.given || !connected(p.before(placed)) {
			continue
		}
		if found != 0 {
			return "", false
		}
		found = placed
	}
	if found == 0 {
		return "", false
	}
	coords, _, _ := strings.Cut(p.text, ".")
	var sb strings.Builder
	sb.WriteString(coords + ".")
	through := false
	for i, t := range p.tiles {
		if now := found>>i&1 == 0; now != through {
			through = now
			if through {
				sb.WriteByte('(')
			} else {
				sb.WriteByte(')')
			}
		}
		sb.WriteString(t.text)
	}
	if through {
		sb.WriteByte(')')
	}
	return fmt.Sprintf("%s %d", sb.String(), p.given), true
}

// lastMove is an lm operation's argument read: its move and its score, if
// it gives one; and for a tile play, its tiles, all on g's board.
type lastMove struct {
	g        *game.Game
	text     string
	given    int
	scored   bool
	row, col int
	vertical bool
	tiles    []siuTile
	// bare is the board without the play's whole word, its cross-scores
	// those of the squares the word is on: they are of the tiles across
	// it, whichever of its own tiles were there.
	bare *board.GameBoard
}

func parseLastMove(g *game.Game, lm string) (*lastMove, error) {
	f := strings.Fields(lm)
	if len(f) == 0 || len(f) > 2 {
		return nil, errors.New("it should be a move, and its score")
	}
	p := &lastMove{g: g, text: f[0]}
	if len(f) == 2 {
		n, err := strconv.Atoi(f[1])
		if err != nil {
			return nil, fmt.Errorf("%q isn't a score", f[1])
		}
		p.given, p.scored = n, true
	}
	if p.text == "pass" {
		return p, nil
	}
	if ex, ok := strings.CutPrefix(p.text, "ex."); ok {
		n, err := strconv.Atoi(ex)
		if err != nil {
			mls, err := exchangeTiles(ex, g.Alphabet())
			if err != nil {
				return nil, err
			}
			n = len(mls)
		}
		if n < 1 || n > g.RackSize() {
			return nil, fmt.Errorf("an exchange is of 1 to %d tiles", g.RackSize())
		}
		return p, nil
	}
	play, phony := strings.CutPrefix(p.text, "phony.")
	coords, word, ok := strings.Cut(play, ".")
	if !ok || word == "" {
		return nil, errors.New("it isn't a move, such as 8G.S(CAT)TER")
	}
	var err error
	if p.row, p.col, p.vertical, err = parseCoords(coords); err != nil {
		return nil, err
	}
	tiles, err := newMoveReader(g).tiles(word)
	if err != nil {
		return nil, err
	}
	if phony {
		return p, nil // its tiles came off the board
	}
	p.tiles = tiles
	b := g.Board()
	p.bare = b.Copy()
	for i, t := range tiles {
		r, c := p.square(i)
		if r < 0 || c < 0 || r >= b.Dim() || c >= b.Dim() {
			return nil, errors.New("it goes off the board")
		}
		if b.GetLetter(r, c) != t.ml {
			return nil, fmt.Errorf("the board doesn't have %s there", word)
		}
		p.bare.SetLetter(r, c, 0)
	}
	p.bare.GenAllCrossScores(g.Rules().LetterDistribution())
	return p, nil
}

// square is where the play's tile i is.
func (p *lastMove) square(i int) (row, col int) {
	if p.vertical {
		return p.row + i, p.col
	}
	return p.row, p.col + i
}

// before is the board before the play, its new tiles the set placed (bit i
// for tile i).
func (p *lastMove) before(placed int) *board.GameBoard {
	b := p.bare.Copy()
	for i, t := range p.tiles {
		if placed>>i&1 == 0 {
			r, c := p.square(i)
			b.SetLetter(r, c, t.ml)
		}
	}
	n := 0
	for _, ml := range b.GetSquares() {
		if ml != 0 {
			n++
		}
	}
	b.TestSetTilesPlayed(n)
	return b
}

// score is the play's score, its new tiles the set placed; an error if it
// isn't a legal play then.
func (p *lastMove) score(placed int) (int, error) {
	if placed == 0 {
		return 0, errors.New("it puts no tile on the board")
	}
	b := p.before(placed)
	word := make(tilemapping.MachineWord, len(p.tiles))
	for i, t := range p.tiles {
		if placed>>i&1 == 1 {
			word[i] = t.ml
		}
	}
	if err := b.ErrorIfIllegalPlay(p.row, p.col, p.vertical, word); err != nil {
		return 0, err
	}
	row, col, across := p.row, p.col, board.VerticalDirection
	if p.vertical {
		row, col, across = p.col, p.row, board.HorizontalDirection
		b.Transpose()
	}
	return b.ScoreWord(word, row, col, bits.OnesCount(uint(placed)), across, p.g.Rules().LetterDistribution()), nil
}

// connected is whether the board is empty, or has its tiles all joined and
// one on the center square, as a game's has.
func connected(b *board.GameBoard) bool {
	dim, mid := b.Dim(), b.Dim()/2
	if b.TilesPlayed() == 0 {
		return true
	}
	if b.GetLetter(mid, mid) == 0 {
		return false
	}
	seen := map[[2]int]bool{{mid, mid}: true}
	for next := [][2]int{{mid, mid}}; len(next) > 0; {
		sq := next[len(next)-1]
		next = next[:len(next)-1]
		for _, d := range [][2]int{{0, 1}, {1, 0}, {0, -1}, {-1, 0}} {
			to := [2]int{sq[0] + d[0], sq[1] + d[1]}
			if to[0] < 0 || to[1] < 0 || to[0] >= dim || to[1] >= dim || seen[to] || b.GetLetter(to[0], to[1]) == 0 {
				continue
			}
			seen[to] = true
			next = append(next, to)
		}
	}
	return len(seen) == b.TilesPlayed()
}
