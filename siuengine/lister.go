package siuengine

import (
	"errors"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
)

// ListLimit bounds ListMoves' searches, which answer at once.
const ListLimit = 30 * time.Second

// ListMoves is every move of the player on turn in g, best first by static
// equity, each with its equity; made (the move played there, which may be
// any) gets its equity too, a phony its score. It has the shape of
// puzzles.MoveLister, for CreatePuzzlesFromGame. The opponent's rack is
// not given to the engine: the moves are those of the rack on turn alone.
func (e *Engine) ListMoves(g *game.Game, made *move.Move) ([]*move.Move, error) {
	cgp, err := SetRackField(g.ToCGP(false), "")
	if err != nil {
		return nil, err
	}
	args := "gen top 100000"
	if made != nil {
		args += " also " + MoveToSIU(made, g.Board(), g.Alphabet())
	}
	_, lines, err := e.Search(cgp, args, ListLimit)
	var refused *RefusedError
	if made != nil && errors.As(err, &refused) && strings.HasPrefix(refused.Msg, "bad-move") {
		// A phony, which the engine can't place: valued at its score.
		made.SetEquity(float64(made.Score()))
		_, lines, err = e.Search(cgp, "gen top 100000", ListLimit)
	}
	if err != nil {
		return nil, err
	}
	var moves []*move.Move
	r := newMoveReader(g)
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 8 || f[0] != "info" || f[1] != "gen" || f[2] != "move" || f[6] != "eq" {
			continue
		}
		m, err := r.read(f[3])
		if err != nil {
			return nil, err
		}
		eq, err := strconv.ParseFloat(f[7], 64)
		if err != nil {
			return nil, err
		}
		m.SetEquity(eq)
		if made != nil && m.Equals(made, false, true) {
			made.SetEquity(eq)
		}
		moves = append(moves, m)
	}
	return moves, nil
}
