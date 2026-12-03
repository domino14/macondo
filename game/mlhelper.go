package game

import (
	"math"
	"strings"
	"sync"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/word-golib/tilemapping"
)

// NN_H x NN_W is the board the net sees. The number of planes and scalars
// depends on the alphabet (see MLLayout).
const NN_H, NN_W = 15, 15

// MLVectorPool holds feature vectors (the training producer's); a vector is grown to
// the layout's row length when taken.
var MLVectorPool = sync.Pool{
	New: func() interface{} {
		return new([]float32)
	},
}

// MLSpreadScale is the tanh scale of the net's spread input and spread
// output: NormalizeSpreadForML(x) = tanh(x / MLSpreadScale).
const MLSpreadScale = 130.0

func NormalizeSpreadForML(spread float32) float32 {
	return ScaleScoreWithTanh(spread, 0.0, MLSpreadScale)
}

func ScaleScoreWithTanh(score float32, center float32, scaleFactor float32) float32 {
	// Center the score around the desired value (40 or 50)
	centered := score - center

	// Apply tanh scaling
	return float32(math.Tanh(float64(centered / scaleFactor)))
}

// MLTurnsSinceLastOppBingo counts the opponent's turns (every other entry
// of lastMoves, most recent last) back to their last bingo: a feature of
// the value net (the engine's `oppbingo`).
func MLTurnsSinceLastOppBingo(lastMoves []*move.Move) int {
	n := 0
	for i := len(lastMoves) - 1; i >= 0; i -= 2 {
		if lastMoves[i].Action() == move.MoveTypePlay && lastMoves[i].TilesPlayed() == RackTileLimit {
			// Bingo played, stop looking for more moves
			break
		}
		n++
	}
	return n
}

// MLTurnsSinceOppBingo is MLTurnsSinceLastOppBingo from the game's record
// up to the current turn: the opponent's turns back to their last bingo
// (all of them if they haven't bingoed). A play withdrawn as a phony was a
// turn, not a bingo. known is false when the record doesn't reach back
// that far: a game loaded from a position, the opponent not having
// bingoed since.
func (g *Game) MLTurnsSinceOppBingo() (n int, known bool) {
	onturn := uint32(g.PlayerOnTurn())
	evts := g.history.Events[:min(g.turnnum, len(g.history.Events))]
	withdrawn := false
	for i := len(evts) - 1; i >= 0; i-- {
		e := evts[i]
		if e.PlayerIndex == onturn {
			continue
		}
		switch e.Type {
		case pb.GameEvent_PHONY_TILES_RETURNED:
			withdrawn = true
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			if !withdrawn && g.eventTilesPlayed(e) == RackTileLimit {
				return n, true
			}
			withdrawn = false
			n++
		case pb.GameEvent_EXCHANGE, pb.GameEvent_PASS, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
			n++
		}
	}
	if g.history.StartingCgp == "" {
		return n, true
	}
	// A game loaded from a CGP: the move its lm opcode says led there was
	// made by the player who wasn't on turn then (player 1).
	if onturn == 0 {
		if lm := cgpOpcode(g.history.StartingCgp, "lm"); lm != "" {
			if g.cgpMoveTilesPlayed(lm) == RackTileLimit {
				return n, true
			}
			n++
		}
	}
	return n, false
}

// cgpMoveTilesPlayed is the number of tiles a CGP's lm move put down: 0
// for an exchange, a pass or a withdrawn phony.
func (g *Game) cgpMoveTilesPlayed(lm string) int {
	f := strings.Fields(lm)
	if len(f) == 0 || strings.HasPrefix(f[0], "phony.") {
		return 0
	}
	_, word, ok := strings.Cut(f[0], ".")
	if !ok {
		return 0
	}
	// Tiles played through are in parentheses.
	var placed strings.Builder
	depth := 0
	for _, r := range word {
		switch {
		case r == '(':
			depth++
		case r == ')':
			depth--
		case depth == 0:
			placed.WriteRune(r)
		}
	}
	mls, err := tilemapping.ToMachineLetters(placed.String(), g.alph)
	if err != nil {
		return 0
	}
	return len(mls)
}

// eventTilesPlayed is the number of tiles a play put down (not those it
// played through).
func (g *Game) eventTilesPlayed(e *pb.GameEvent) int {
	if e.IsBingo {
		return RackTileLimit
	}
	mw, err := tilemapping.ToMachineWord(e.PlayedTiles, g.letterDistribution.TileMapping())
	if err != nil {
		return 0
	}
	n := 0
	for _, t := range mw {
		if t != 0 {
			n++
		}
	}
	return n
}
