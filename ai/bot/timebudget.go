package bot

import (
	"math"
	"time"

	"github.com/domino14/macondo/game"
)

// A bot's time for a turn, from the time left on its clock: the Lambda's
// rule (cmd/lambda), which the app's games against the computer keep too.

const (
	// ClockReserve is the time on a bot's clock no turn's share counts:
	// the time spent outside its searches.
	ClockReserve = 5 * time.Second
	// tilesPerTurn is how many tiles a bot plays a turn, on average.
	tilesPerTurn = 4.25
)

// TurnsLeft estimates the turns a bot has left, holding ourTiles with
// unseen tiles (the bag and the opponent's rack): the tiles still to be
// drawn shared with the opponent, and its own, at tilesPerTurn a turn.
func TurnsLeft(ourTiles, unseen int) float64 {
	inBag := max(unseen-game.RackTileLimit, 0)
	return (float64(inBag)/2 + float64(ourTiles)) / tilesPerTurn
}

// TurnShare is a turn's share of the time left on a bot's clock: the
// clock less ClockReserve over the turns left (TurnsLeft), at most
// hardLimit. With less than the reserve left, it's less than nothing:
// the caller decides what a move then takes.
func TurnShare(clock time.Duration, turnsLeft float64, hardLimit time.Duration) time.Duration {
	share := float64(clock-ClockReserve) / turnsLeft
	if math.IsNaN(share) || share > float64(hardLimit) {
		return hardLimit
	}
	return time.Duration(share)
}
