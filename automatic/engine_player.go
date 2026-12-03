package automatic

import (
	"context"
	"encoding/binary"
	"fmt"
	"time"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// enginePlayer is a bot the Zig engine plays in a game Macondo referees (a
// run the engine can't play whole: a custom bot against an engine bot). The
// engine plays its turn with `go turn`, as its own autoplay would; the HastyBot
// it wraps only samples openings and values its moves for the log.
type enginePlayer struct {
	*bot.BotTurnPlayer
	runner *GameRunner
	// slot is its autoplayer in the engine: 1 or 2.
	slot int
}

// engineTurnLimit bounds an engine turn: its budgets end it long before.
const engineTurnLimit = time.Hour

func (p *enginePlayer) BestPlay(ctx context.Context) (*move.Move, error) {
	g := p.runner.game
	seed := binary.LittleEndian.Uint64(p.runner.seed[:8])
	best, _, err := p.runner.engine.Search(g.RefereeCGP(),
		fmt.Sprintf("turn %d seed %d turn %d oppbingo %d", p.slot, seed, g.Turn(), game.MLTurnsSinceLastOppBingo(p.LastMoves())), engineTurnLimit)
	if err != nil {
		return nil, fmt.Errorf("engine turn: %w", err)
	}
	m, err := siuengine.MoveFromSIU(g, best)
	if err != nil {
		return nil, err
	}
	// The log's equity, as Macondo values the move.
	p.AssignEquity([]*move.Move{m}, g.Board(), g.Bag(), g.RackFor(g.NextPlayer()))
	return m, nil
}
