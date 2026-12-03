package automatic

import (
	"context"
	"encoding/binary"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// enginePlayer is a bot the Zig engine plays in a game Macondo referees.
// The engine plays its turn with `go turn`, as its own autoplay would.
type enginePlayer struct {
	runner *GameRunner
	// slot is its autoplayer in the engine: 1 or 2.
	slot int
	code pb.BotRequest_BotCode
}

// engineTurnLimit bounds an engine turn: its budgets end it long before.
const engineTurnLimit = time.Hour

func (p *enginePlayer) GetBotType() pb.BotRequest_BotCode { return p.code }

func (p *enginePlayer) BestPlay(ctx context.Context) (*move.Move, error) {
	g := p.runner.game
	seed := binary.LittleEndian.Uint64(p.runner.seed[:8])
	best, lines, err := p.runner.engine.Search(g.RefereeCGP(),
		fmt.Sprintf("turn %d seed %d turn %d oppbingo %d", p.slot, seed, g.Turn(), game.MLTurnsSinceLastOppBingo(p.runner.played)), engineTurnLimit)
	if err != nil {
		return nil, fmt.Errorf("engine turn: %w", err)
	}
	m, err := siuengine.MoveFromSIU(g, best)
	if err != nil {
		return nil, err
	}
	// The log's equity, as the bot valued the move.
	for _, l := range lines {
		if eq, ok := strings.CutPrefix(l, "info turn eq "); ok {
			if v, err := strconv.ParseFloat(eq, 64); err == nil {
				m.SetEquity(v)
			}
		}
	}
	return m, nil
}
