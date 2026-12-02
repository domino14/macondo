package puzzles

import (
	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
)

// goMoves lists moves with Go's static player, for the tests (which run
// without the engine): every move by static equity, and the move made
// valued.
func goMoves(g *game.Game, made *move.Move) ([]*move.Move, error) {
	calc, err := equity.NewCombinedStaticCalculator(g.LexiconName(), DefaultConfig, "", "")
	if err != nil {
		return nil, err
	}
	player, err := turnplayer.NewAIStaticTurnPlayerFromGame(g, DefaultConfig, []equity.EquityCalculator{calc})
	if err != nil {
		return nil, err
	}
	moves := player.GenerateMoves(1000000)
	player.AssignEquity([]*move.Move{made}, g.Board(), g.Bag(), nil)
	return moves, nil
}
