package shell

import (
	"strings"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/simstats"
	"github.com/domino14/macondo/turnplayer"
)

func (sc *ShellController) placeMove(g *turnplayer.BaseTurnPlayer, play string) error {
	normalizedPlay := simstats.Normalize(play)
	m, err := g.ParseMove(
		g.PlayerOnTurn(), sc.options.lowercaseMoves, strings.Fields(normalizedPlay), false)

	if err != nil {
		return err
	}
	g.SetBackupMode(game.SimulationMode)
	log.Debug().Str("move", m.ShortDescription()).Msg("Playing move")
	err = g.PlayMove(m, false, 0)
	return err
}

func (sc *ShellController) unplaceMove(g *turnplayer.BaseTurnPlayer) {
	log.Debug().Msg("Undoing last move")
	g.UnplayLastMove()
	g.SetBackupMode(game.NoBackup)
}
