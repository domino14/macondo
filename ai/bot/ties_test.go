package bot

import (
	"context"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/cgp"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/movegen"
)

// A bot's best play among equal equities is the one TiebreaksBetter puts
// first (the lower row here), whatever order the moves were generated in.
// ADVISEE scores 76 at 7G and at 9G.
func TestBestPlayBreaksTies(t *testing.T) {
	is := is.New(t)
	parsed, err := cgp.ParseCGP(DefaultConfig, "15/15/15/15/15/15/15/4AGHA7/15/15/15/15/15/15/15 ADEEISV/ABELOWX 0/16 0 lex NWL23;")
	is.NoErr(err)
	g := parsed.Game
	g.RecalculateBoard()
	p, err := NewBotTurnPlayerFromGame(g, &BotConfig{Config: *DefaultConfig}, pb.BotRequest_NO_LEAVE_BOT)
	is.NoErr(err)
	p.MoveGenerator().(*movegen.GordonGenerator).SetGame(g)
	m, err := p.BestPlay(context.Background())
	is.NoErr(err)
	is.Equal(m.ShortDescription(), " 7G ADVISEE")
	is.Equal(m.Equity(), 76.0)
}
