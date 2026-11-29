package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/bot"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// TestZigEnginePlaysGames plays whole games through the Lambda's decision,
// the Zig engine on both sides (one bot with inference, one without), from
// the CGPs the bot server sends: every move must be the engine's and legal
// in the Go game.
func TestZigEnginePlaysGames(t *testing.T) {
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		p, err := filepath.Abs(filepath.Join("..", "..", "zigcore", "zig-out", "bin", "macondo-zig"))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(p); err != nil {
			t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
		}
		path = p
	}
	t.Setenv("MACONDO_ZIG_ENGINE", path)
	cfg = config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	defer func() {
		if zigEngine != nil {
			zigEngine.Close()
			zigEngine = nil
		}
	}()
	rules, err := game.NewBasicGameRules(cfg, "NWL20", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	logger := log.With().Logger()
	bots := []pb.BotRequest_BotCode{pb.BotRequest_SIMMING_INFER_BOT, pb.BotRequest_SIMMING_BOT}
	for gi := range 1 {
		g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "a", RealName: "a"}, {Nickname: "b", RealName: "b"}})
		if err != nil {
			t.Fatal(err)
		}
		g.SeedBag(automatic.DeriveSeed(20261129, gi))
		g.StartGame()
		for turn := 0; g.Playing() == pb.PlayState_PLAYING; turn++ {
			// Thirty seconds on the bot's clock: a few seconds a turn.
			evt := bot.LambdaEvent{
				CGP:     g.ToCGP(true) + " tmr 30000/1000;",
				BotType: int(bots[g.PlayerOnTurn()]),
			}
			played := zigPlayed
			gevt, desc, err := decide(context.Background(), logger, evt)
			if err != nil {
				t.Fatalf("game %d turn %d (%s): %v", gi, turn, evt.CGP, err)
			}
			if zigPlayed != played+1 {
				t.Fatalf("game %d turn %d (%s): the Go bot played %s", gi, turn, evt.CGP, desc)
			}
			m, err := game.MoveFromEvent(gevt, g.Alphabet(), g.Board())
			if err != nil {
				t.Fatalf("game %d turn %d (%s): %s: %v", gi, turn, evt.CGP, desc, err)
			}
			if _, err := g.ValidateMove(m); err != nil {
				t.Fatalf("game %d turn %d (%s): %s is not legal: %v", gi, turn, evt.CGP, desc, err)
			}
			if err := g.PlayMove(m, true, 0); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("game %d: %d-%d in %d turns", gi, g.PointsFor(0), g.PointsFor(1), g.Turn())
	}
}
