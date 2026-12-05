package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/bot/lambdaevent"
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
	rules, err := game.NewBasicGameRules(cfg, "NWL20", board.CrosswordGameLayout, "english", game.VarClassic)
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
			evt := lambdaevent.LambdaEvent{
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

// testEnginePath is the Zig engine to test, or it skips.
func testEnginePath(t *testing.T) string {
	t.Helper()
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		p, _ := filepath.Abs(filepath.Join("..", "..", "zigcore", "zig-out", "bin", "macondo-zig"))
		if _, err := os.Stat(p); err != nil {
			t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
		}
		path = p
	}
	return path
}

const openingEvent = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NWL20; tmr 30000/1000;"

// No engine, or one that won't start, and a bot type the Lambda doesn't
// play: errors, not a move from elsewhere (liwords asks again).
func TestZigEngineRequired(t *testing.T) {
	t.Setenv("MACONDO_ZIG_ENGINE", filepath.Join(t.TempDir(), "no-such-engine"))
	cfg = config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	evt := lambdaevent.LambdaEvent{CGP: openingEvent, BotType: int(pb.BotRequest_SIMMING_INFER_BOT)}
	if _, desc, err := decide(context.Background(), log.With().Logger(), evt); err == nil {
		t.Fatalf("played %s with no engine", desc)
	}
	t.Setenv("MACONDO_ZIG_ENGINE", testEnginePath(t))
	cfg = config.DefaultConfig()
	defer func() {
		if zigEngine != nil {
			zigEngine.Close()
			zigEngine = nil
		}
	}()
	evt.BotType = int(pb.BotRequest_HASTY_BOT)
	if _, desc, err := decide(context.Background(), log.With().Logger(), evt); !errors.Is(err, errBotType) {
		t.Fatalf("HastyBot: %s, %v", desc, err)
	}
}

// An engine that dies mid-search: the bot plays the engine's best move by
// static equity, on a new engine, rather than lose the turn.
func TestZigEngineStaticMoveAfterAFailure(t *testing.T) {
	t.Setenv("MACONDO_ZIG_ENGINE", testEnginePath(t))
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
	if err := startZigEngine(log.With().Logger()); err != nil {
		t.Fatal(err)
	}
	dead := zigEngine
	dead.Close()
	played := zigPlayed
	evt := lambdaevent.LambdaEvent{CGP: openingEvent, BotType: int(pb.BotRequest_SIMMING_INFER_BOT)}
	gevt, desc, err := decide(context.Background(), log.With().Logger(), evt)
	if err != nil {
		t.Fatal(err)
	}
	if zigPlayed != played || gevt.Type != pb.GameEvent_TILE_PLACEMENT_MOVE || zigEngine == nil || zigEngine == dead {
		t.Fatalf("played %s (%v)", desc, gevt)
	}
	// The best static opening: a seven-letter word for 74 or so.
	if gevt.Score < 60 {
		t.Fatalf("not the static best: %s", desc)
	}
}

// Lexicons preloaded at start are there before the first turn.
func TestZigEnginePreload(t *testing.T) {
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		p, _ := filepath.Abs(filepath.Join("..", "..", "zigcore", "zig-out", "bin", "macondo-zig"))
		if _, err := os.Stat(p); err != nil {
			t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
		}
		path = p
	}
	t.Setenv("MACONDO_ZIG_ENGINE", path)
	t.Setenv("MACONDO_ZIG_PRELOAD", "NWL20, CSW24:english, NOSUCH")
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
	preloadZig(log.With().Logger())
	// A lexicon it can't find is passed over; the engine stays.
	if zigEngine == nil {
		t.Fatal("no engine after preloading")
	}
	lines, err := zigEngine.SetPosition("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20")
	if err != nil {
		t.Fatal(err)
	}
	// Already loaded: nothing said about its word map.
	for _, l := range lines {
		if strings.HasPrefix(l, "info string wordmap") {
			t.Fatalf("loaded again: %q", lines)
		}
	}
}

// A searching bot's turn, its sims' endgame searches from the bag
// MACONDO_SIM_LEAF_BAG says (none set: the engine's own).
func TestZigGoArgsLeafBag(t *testing.T) {
	t.Setenv("MACONDO_SIM_LEAF_BAG", "")
	args, ok := zigGoArgs(pb.BotRequest_SIMMING_INFER_BOT)
	if !ok || args != "auto" {
		t.Fatalf("got %q %v", args, ok)
	}
	t.Setenv("MACONDO_SIM_LEAF_BAG", "7")
	if args, _ := zigGoArgs(pb.BotRequest_SIMMING_INFER_BOT); args != "auto leafbag 7" {
		t.Fatalf("got %q", args)
	}
	if args, _ := zigGoArgs(pb.BotRequest_SIMMING_BOT); args != "auto inferbudget 0 leafbag 7" {
		t.Fatalf("got %q", args)
	}
	t.Setenv("MACONDO_SIM_LEAF_BAG", "x")
	if args, _ := zigGoArgs(pb.BotRequest_SIMMING_BOT); args != "auto inferbudget 0" {
		t.Fatalf("got %q", args)
	}
	if _, ok := zigGoArgs(pb.BotRequest_HASTY_BOT); ok {
		t.Fatal("HastyBot searches")
	}
}
