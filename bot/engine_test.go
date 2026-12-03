package bot

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// zigEnginePath is the Zig engine to test: MACONDO_ZIG_ENGINE, or the one
// `zig build` makes in zigcore/. The tests that need it skip without one.
func zigEnginePath(t *testing.T) string {
	t.Helper()
	if p := os.Getenv("MACONDO_ZIG_ENGINE"); p != "" {
		return p
	}
	p, err := filepath.Abs(filepath.Join("..", "zigcore", "zig-out", "bin", "macondo-zig"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(p); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	return p
}

// engineBot is a bot server with the Zig engine, closed when the test ends.
func engineBot(t *testing.T) (*Bot, *config.Config) {
	t.Helper()
	path := zigEnginePath(t)
	cfg := config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	cfg.Set(config.ConfigZigEngine, path)
	b := &Bot{config: cfg, engine: newStaticEngine(cfg)}
	if b.engine == nil {
		t.Fatal("no engine")
	}
	t.Cleanup(func() {
		if e := b.engine.eng; e != nil {
			e.Close()
		}
	})
	return b, cfg
}

// newTestGame starts a seeded game between "human" and "bot".
func newTestGame(t *testing.T, cfg *config.Config, lexicon, layout, dist string, variant game.Variant, seed string) *game.Game {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, lexicon, layout, dist, game.CrossScoreAndSet, variant)
	if err != nil {
		t.Fatal(err)
	}
	g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "human", RealName: "Human"}, {Nickname: "bot", RealName: "Bot"}})
	if err != nil {
		t.Fatal(err)
	}
	var s [32]byte
	copy(s[:], seed)
	g.SeedBag(s)
	g.StartGame()
	return g
}

// engineMoves lists the moves of the player on turn by static equity, best
// first, from the engine.
func engineMoves(t *testing.T, b *Bot, g *game.Game, n int) []*move.Move {
	t.Helper()
	if err := b.engine.start(); err != nil {
		t.Fatal(err)
	}
	_, lines, err := b.engine.eng.Search(g.ToCGP(false), fmt.Sprintf("gen top %d", n), staticEngineLimit)
	if err != nil {
		t.Fatal(err)
	}
	var moves []*move.Move
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 4 || f[0] != "info" || f[1] != "gen" || f[2] != "move" {
			continue
		}
		m, err := siuengine.MoveFromSIU(g, f[3])
		if err != nil {
			t.Fatal(err)
		}
		moves = append(moves, m)
	}
	if len(moves) == 0 {
		t.Fatal("the engine listed no moves")
	}
	return moves
}

// The bot server plays whole games through the engine, HastyBot and a
// filtering bot, in classic, WordSmog and on the 21x21 board: every move it
// sends is legal, and HastyBot's is the best by static equity.
func TestBotServerEngineMoves(t *testing.T) {
	b, cfg := engineBot(t)
	for _, c := range []struct {
		lexicon, layout, dist string
		variant               game.Variant
	}{
		{"NWL23", board.CrosswordGameLayout, "english", game.VarClassic},
		{"CSW24", board.CrosswordGameLayout, "english", game.VarClassic},
		{"NWL23", board.CrosswordGameLayout, "english", game.VarWordSmog},
		{"CSW24", board.SuperCrosswordGameLayout, "english_super", game.VarClassicSuper},
	} {
		t.Run(c.lexicon+"-"+string(c.variant), func(t *testing.T) {
			g := newTestGame(t, cfg, c.lexicon, c.layout, c.dist, c.variant, "bot-server-engine-"+c.lexicon+string(c.variant))
			turns := 0
			for g.Playing() == pb.PlayState_PLAYING {
				hist := proto.Clone(g.History()).(*pb.GameHistory)
				hist.LastKnownRacks = []string{"", ""}
				hist.LastKnownRacks[g.PlayerOnTurn()] = g.RackLettersFor(g.PlayerOnTurn())
				var hasty *pb.GameEvent
				for _, bt := range []pb.BotRequest_BotCode{pb.BotRequest_LEVEL2_PROBABILISTIC, pb.BotRequest_HASTY_BOT} {
					data, err := proto.Marshal(&pb.BotRequest{GameHistory: hist, BotType: bt})
					if err != nil {
						t.Fatal(err)
					}
					got := b.handle(data)
					if got.GetError() != "" || got.GetMove() == nil {
						t.Fatalf("turn %d (%s): %v", turns, bt, got.GetError())
					}
					m, err := game.MoveFromEvent(got.GetMove(), g.Alphabet(), g.Board())
					if err != nil {
						t.Fatalf("turn %d (%s): %v", turns, bt, err)
					}
					if m.Action() == move.MoveTypePlay {
						if _, err := g.ValidateMove(m); err != nil {
							t.Fatalf("turn %d (%s): %v", turns, bt, err)
						}
					}
					hasty = got.GetMove()
				}
				best := engineMoves(t, b, g, 1)[0]
				if e := g.EventFromMove(best); e.Position != hasty.Position || e.PlayedTiles != hasty.PlayedTiles ||
					e.Exchanged != hasty.Exchanged || e.Score != hasty.Score {
					t.Fatalf("turn %d %s: HastyBot played %v, the best is %v", turns, g.ToCGP(false), hasty, e)
				}
				m, err := game.MoveFromEvent(hasty, g.Alphabet(), g.Board())
				if err != nil {
					t.Fatal(err)
				}
				if err := g.PlayMove(m, true, 0); err != nil {
					t.Fatal(err)
				}
				turns++
			}
			t.Logf("%d turns", turns)
		})
	}
}

// The human's moves are evaluated, one evaluation each: a top move gives up
// nothing, any other the equity between them, and a missed bingo is one the
// best move is and the move played isn't.
func TestBotServerEngineEvaluations(t *testing.T) {
	b, cfg := engineBot(t)
	for _, c := range []struct {
		lexicon string
		variant game.Variant
	}{{"NWL23", game.VarClassic}, {"CSW24", game.VarClassic}, {"NWL23", game.VarWordSmog}} {
		t.Run(c.lexicon+"-"+string(c.variant), func(t *testing.T) {
			g := newTestGame(t, cfg, c.lexicon, board.CrosswordGameLayout, "english", c.variant, "bot-server-evals-"+c.lexicon+string(c.variant))
			// The human plays the best move on even turns and the third
			// best on odd ones; the bot, the best.
			type played struct {
				best, bingo, bestBingo bool
			}
			var human []played
			for turn := 0; g.Playing() == pb.PlayState_PLAYING; turn++ {
				moves := engineMoves(t, b, g, 3)
				m := moves[0]
				if g.PlayerOnTurn() == 0 {
					if turn%4 == 2 {
						m = moves[len(moves)-1]
					}
					if m.Action() == move.MoveTypePlay || m.Action() == move.MoveTypeExchange {
						bingo := func(m *move.Move) bool {
							return m.Action() == move.MoveTypePlay && m.TilesPlayed() == game.RackTileLimit
						}
						human = append(human, played{m == moves[0], bingo(m), bingo(moves[0])})
					}
				}
				if err := g.PlayMove(m, true, 0); err != nil {
					t.Fatal(err)
				}
			}
			data, err := proto.Marshal(&pb.BotRequest{GameHistory: g.History(), EvaluationRequest: &pb.EvaluationRequest{User: "human"}})
			if err != nil {
				t.Fatal(err)
			}
			got := b.handle(data).GetEval().GetPlayEval()
			if len(got) != len(human) || len(got) == 0 {
				t.Fatalf("%d evaluations, %d moves", len(got), len(human))
			}
			for i, h := range human {
				e := got[i]
				if h.best && e.EquityLoss != 0 || !h.best && e.EquityLoss > 0 {
					t.Errorf("move %d (best %v): %v lost", i, h.best, e.EquityLoss)
				}
				if e.TopIsBingo != h.bestBingo || e.MissedBingo != (h.bestBingo && !h.bingo) {
					t.Errorf("move %d: %v", i, e)
				}
			}
			t.Logf("%d evaluations", len(got))
		})
	}
}
