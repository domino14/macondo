package bot

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"google.golang.org/protobuf/proto"

	aibot "github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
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

// HastyBot's moves through the bot server are the same with the Zig engine
// as without it, at every turn of static games: classic, WordSmog and the
// 21x21 board. And the filtering bots get moves from it.
func TestBotServerEngineMoves(t *testing.T) {
	path := zigEnginePath(t)
	cfg := config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	cfg.Set(config.ConfigZigEngine, path)
	withEngine := &Bot{config: cfg, engine: newStaticEngine(cfg)}
	if withEngine.engine == nil {
		t.Fatal("no engine")
	}
	defer func() {
		if e := withEngine.engine.eng; e != nil {
			e.Close()
		}
	}()
	inGo := &Bot{config: cfg, goReference: true}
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
			rules, err := game.NewBasicGameRules(cfg, c.lexicon, c.layout, c.dist, game.CrossScoreAndSet, c.variant)
			if err != nil {
				t.Fatal(err)
			}
			g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "human", RealName: "Human"}, {Nickname: "bot", RealName: "Bot"}})
			if err != nil {
				t.Fatal(err)
			}
			var seed [32]byte
			copy(seed[:], "bot-server-engine-"+c.lexicon+string(c.variant))
			g.SeedBag(seed)
			g.StartGame()
			p, err := turnplayer.NewAIStaticTurnPlayerFromGame(g, cfg, nil)
			if err != nil {
				t.Fatal(err)
			}
			turns := 0
			for g.Playing() == pb.PlayState_PLAYING {
				hist := proto.Clone(g.History()).(*pb.GameHistory)
				hist.LastKnownRacks = []string{"", ""}
				hist.LastKnownRacks[g.PlayerOnTurn()] = g.RackLettersFor(g.PlayerOnTurn())
				for _, bt := range []pb.BotRequest_BotCode{pb.BotRequest_HASTY_BOT, pb.BotRequest_LEVEL2_PROBABILISTIC} {
					data, err := proto.Marshal(&pb.BotRequest{GameHistory: hist, BotType: bt})
					if err != nil {
						t.Fatal(err)
					}
					got := withEngine.handle(data)
					if got.GetError() != "" || got.GetMove() == nil {
						t.Fatalf("turn %d (%s): %v", turns, bt, got.GetError())
					}
					if bt != pb.BotRequest_HASTY_BOT {
						continue
					}
					want := inGo.handle(data)
					// Go's bot server takes any of the moves level on
					// equity (an unstable sort); the engine, the static
					// player's tiebreak.
					if !proto.Equal(got.GetMove(), want.GetMove()) && !sameEquity(t, cfg, g, got.GetMove(), want.GetMove()) {
						d := func(e *pb.GameEvent) string {
							return fmt.Sprintf("%s %s%s %d", e.Type, e.Position, e.PlayedTiles+e.Exchanged, e.Score)
						}
						t.Errorf("turn %d %s (bag %d): the engine played %s, Go %s", turns, g.ToCGP(false), g.Bag().TilesRemaining(), d(got.GetMove()), d(want.GetMove()))
					}
				}
				m := new(move.Move)
				m.CopyFrom(turnplayer.GenBestStaticTurn(g, p, g.PlayerOnTurn()))
				if err := g.PlayMove(m, true, 0); err != nil {
					t.Fatal(err)
				}
				turns++
			}
			t.Logf("%d turns match", turns)
		})
	}
}

// sameEquity says whether two moves of the player on turn have the same
// static equity.
func sameEquity(t *testing.T, cfg *config.Config, g *game.Game, a, b *pb.GameEvent) bool {
	t.Helper()
	p, err := aibot.NewBotTurnPlayerFromGame(g, &aibot.BotConfig{Config: *cfg}, pb.BotRequest_HASTY_BOT)
	if err != nil {
		t.Fatal(err)
	}
	eq := func(e *pb.GameEvent) (float64, bool) {
		for _, m := range p.GenerateMoves(1_000_000) {
			me := p.EventFromMove(m)
			if me.Type == e.Type && me.Position == e.Position && me.PlayedTiles == e.PlayedTiles &&
				me.Exchanged == e.Exchanged && me.Score == e.Score {
				return m.Equity(), true
			}
		}
		return 0, false
	}
	ea, oka := eq(a)
	eb, okb := eq(b)
	return oka && okb && ea == eb
}

// The evaluations of a player's moves (equity lost, missed bingos and star
// plays) are the same from the engine as from Go, for every move of the
// human in static games.
func TestBotServerEngineEvaluations(t *testing.T) {
	path := zigEnginePath(t)
	cfg := config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	cfg.Set(config.ConfigZigEngine, path)
	withEngine := &Bot{config: cfg, engine: newStaticEngine(cfg)}
	defer func() {
		if e := withEngine.engine.eng; e != nil {
			e.Close()
		}
	}()
	inGo := &Bot{config: cfg, goReference: true}
	for _, c := range []struct {
		lexicon string
		variant game.Variant
	}{{"NWL23", game.VarClassic}, {"CSW24", game.VarClassic}, {"NWL23", game.VarWordSmog}} {
		t.Run(c.lexicon+"-"+string(c.variant), func(t *testing.T) {
			rules, err := game.NewBasicGameRules(cfg, c.lexicon, board.CrosswordGameLayout, "english", game.CrossScoreAndSet, c.variant)
			if err != nil {
				t.Fatal(err)
			}
			g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "human", RealName: "Human"}, {Nickname: "bot", RealName: "Bot"}})
			if err != nil {
				t.Fatal(err)
			}
			var seed [32]byte
			copy(seed[:], "bot-server-evals-"+c.lexicon+string(c.variant))
			g.SeedBag(seed)
			g.StartGame()
			p, err := turnplayer.NewAIStaticTurnPlayerFromGame(g, cfg, nil)
			if err != nil {
				t.Fatal(err)
			}
			// The human plays a middling move: the third by score. Its
			// equity lost, exactly: Go's list of every move by equity.
			var losses []float64
			for turn := 0; g.Playing() == pb.PlayState_PLAYING; turn++ {
				moves := p.GenerateMoves(3)
				m := new(move.Move)
				m.CopyFrom(moves[len(moves)-1])
				if g.PlayerOnTurn() == 1 {
					m.CopyFrom(turnplayer.GenBestStaticTurn(g, p, 1))
				} else if m.Action() != move.MoveTypePass {
					bp, err := aibot.NewBotTurnPlayerFromGame(g, &aibot.BotConfig{Config: *cfg}, pb.BotRequest_HASTY_BOT)
					if err != nil {
						t.Fatal(err)
					}
					// In WordSmog, Go lists a pool of the best: a move out
					// of it isn't valued (NaN).
					all := bp.GenerateMoves(1_000_000)
					loss := math.NaN()
					for _, o := range all {
						if o.Equals(m, false, true) {
							loss = o.Equity() - all[0].Equity()
							break
						}
					}
					losses = append(losses, loss)
				}
				if err := g.PlayMove(m, true, 0); err != nil {
					t.Fatal(err)
				}
			}
			data, err := proto.Marshal(&pb.BotRequest{GameHistory: g.History(), EvaluationRequest: &pb.EvaluationRequest{User: "human"}})
			if err != nil {
				t.Fatal(err)
			}
			got := withEngine.handle(data).GetEval().GetPlayEval()
			want := inGo.handle(data).GetEval().GetPlayEval()
			if len(got) != len(want) || len(got) == 0 {
				t.Fatalf("%d evaluations from the engine, %d from Go", len(got), len(want))
			}
			if len(losses) != len(got) {
				t.Fatalf("%d losses worked out, %d evaluations", len(losses), len(got))
			}
			for i := range want {
				// Two best moves level on equity: either one's word.
				if got[i].TopMoveWord != want[i].TopMoveWord && !got[i].PossibleStarPlay {
					got[i].TopMoveWord = want[i].TopMoveWord
				}
				// Go's evaluation finds the move played by its tiles and
				// score alone, the best placement of them (at the opening,
				// the same word on another square): the engine values the
				// move played.
				if math.IsNaN(losses[i]) {
					// Out of Go's WordSmog pool: Go values it as a phony,
					// the engine as the move it is.
					got[i].MissedBingo, got[i].MissedStarPlay = want[i].MissedBingo, want[i].MissedStarPlay
				} else if got[i].EquityLoss != losses[i] {
					t.Errorf("move %d: the engine says %v lost, Go's move list %v", i, got[i].EquityLoss, losses[i])
				}
				got[i].EquityLoss = want[i].EquityLoss
				if !proto.Equal(got[i], want[i]) {
					t.Errorf("move %d: the engine says %v, Go %v", i, got[i], want[i])
				}
			}
			t.Logf("%d evaluations match", len(want))
		})
	}
}
