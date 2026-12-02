package crosscheck

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/domino14/word-golib/kwg"

	aibot "github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/siuengine"
)

// TestMLVectorCrossCheck: the engine's value-net features of each
// candidate (`mlvec`) are Go's (game.MLVectorsForMoves), value for value,
// over games in an English and a Spanish lexicon (whose power tiles are
// its five highest-scoring letters, and some of whose tiles are digraphs).
func TestMLVectorCrossCheck(t *testing.T) {
	t.Parallel()
	e := startEngine(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	if err := e.Send("setoption name DataPath value " + dataPath); err != nil {
		t.Fatal(err)
	}
	games := 2
	if testing.Short() {
		games = 1
	}
	for _, c := range []struct{ lexicon, dist string }{{"NWL23", "english"}, {"FILE2017", "spanish"}} {
		t.Run(c.lexicon, func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", c.lexicon+".kwg")); err != nil {
				t.Skipf("no %s word graph", c.lexicon)
			}
			moves := 0
			for gi := range games {
				moves += mlVectorGame(t, e, cfg, c.lexicon, c.dist, uint64(gi))
				if t.Failed() {
					return
				}
			}
			t.Logf("%d candidates compared", moves)
		})
	}
}

// mlVectorGame plays a game, comparing the features of a sample of each
// position's candidates; it returns how many it compared.
func mlVectorGame(t *testing.T, e *Engine, cfg *config.Config, lexicon, dist string, seed uint64) int {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, lexicon, board.CrosswordGameLayout, dist, game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "a", RealName: "a"}, {Nickname: "b", RealName: "b"}}
	g, err := game.NewGame(rules, players)
	if err != nil {
		t.Fatal(err)
	}
	var bagSeed [32]byte
	copy(bagSeed[:], fmt.Sprintf("mlvec-%s-%d", lexicon, seed))
	g.SeedBag(bagSeed)
	g.StartGame()
	// The features are built by playing each candidate and taking it back.
	g.SetBackupMode(game.InteractiveGameplayMode)
	g.SetStateStackLength(1)
	rng := rand.New(rand.NewPCG(seed, 0x31ec))
	lc, err := equity.NewExhaustiveLeaveCalculator(lexicon, cfg, "")
	if err != nil {
		t.Fatal(err)
	}
	lay, err := g.MLLayout()
	if err != nil {
		t.Fatal(err)
	}
	gd, err := kwg.GetKWG(cfg.WGLConfig(), lexicon, kwg.WithDistribution(dist))
	if err != nil {
		t.Fatal(err)
	}
	gen := movegen.NewGordonGenerator(gd, g.Board(), rules.LetterDistribution())
	alph := rules.LetterDistribution().TileMapping()

	var played []*move.Move
	compared := 0
	for g.Playing() == pb.PlayState_PLAYING {
		cgpStr := g.ToCGP(true)
		if _, err := e.Command("position cgp "+cgpStr+"\nisready", "readyok"); err != nil {
			t.Fatal(err)
		}
		all := gen.GenAll(g.RackFor(g.PlayerOnTurn()), g.Bag().TilesRemaining() >= game.RackTileLimit)
		if len(all) == 0 {
			break
		}
		// A sample: the top scorer, every exchange and pass found among a
		// random dozen, and the rest random.
		sample := []*move.Move{all[0]}
		for range 12 {
			sample = append(sample, all[rng.IntN(len(all))])
		}
		for _, m := range all {
			if m.Score() > sample[0].Score() {
				sample[0] = m
			}
		}
		planes, scalars, err := g.MLVectorsForMoves(sample, lc, played)
		if err != nil {
			t.Fatal(err)
		}
		oppBingo := turnsSinceOppBingo(played)
		for i, m := range sample {
			var want strings.Builder
			want.WriteString("mlvec planes")
			for j, v := range planes[i*lay.PlaneLen : (i+1)*lay.PlaneLen] {
				switch v {
				case 0:
				case 1:
					fmt.Fprintf(&want, " %d", j)
				default:
					t.Fatalf("plane value %v at %d", v, j)
				}
			}
			want.WriteString("\nmlvec scalars")
			for _, v := range scalars[i*lay.NumScalars : (i+1)*lay.NumScalars] {
				fmt.Fprintf(&want, " %08x", math.Float32bits(v))
			}
			got, err := e.Command(fmt.Sprintf("mlvec oppbingo %d %s", oppBingo, siuengine.MoveToSIU(m, alph)), "mlvecok")
			if err != nil {
				t.Fatal(err)
			}
			if g := strings.Join(got[:len(got)-1], "\n"); g != want.String() {
				t.Fatalf("%s\n%s (opponent's turns since a bingo %d)\nengine:\n%s\nGo:\n%s",
					cgpStr, m.ShortDescription(), oppBingo, g, want.String())
			}
			compared++
		}

		// Half the time the top scorer, else a random move (exchanges and
		// passes included, for the history features).
		pick := sample[0]
		if rng.IntN(2) == 0 {
			pick = all[rng.IntN(len(all))]
		}
		chosen := new(move.Move)
		chosen.CopyFrom(pick)
		if err := g.PlayMove(chosen, true, 0); err != nil {
			t.Fatal(err)
		}
		played = append(played, chosen)
	}
	return compared
}

// turnsSinceOppBingo is Go's count for the features: the opponent's turns
// (every other move back from the last) since their last bingo.
func turnsSinceOppBingo(played []*move.Move) int {
	n := 0
	for i := len(played) - 1; i >= 0; i -= 2 {
		if played[i].Action() == move.MoveTypePlay && played[i].TilesPlayed() == game.RackTileLimit {
			break
		}
		n++
	}
	return n
}

// mlEvalModel is the value net TestMLEvalCrossCheck runs: one with an ONNX
// file, NWL23's.
const mlEvalModel = "macondo-nn-tf-nwl23p3"

// TestMLEvalCrossCheck: the engine's value-net answers (`mleval`, ONNX
// Runtime loaded by the engine) are Go's (game.MLEvaluateMoves, ONNX
// Runtime through cgo) for a sample of each position's candidates, as one
// batch, on one thread each. It needs the library (MACONDO_ONNXRUNTIME_LIB
// or onnxruntime-lib) and the model's ONNX file.
func TestMLEvalCrossCheck(t *testing.T) {
	t.Parallel()
	cfg := config.DefaultConfig()
	lib := os.Getenv("MACONDO_ONNXRUNTIME_LIB")
	if lib == "" {
		lib = cfg.GetString(config.ConfigOnnxRuntimeLib)
	}
	if lib == "" {
		t.Skip("no ONNX Runtime library; set MACONDO_ONNXRUNTIME_LIB")
	}
	dataPath := cfg.GetString(config.ConfigDataPath)
	if _, err := os.Stat(filepath.Join(dataPath, "strategy", "default", "models", mlEvalModel, "1", "model.onnx")); err != nil {
		t.Skipf("no %s model", mlEvalModel)
	}
	cfg.Set(config.ConfigTritonUseTriton, false)
	cfg.Set(config.ConfigTritonModelName, mlEvalModel)
	cfg.Set(config.ConfigOnnxRuntimeLib, lib)
	cfg.Set(config.ConfigOnnxThreads, 1)
	mlEvalCrossCheck(t, cfg, []string{
		"setoption name DataPath value " + dataPath,
		"setoption name Model value " + mlEvalModel,
		"setoption name OnnxRuntimeLib value " + lib,
		"setoption name OnnxThreads value 1",
	})
}

// TestMLEvalTritonCrossCheck: the engine's value net on a Triton server,
// over HTTP (plain and gzipped), against Go's gRPC client on the same
// server and model. MACONDO_CROSSCHECK_TRITON_HTTP and _GRPC are the
// server's addresses (host:port); MACONDO_CROSSCHECK_TRITON_MODEL a model
// it has loaded (default macondo-tf).
func TestMLEvalTritonCrossCheck(t *testing.T) {
	httpURL := os.Getenv("MACONDO_CROSSCHECK_TRITON_HTTP")
	grpcURL := os.Getenv("MACONDO_CROSSCHECK_TRITON_GRPC")
	if httpURL == "" || grpcURL == "" {
		t.Skip("no Triton server; set MACONDO_CROSSCHECK_TRITON_HTTP and MACONDO_CROSSCHECK_TRITON_GRPC")
	}
	model := os.Getenv("MACONDO_CROSSCHECK_TRITON_MODEL")
	if model == "" {
		model = "macondo-tf"
	}
	for _, compression := range []string{"none", "gzip"} {
		t.Run(compression, func(t *testing.T) {
			cfg := config.DefaultConfig()
			cfg.Set(config.ConfigTritonUseTriton, true)
			cfg.Set(config.ConfigTritonURL, grpcURL)
			cfg.Set(config.ConfigTritonModelName, model)
			mlEvalCrossCheck(t, cfg, []string{
				"setoption name DataPath value " + cfg.GetString(config.ConfigDataPath),
				"setoption name Model value " + model,
				"setoption name TritonUrl value " + httpURL,
				"setoption name TritonCompression value " + compression,
			})
		})
	}
}

// mlEvalCrossCheck plays a game, and at each turn compares the engine's
// `mleval` (set up by `options`) with Go's evaluation (set up by `cfg`) of
// a sample of the moves, bit for bit.
func mlEvalCrossCheck(t *testing.T, cfg *config.Config, options []string) {
	e := startEngine(t)
	for _, line := range options {
		if err := e.Send(line); err != nil {
			t.Fatal(err)
		}
	}

	rules, err := game.NewBasicGameRules(cfg, "NWL23", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "a"}, {Nickname: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	g.SeedBag([32]byte{'m', 'l', 'e', 'v', 'a', 'l'})
	g.StartGame()
	g.SetBackupMode(game.InteractiveGameplayMode)
	g.SetStateStackLength(1)
	rng := rand.New(rand.NewPCG(7, 0xe7a1))
	lc, err := equity.NewExhaustiveLeaveCalculator("NWL23", cfg, "")
	if err != nil {
		t.Fatal(err)
	}
	gd, err := kwg.GetKWG(cfg.WGLConfig(), "NWL23", kwg.WithDistribution("english"))
	if err != nil {
		t.Fatal(err)
	}
	gen := movegen.NewGordonGenerator(gd, g.Board(), rules.LetterDistribution())
	alph := rules.LetterDistribution().TileMapping()

	var played []*move.Move
	compared := 0
	for g.Playing() == pb.PlayState_PLAYING {
		cgpStr := g.ToCGP(true)
		if _, err := e.Command("position cgp "+cgpStr+"\nisready", "readyok"); err != nil {
			t.Fatal(err)
		}
		all := gen.GenAll(g.RackFor(g.PlayerOnTurn()), g.Bag().TilesRemaining() >= game.RackTileLimit)
		if len(all) == 0 {
			break
		}
		sample := []*move.Move{all[0]}
		for range 9 {
			sample = append(sample, all[rng.IntN(len(all))])
		}
		for _, m := range all {
			if m.Score() > sample[0].Score() {
				sample[0] = m
			}
		}
		out, err := g.MLEvaluateMoves(sample, lc, played)
		if err != nil {
			t.Fatal(err)
		}
		line := fmt.Sprintf("mleval oppbingo %d", turnsSinceOppBingo(played))
		for _, m := range sample {
			line += " " + siuengine.MoveToSIU(m, alph)
		}
		got, err := e.Command(line, "mlevalok")
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(sample)+1 {
			t.Fatalf("%s\n%s\nengine: %q", cgpStr, line, got)
		}
		for i, m := range sample {
			want := fmt.Sprintf("value %08x spread %08x", math.Float32bits(out.Value[i]), math.Float32bits(out.Spread[i]))
			if f := strings.Fields(got[i]); len(f) != 6 || strings.Join(f[2:], " ") != want {
				t.Fatalf("%s\n%s\nengine: %s\nGo:     %s (value %v spread %v)", cgpStr, m.ShortDescription(), got[i], want, out.Value[i], out.Spread[i])
			}
			compared++
		}

		pick := sample[0]
		if rng.IntN(2) == 0 {
			pick = all[rng.IntN(len(all))]
		}
		chosen := new(move.Move)
		chosen.CopyFrom(pick)
		if err := g.PlayMove(chosen, true, 0); err != nil {
			t.Fatal(err)
		}
		played = append(played, chosen)
	}
	t.Logf("%d candidates compared", compared)
}

// TestMLBotCrossCheck: the engine's ML bot (`autoplayer ... ml`, `go
// turn`) picks Go's FAST_ML_BOT's move in every position of games the Go
// bot plays against itself, on the same net through ONNX Runtime.
func TestMLBotCrossCheck(t *testing.T) {
	t.Parallel()
	cfg := config.DefaultConfig()
	lib := os.Getenv("MACONDO_ONNXRUNTIME_LIB")
	if lib == "" {
		lib = cfg.GetString(config.ConfigOnnxRuntimeLib)
	}
	if lib == "" {
		t.Skip("no ONNX Runtime library; set MACONDO_ONNXRUNTIME_LIB")
	}
	dataPath := cfg.GetString(config.ConfigDataPath)
	if _, err := os.Stat(filepath.Join(dataPath, "strategy", "default", "models", mlEvalModel, "1", "model.onnx")); err != nil {
		t.Skipf("no %s model", mlEvalModel)
	}
	cfg.Set(config.ConfigTritonUseTriton, false)
	cfg.Set(config.ConfigTritonModelName, mlEvalModel)
	cfg.Set(config.ConfigOnnxRuntimeLib, lib)
	cfg.Set(config.ConfigOnnxThreads, 1)
	e := startEngine(t)
	for _, line := range []string{
		"setoption name DataPath value " + dataPath,
		"setoption name Model value " + mlEvalModel,
		"setoption name OnnxRuntimeLib value " + lib,
		"setoption name OnnxThreads value 1",
		// The bot knows how many tiles the bag holds, as Go's does: the
		// opponent's hidden tiles are on their rack.
		"setoption name FullRacks value true",
		"autoplayer 1 ml ml",
	} {
		if err := e.Send(line); err != nil {
			t.Fatal(err)
		}
	}
	games := 2
	if testing.Short() {
		games = 1
	}
	compared := 0
	for gi := range games {
		rules, err := game.NewBasicGameRules(cfg, "NWL23", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
		if err != nil {
			t.Fatal(err)
		}
		g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "a"}, {Nickname: "b"}})
		if err != nil {
			t.Fatal(err)
		}
		g.SeedBag([32]byte{'m', 'l', 'b', 'o', 't', byte(gi)})
		g.StartGame()
		g.SetBackupMode(game.InteractiveGameplayMode)
		g.SetStateStackLength(1)
		p, err := aibot.NewBotTurnPlayerFromGame(g, &aibot.BotConfig{Config: *cfg}, pb.BotRequest_FAST_ML_BOT)
		if err != nil {
			t.Fatal(err)
		}
		var played []*move.Move
		for g.Playing() == pb.PlayState_PLAYING {
			cgpStr := g.ToCGP(true)
			p.SetLastMoves(played)
			want, err := p.BestPlay(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			got, err := e.Command(fmt.Sprintf("position cgp %s\ngo turn 1 oppbingo %d", cgpStr, turnsSinceOppBingo(played)), "bestmove")
			if err != nil {
				t.Fatal(err)
			}
			gm, err := siuengine.MoveFromSIU(g, strings.TrimPrefix(got[len(got)-1], "bestmove "))
			if err != nil {
				t.Fatalf("%s: %q: %v", cgpStr, got, err)
			}
			if !gm.Equals(want, false, false) {
				t.Fatalf("%s (opponent's turns since a bingo %d)\nengine: %s\nGo:     %s", cgpStr, turnsSinceOppBingo(played), gm.ShortDescription(), want.ShortDescription())
			}
			compared++
			chosen := new(move.Move)
			chosen.CopyFrom(want)
			if err := g.PlayMove(chosen, true, 0); err != nil {
				t.Fatal(err)
			}
			played = append(played, chosen)
		}
	}
	t.Logf("%d turns compared", compared)
}
