package crosscheck

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/domino14/word-golib/kwg"

	aibot "github.com/domino14/macondo/ai/bot"
	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/triton"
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
			moves, bingos := 0, false
			for gi := range games {
				n, bingo := mlVectorGame(t, e, cfg, c.lexicon, c.dist, uint64(gi))
				if t.Failed() {
					return
				}
				moves, bingos = moves+n, bingos || bingo
			}
			if c.lexicon == "NWL23" && !bingos {
				t.Error("no bingo in the games: the count of turns since one went untested")
			}
			t.Logf("%d candidates compared", moves)
		})
	}
}

// mlVectorGame plays a game, comparing the features of a sample of each
// position's candidates; it returns how many it compared.
func mlVectorGame(t *testing.T, e *Engine, cfg *config.Config, lexicon, dist string, seed uint64) (int, bool) {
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
	bingoSeen := false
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
		// The shell counts it from the game's record.
		if got := g.MLTurnsSinceOppBingo(); got != oppBingo {
			t.Fatalf("%s: the record's count of the opponent's turns since a bingo is %d, the moves' %d", cgpStr, got, oppBingo)
		}
		if oppBingo < (len(played)+1)/2 {
			bingoSeen = true
		}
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
	return compared, bingoSeen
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

// TestMLEvalGolden: the engine's value net on ONNX Runtime, one thread,
// answers testdata/mleval-golden.txt: Macondo's own answers (when it ran
// nets on ONNX Runtime itself), which the engine's matched bit for bit,
// recorded on ONNX Runtime 1.30 with the engine's `mleval` lines. Exactly
// on that library and CPU, within float rounding on others (whose kernels
// may sum in another order). It needs the library (MACONDO_ONNXRUNTIME_LIB)
// and the model, downloaded if it isn't there.
func TestMLEvalGolden(t *testing.T) {
	t.Parallel()
	cfg := config.DefaultConfig()
	lib := os.Getenv("MACONDO_ONNXRUNTIME_LIB")
	if lib == "" {
		t.Skip("no ONNX Runtime library; set MACONDO_ONNXRUNTIME_LIB")
	}
	text, err := os.ReadFile(filepath.Join("testdata", "mleval-golden.txt"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(text)), "\n")
	var model, sum string
	for _, l := range lines {
		if f := strings.Fields(l); len(f) == 3 && f[0] == "model" {
			model, sum = f[1], f[2]
		}
	}
	dataPath := cfg.GetString(config.ConfigDataPath)
	if err := game.EnsureMLModel(cfg, model, "NWL23"); err != nil {
		t.Skipf("no %s model: %v", model, err)
	}
	if got, err := mlModelSum(dataPath, model); err != nil || got != sum {
		t.Skipf("%s is not the recorded model (sha256 %s, want %s): %v", model, got, sum, err)
	}
	e := startEngine(t)
	for _, line := range []string{
		"setoption name DataPath value " + dataPath,
		"setoption name Model value " + model,
		"setoption name OnnxRuntimeLib value " + lib,
		"setoption name OnnxThreads value 1",
	} {
		if err := e.Send(line); err != nil {
			t.Fatal(err)
		}
	}
	exact, compared := 0, 0
	worst := 0.0
	for i := 0; i < len(lines); i++ {
		l := lines[i]
		switch {
		case strings.HasPrefix(l, "position "):
			if _, err := e.Command(l+"\nisready", "readyok"); err != nil {
				t.Fatal(err)
			}
		case strings.HasPrefix(l, "mleval "):
			got, err := e.Command(l, "mlevalok")
			if err != nil {
				t.Fatal(err)
			}
			for k := 0; i+1 < len(lines) && strings.HasPrefix(lines[i+1], "= "); k++ {
				i++
				want := strings.TrimPrefix(lines[i], "= ")
				if k >= len(got)-1 {
					t.Fatalf("%s\nengine: %q\nwant: %s", l, got, want)
				}
				d, err := mlevalDiff(got[k], want)
				if err != nil {
					t.Fatalf("%s\n%v", l, err)
				}
				// Values in [-1, 1] and scores in points: a few ulps of
				// either is rounding, not a different net.
				if d > 1e-4 {
					t.Fatalf("%s\nengine: %s\nwant:   %s (off by %g)", l, got[k], want, d)
				}
				if d == 0 {
					exact++
				}
				worst = max(worst, d)
				compared++
			}
		}
	}
	if compared == 0 {
		t.Fatal("no candidates in the golden file")
	}
	t.Logf("%d candidates compared, %d exactly, largest difference %g", compared, exact, worst)
}

// mlevalDiff is the largest difference between two `mleval` lines'
// outputs (relative for those beyond 1 in size), an error if they aren't
// the same move and outputs.
func mlevalDiff(got, want string) (float64, error) {
	g, w := strings.Fields(got), strings.Fields(want)
	if len(g) != len(w) || len(g) < 4 || g[1] != w[1] {
		return 0, fmt.Errorf("engine: %s\nwant:   %s", got, want)
	}
	worst := 0.0
	for i := 2; i+1 < len(g); i += 2 {
		if g[i] != w[i] {
			return 0, fmt.Errorf("engine: %s\nwant:   %s", got, want)
		}
		a, err1 := strconv.ParseUint(g[i+1], 16, 32)
		b, err2 := strconv.ParseUint(w[i+1], 16, 32)
		if err1 != nil || err2 != nil {
			return 0, fmt.Errorf("engine: %s\nwant:   %s", got, want)
		}
		x, y := float64(math.Float32frombits(uint32(a))), float64(math.Float32frombits(uint32(b)))
		worst = max(worst, math.Abs(x-y)/max(1, math.Abs(y)))
	}
	return worst, nil
}

// mlModelSum is the SHA-256 of a model's ONNX file, in hex.
func mlModelSum(dataPath, name string) (string, error) {
	b, err := os.ReadFile(filepath.Join(dataPath, "strategy", "default", "models", name, "1", "model.onnx"))
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(b)), nil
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
			want := mlevalWant(out, i)
			if f := strings.Fields(got[i]); len(f) < 6 || strings.Join(f[2:], " ") != want {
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

// mlevalWant is the engine's `mleval` line for candidate i, after the
// move: Go's outputs' bits.
func mlevalWant(out *triton.ModelOutputs, i int) string {
	spread := float32(0)
	if i < len(out.Spread) {
		spread = out.Spread[i]
	}
	want := fmt.Sprintf("value %08x spread %08x", math.Float32bits(out.Value[i]), math.Float32bits(spread))
	if i < len(out.BingoProb) {
		want += fmt.Sprintf(" oppbingoprob %08x", math.Float32bits(out.BingoProb[i]))
	}
	if i < len(out.OppScore) {
		want += fmt.Sprintf(" oppscore %08x", math.Float32bits(out.OppScore[i]))
	}
	return want
}

// TestMLBotCrossCheck: the engine's ML bot (`autoplayer ... ml`, `go
// turn`) picks Go's FAST_ML_BOT's move in every position of games the Go
// bot plays against itself, on the same net and Triton server (the engine
// over HTTP, Go over gRPC). MACONDO_CROSSCHECK_TRITON_HTTP, _GRPC and
// _MODEL as for TestMLEvalTritonCrossCheck.
func TestMLBotCrossCheck(t *testing.T) {
	t.Parallel()
	httpURL := os.Getenv("MACONDO_CROSSCHECK_TRITON_HTTP")
	grpcURL := os.Getenv("MACONDO_CROSSCHECK_TRITON_GRPC")
	if httpURL == "" || grpcURL == "" {
		t.Skip("no Triton server; set MACONDO_CROSSCHECK_TRITON_HTTP and MACONDO_CROSSCHECK_TRITON_GRPC")
	}
	model := os.Getenv("MACONDO_CROSSCHECK_TRITON_MODEL")
	if model == "" {
		model = "macondo-tf"
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigTritonUseTriton, true)
	cfg.Set(config.ConfigTritonURL, grpcURL)
	cfg.Set(config.ConfigTritonModelName, model)
	e := startEngine(t)
	for _, line := range []string{
		"setoption name DataPath value " + cfg.GetString(config.ConfigDataPath),
		"setoption name Model value " + model,
		"setoption name TritonUrl value " + httpURL,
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

// TestMLAutoplayCrossCheck: the engine's own autoplay of the ML bot
// against HastyBot (`autoplay ... log pairs`, as Macondo's matches run),
// replayed in Go from the same seeds: at every turn Go's FAST_ML_BOT, told
// the game's moves so far, or Go's HastyBot picks the move the engine's
// log shows. Every input of the net (the opponent's turns since their last
// bingo included, which only the engine's autoplay counts itself) is
// Go's. MACONDO_CROSSCHECK_TRITON_HTTP, _GRPC and _MODEL as for
// TestMLEvalTritonCrossCheck; MACONDO_CROSSCHECK_ML_GAMES pairs (default 5).
func TestMLAutoplayCrossCheck(t *testing.T) {
	t.Parallel()
	httpURL := os.Getenv("MACONDO_CROSSCHECK_TRITON_HTTP")
	grpcURL := os.Getenv("MACONDO_CROSSCHECK_TRITON_GRPC")
	if httpURL == "" || grpcURL == "" {
		t.Skip("no Triton server; set MACONDO_CROSSCHECK_TRITON_HTTP and MACONDO_CROSSCHECK_TRITON_GRPC")
	}
	model := os.Getenv("MACONDO_CROSSCHECK_TRITON_MODEL")
	if model == "" {
		model = "macondo-tf"
	}
	pairs := 5
	if n, err := strconv.Atoi(os.Getenv("MACONDO_CROSSCHECK_ML_GAMES")); err == nil && n > 0 {
		pairs = n
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigTritonUseTriton, true)
	cfg.Set(config.ConfigTritonURL, grpcURL)
	cfg.Set(config.ConfigTritonModelName, model)
	e := startEngine(t)
	const master = 20261202
	for _, line := range []string{
		"setoption name DataPath value " + cfg.GetString(config.ConfigDataPath),
		"setoption name TritonUrl value " + httpURL,
		"setoption name Threads value 1",
		"position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23; ld english;",
		"autoplayer 1 ml ml model " + model,
		"autoplayer 2 hasty gen",
	} {
		if err := e.Send(line); err != nil {
			t.Fatal(err)
		}
	}
	lines, err := e.Command(fmt.Sprintf("autoplay games %d seed %d log pairs threads 1", 2*pairs, master), "autoplayok")
	if err != nil {
		t.Fatal(err)
	}
	// One game at a time, in order (one thread): a game's turns count up
	// from 1 (a pair's two games share a game ID).
	var games [][][]string
	for _, l := range lines {
		if row, ok := strings.CutPrefix(l, "logturn "); ok {
			f := strings.Split(row, ",")
			if f[2] == "1" {
				games = append(games, nil)
			}
			if len(games) == 0 {
				t.Fatalf("a game's first row isn't turn 1: %q", l)
			}
			games[len(games)-1] = append(games[len(games)-1], f)
		} else if strings.HasPrefix(l, "info string error") {
			t.Fatal(l)
		}
	}
	if len(games) != 2*pairs {
		t.Fatalf("%d games logged, want %d", len(games), 2*pairs)
	}
	mlTurns, afterBingo, reracked := 0, 0, 0
	for gi, rows := range games {
		rules, err := game.NewBasicGameRules(cfg, "NWL23", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
		if err != nil {
			t.Fatal(err)
		}
		g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "p1", RealName: "p1"}, {Nickname: "p2", RealName: "p2"}})
		if err != nil {
			t.Fatal(err)
		}
		// The seat moving first draws the pair's first tiles, whichever
		// bot it is (the log's player column says which bot moved).
		g.SetPairedBagMode(true)
		g.SeedBag(automatic.DeriveSeed(master, gi/2))
		g.StartGame()
		g.SetBackupMode(game.InteractiveGameplayMode)
		g.SetStateStackLength(1)
		ml, err := aibot.NewBotTurnPlayerFromGame(g, &aibot.BotConfig{Config: *cfg}, pb.BotRequest_FAST_ML_BOT)
		if err != nil {
			t.Fatal(err)
		}
		hasty, err := aibot.NewBotTurnPlayerFromGame(g, &aibot.BotConfig{Config: *cfg}, pb.BotRequest_HASTY_BOT)
		if err != nil {
			t.Fatal(err)
		}
		var played []*move.Move
		for ti, row := range rows {
			if g.Playing() != pb.PlayState_PLAYING {
				t.Fatalf("game %d: Go's game is over (%v, scores %d %d) before the engine's turn %d: %v; earlier %v", gi, g.Playing(), g.PointsFor(0), g.PointsFor(1), ti, row, rows[max(ti-2, 0):ti])
			}
			onturn := g.PlayerOnTurn()
			// After an exchange in a pair's second game the engine's bag
			// order and Go's can part (they reinsert exchanged tiles
			// differently): give Go the engine's rack, which the unseen
			// tiles hold either way.
			if rack := g.RackLettersFor(onturn); sortedLetters(rack) != sortedLetters(row[3]) {
				if err := g.SetRackFor(onturn, tilemapping.RackFromString(row[3], g.Alphabet())); err != nil {
					t.Fatalf("game %d turn %d: Go's rack %s, the engine's %s: %v", gi, ti, rack, row[3], err)
				}
				reracked++
			}
			var m *move.Move
			if row[0] == "p1" {
				ml.SetLastMoves(played)
				m, err = ml.BestPlay(context.Background())
				if err != nil {
					t.Fatal(err)
				}
				mlTurns++
				if n := turnsSinceOppBingo(played); n < (len(played)+1)/2 && g.Bag().TilesRemaining() > 0 {
					afterBingo++
				}
			} else {
				m = turnplayer.GenBestStaticTurn(g, hasty, onturn)
			}
			if got, want := strings.TrimSpace(row[4]), strings.TrimSpace(m.ShortDescription()); got != want {
				t.Fatalf("game %d turn %d (%s, rack %s, opponent's turns since a bingo %d): engine %q, Go %q",
					gi, ti, row[0], row[3], turnsSinceOppBingo(played), got, want)
			}
			chosen := new(move.Move)
			chosen.CopyFrom(m)
			if err := g.PlayMove(chosen, true, 0); err != nil {
				t.Fatal(err)
			}
			played = append(played, chosen)
		}
		if g.Playing() == pb.PlayState_PLAYING {
			t.Fatalf("game %d: the engine's game ended, Go's goes on", gi)
		}
	}
	if afterBingo == 0 {
		t.Fatal("no ML turn after an opponent's bingo: the bingo count went untested")
	}
	t.Logf("%d games, %d ML turns (%d after an opponent's bingo) as Go's; Go given the engine's rack %d times", len(games), mlTurns, afterBingo, reracked)
}

// sortedLetters is a rack's letters in order.
func sortedLetters(s string) string {
	r := []rune(s)
	slices.Sort(r)
	return string(r)
}
