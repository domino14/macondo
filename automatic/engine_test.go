package automatic

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The bots the engine plays, as its `autoplayer` specs, and the settings
// it has no bot for.
func TestEngineBotSpec(t *testing.T) {
	is := is.New(t)
	cases := []struct {
		p    AutomaticRunnerPlayer
		spec string
		ok   bool
	}{
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT}, "gen", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_LEVEL4_COMMON_WORD_BOT}, "gen commonwords ECWL", true},
		// The elite bot's defaults.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT},
			"auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000", true},
		// An N-ply bot without endgames, its sim's budgets given.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT_NO_EG, FixedSimPlies: 2, SimPlays: 40,
			SimStopCap: 500, SimPlayCap: -1, NoSimEndgameLeaves: true},
			"auto sim 1 endgame 0 peg 0 depth 2 candidates 40 cap 500 bestcap 0 leaves 0", true},
		// Endgame searches from a bag of 7.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, SimLeafBag: 7},
			"auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000 leafbag 7", true},
		// A read bounded by leaves: Macondo's paired budget if none is given.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT, MinSimPlies: 3},
			"auto sim 1 endgame 1 peg 1 minplies 3 cap 1000 bestcap 10000 inferbudget 200", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT, InferenceBudget: 1000},
			"auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000 inferbudget 1000", true},
		// The read's temperature, its cap and a mini-sim's iterations; a
		// negative cap is none.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT, InferenceTau: 0.05, InferenceTauCap: 0.25,
			InferenceSimIters: 120}, "auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000 inferbudget 200 infertau 0.05 infertaucap 0.25 inferiterations 120", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT_NO_EG, InferenceTauCap: -1},
			"auto sim 1 endgame 0 peg 0 cap 1000 bestcap 10000 inferbudget 200 infertaucap 0", true},
		// An oracle: the sim deals the opponent's true leave; nothing for a
		// bot that doesn't sim.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, OracleInference: true}, "auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000 oracle", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, OracleInference: true}, "gen", true},
		// Read settings for a bot that doesn't read change nothing.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, InferenceTau: 0.05}, "auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_PLUS_ENDGAME_BOT}, "auto sim 0 endgame 1 peg 1", true},
		// Quick endgames; none for a bot that solves its endgames.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, QuickEndgamePlies: 2, QuickEndgameMargin: 60},
			"gen quick 2 quickmargin 60", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_LEVEL4_COMMON_WORD_BOT, QuickEndgamePlies: 3},
			"gen commonwords ECWL quick 3", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT_NO_EG, FixedSimPlies: 2, QuickEndgamePlies: 2},
			"auto sim 1 endgame 0 peg 0 depth 2 cap 1000 bestcap 10000 quick 2", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, QuickEndgamePlies: 2}, "auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000", true},
		// Each bot's own leave file and pre-endgame table; the no-leave bot
		// has neither, whatever it is given.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, LeaveFile: "alt.klv2", PEGFile: "quackle_preendgame.json",
			QuickEndgamePlies: 2}, "gen leavefile alt.klv2 pegfile quackle_preendgame.json quick 2", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, PEGFile: "quackle_preendgame.json"},
			"auto sim 1 endgame 1 peg 1 cap 1000 bestcap 10000 pegfile quackle_preendgame.json", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_NO_LEAVE_BOT, LeaveFile: "alt.klv2", QuickEndgamePlies: 2},
			"gen noleave quick 2", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_RANDOM_BOT_WITH_TEMPERATURE, QuickEndgamePlies: 2},
			"gen random 1 60 quick 2", true},
		// An engine spec, as written, whatever the rest says.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_FAST_ML_BOT, EngineSpec: "auto sim 1 depth 3 cap 50"},
			"auto sim 1 depth 3 cap 50", true},
		// What only Macondo does: a model, the bots it has no search for.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_FAST_ML_BOT}, "", false},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, MinSimPlies: 3}, "", false},
	}
	for _, c := range cases {
		spec, ok := engineBotSpec(c.p, "NWL23")
		is.Equal(ok, c.ok)
		is.Equal(spec, c.spec)
	}
}

// An engine spec's player is named Engine in the logs, numbered as two bots
// of a kind are.
func TestPlayerNamesEngineSpec(t *testing.T) {
	is := is.New(t)
	is.Equal(playerNames([]AutomaticRunnerPlayer{{EngineSpec: "gen"}, {BotCode: pb.BotRequest_HASTY_BOT}}),
		[]string{"Engine", "HastyBot"})
	is.Equal(playerNames([]AutomaticRunnerPlayer{{EngineSpec: "gen"}, {EngineSpec: "gen random 1 60"}}),
		[]string{"Engine", "Engine1"})
}

// engineConfig is the default config with the Zig engine to test:
// MACONDO_ZIG_ENGINE, or the one `zig build` makes in zigcore/. The tests
// that need it skip without one.
func engineConfig(t testing.TB) *config.Config {
	t.Helper()
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		path, _ = filepath.Abs("../zigcore/zig-out/bin/macondo-zig")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigZigEngine, path)
	return cfg
}

// HastyBot against itself on the engine, as puzzle
// generation plays its games: whole games, recorded by Macondo, the
// engine started once for all of them.
func TestCompVsCompStaticOnEngine(t *testing.T) {
	is := is.New(t)
	cfg := engineConfig(t)
	r := NewGameRunner(nil, cfg)
	defer r.Close()
	for i := range 3 {
		is.NoErr(r.CompVsCompStatic(true))
		g := r.Game()
		is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
		evts := g.History().Events
		is.True(len(evts) > 10)
		placed := 0
		for _, e := range evts {
			if e.Type == pb.GameEvent_TILE_PLACEMENT_MOVE {
				placed++
			}
		}
		is.True(placed > 5)
		t.Logf("game %d: %d-%d, %d events", i, g.PointsFor(0), g.PointsFor(1), len(evts))
	}
	is.True(r.engine != nil)
}

// A run's searching bots' tables, one a game at once, within endgame-hash.
func TestCheckEngineTables(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigEndgameHash, 1024)
	if mb, _ := cfg.EndgameHashMB(); mb != 1024 {
		t.Skip("a machine with less than 2 GB of memory")
	}
	hasty := []AutomaticRunnerPlayer{{BotCode: pb.BotRequest_HASTY_BOT}, {BotCode: pb.BotRequest_HASTY_BOT}}
	simming := []AutomaticRunnerPlayer{{BotCode: pb.BotRequest_HASTY_BOT}, {BotCode: pb.BotRequest_SIMMING_BOT}}
	// Static bots make no table, however many games.
	is.NoErr(checkEngineTables(cfg, hasty, 64, 0))
	// Four 256 MB tables fit in 1024; five don't, and the error says how
	// many would.
	is.NoErr(checkEngineTables(cfg, simming, 4, 0))
	err := checkEngineTables(cfg, simming, 5, 0)
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "-set threads=4"))
	// A bigger table each: fewer at once.
	is.True(checkEngineTables(cfg, simming, 2, 1024) != nil)
}

// TestEngineMLSpec: the ML bot's spec, with the lexicon's model and the
// match's knobs, its net on Triton or ONNX Runtime.
func TestEngineMLSpec(t *testing.T) {
	cfg := config.DefaultConfig()
	ml := AutomaticRunnerPlayer{BotCode: pb.BotRequest_FAST_ML_BOT, QuickEndgamePlies: 2}
	// On Triton the engine is told the server's HTTP address.
	cfg.Set(config.ConfigTritonUseTriton, true)
	cfg.Set(config.ConfigTritonHTTPURL, "gpu:8100")
	cfg.Set(config.ConfigTritonGRPCCompression, "gzip")
	want := [][2]string{{"TritonUrl", "http://gpu:8100"}, {"TritonCompression", "gzip"}, {"ModelVersion", "<empty>"}}
	if got := game.EngineMLOptions(cfg); !reflect.DeepEqual(got, want) {
		t.Fatalf("Triton options %v, want %v", got, want)
	}
	// An English lexicon without its own net needs no server to resolve.
	if spec, ok, err := engineSpecFor(cfg, ml, "NWL23", "english"); !ok || err != nil || spec != "ml model macondo-tf quick 2" {
		t.Fatalf("on Triton: %q ok %v err %v", spec, ok, err)
	}
	cfg.Set(config.ConfigTritonUseTriton, false)
	// A model on disk, so that nothing is downloaded.
	const model = "macondo-nn-tf-nwl23p3"
	if _, err := os.Stat(filepath.Join(cfg.GetString(config.ConfigDataPath), "strategy", "default", "models", model, "1", "model.onnx")); err != nil {
		t.Skipf("no %s model", model)
	}
	ml.TritonModel = model
	t.Setenv("MACONDO_ML_TOPN", "60")
	t.Setenv("MACONDO_ML_DECIDED_THRESHOLD", "0")
	spec, ok, err := engineSpecFor(cfg, ml, "NWL23", "english")
	if err != nil || !ok {
		t.Fatalf("ok %v err %v", ok, err)
	}
	if want := "ml model " + model + " candidates 60 decided 0 quick 2"; spec != want {
		t.Fatalf("spec %q, want %q", spec, want)
	}
	// A setting the engine's ML bot doesn't take: no spec.
	ml.MinSimPlies = 3
	if _, ok, _ := engineSpecFor(cfg, ml, "NWL23", "english"); ok {
		t.Fatal("a sim setting on the ML bot went to the engine")
	}
}
