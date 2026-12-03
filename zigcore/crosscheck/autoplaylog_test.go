package crosscheck

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// macondoAutoplay is held by the tests that run Macondo's autoplay, which
// plays one run at a time in a process.
var macondoAutoplay sync.Mutex

// TestAutoplayLogCrossCheck runs Macondo's autoplay (HastyBot against
// HastyBot from a master seed, one game at a time and in pairs) and the
// engine's `autoplay ... log` with the same seed: both logs must have the
// same rows, turn by turn and game by game.
func TestAutoplayLogCrossCheck(t *testing.T) {
	t.Parallel()
	macondoAutoplay.Lock()
	defer macondoAutoplay.Unlock()
	e := startEngine(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	for _, opt := range []string{"DataPath value " + dataPath, "Threads value 2"} {
		if err := e.Send("setoption name " + opt); err != nil {
			t.Fatal(err)
		}
	}
	games := *autoplayGames
	for _, bc := range []boardCase{
		{lexicon: "NWL23", dist: "english", layout: board.CrosswordGameLayout},
		{lexicon: "CSW24", dist: "english", layout: board.CrosswordGameLayout},
		{lexicon: "FILE2017", dist: "spanish", layout: board.CrosswordGameLayout},
	} {
		for _, v := range []struct{ pairs, openings bool }{{false, false}, {true, false}, {false, true}, {true, true}} {
			pairs := v.pairs
			name := bc.lexicon
			if pairs {
				name += "-pairs"
			}
			// Sampled openings: some uniform plies, the rest by softmax.
			var opening automatic.OpeningConfig
			if v.openings {
				name += "-openings"
				opening = automatic.OpeningConfig{Mean: 4, Temperature: 3, TopN: 30, UniformProb: 0.2}
			}
			t.Run(name, func(t *testing.T) {
				if testing.Short() && bc.lexicon != "NWL23" {
					t.Skip("NWL23 only in -short mode")
				}
				const master = 20261129
				// Go: numGames counts pairs in pair mode.
				units := games
				if pairs {
					units = games / 2
				}
				out := filepath.Join(t.TempDir(), "log.txt")
				players := []automatic.AutomaticRunnerPlayer{{BotCode: pb.BotRequest_HASTY_BOT}, {BotCode: pb.BotRequest_HASTY_BOT}}
				err := automatic.StartCompVCompStaticGames(context.Background(), cfg, units, true, 1, out,
					bc.lexicon, bc.dist, players, &automatic.DeterministicConfig{MasterSeed: master, GamePairs: pairs},
					opening)
				if err != nil {
					t.Fatal(err)
				}
				goTurns := logRows(t, out)
				goGames := logRows(t, filepath.Join(filepath.Dir(out), "games-log.txt"))

				if err := e.Send(fmt.Sprintf("position cgp %s / 0/0 0 lex %s; ld %s;", emptyBoardFEN(15), bc.lexicon, bc.dist)); err != nil {
					t.Fatal(err)
				}
				for _, cmd := range []string{"autoplayer 1 HastyBot gen", "autoplayer 2 HastyBot1 gen"} {
					if err := e.Send(cmd); err != nil {
						t.Fatal(err)
					}
				}
				cmd := fmt.Sprintf("autoplay games %d seed %d log", units*map[bool]int{false: 1, true: 2}[pairs], master)
				if pairs {
					cmd += " pairs"
				}
				if v.openings {
					cmd += fmt.Sprintf(" openings %g %g %d %g", opening.Mean, opening.Temperature, opening.TopN, opening.UniformProb)
				}
				lines, err := e.Command(cmd, "autoplayok")
				if err != nil {
					t.Fatal(err)
				}
				var zigTurns, zigGames []string
				for _, l := range lines {
					if row, ok := strings.CutPrefix(l, "logturn "); ok {
						zigTurns = append(zigTurns, row)
					} else if row, ok := strings.CutPrefix(l, "loggame "); ok {
						zigGames = append(zigGames, row)
					}
				}
				compareRows(t, "turn", goTurns, zigTurns)
				compareRows(t, "game", goGames, zigGames)
				t.Logf("%d turns, %d games match", len(goTurns), len(goGames))
			})
		}
	}
}

// altLeavesDataPath is a data folder that is the configured one, with one
// more leave file: CSW24's leaves as strategy/NWL23/alt.klv2, a leave file
// chosen by name.
func altLeavesDataPath(t *testing.T) string {
	t.Helper()
	src, err := filepath.Abs(config.DefaultConfig().GetString(config.ConfigDataPath))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	link := func(from, to string) {
		entries, err := os.ReadDir(from)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if e.Name() == "strategy" && from == src || e.Name() == "NWL23" {
				continue
			}
			if err := os.Symlink(filepath.Join(from, e.Name()), filepath.Join(to, e.Name())); err != nil {
				t.Fatal(err)
			}
		}
	}
	link(src, dir)
	strategy := filepath.Join(dir, "strategy")
	if err := os.MkdirAll(filepath.Join(strategy, "NWL23"), 0o755); err != nil {
		t.Fatal(err)
	}
	link(filepath.Join(src, "strategy"), strategy)
	if own, err := os.ReadDir(filepath.Join(src, "strategy", "NWL23")); err == nil && len(own) > 0 {
		link(filepath.Join(src, "strategy", "NWL23"), filepath.Join(strategy, "NWL23"))
	}
	klv, err := os.ReadFile(filepath.Join(src, "lexica", "gaddag", "CSW24.klv2"))
	if err != nil {
		t.Skipf("no CSW24 leaves: %v", err)
	}
	if err := os.WriteFile(filepath.Join(strategy, "NWL23", "alt.klv2"), klv, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// logRows are a log file's rows past its header.
func logRows(t *testing.T, path string) []string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	rows := strings.Split(strings.TrimSpace(string(b)), "\n")
	return rows[1:]
}

// compareRows compares two logs' rows, games in any order (their workers
// finish in any order).
func compareRows(t *testing.T, what string, goRows, zigRows []string) {
	t.Helper()
	slices.Sort(goRows)
	slices.Sort(zigRows)
	if len(goRows) != len(zigRows) {
		t.Fatalf("%s rows: Go has %d, Zig %d", what, len(goRows), len(zigRows))
	}
	for i := range goRows {
		if goRows[i] != zigRows[i] {
			t.Fatalf("%s row %d:\n  Go:  %s\n  Zig: %s", what, i, goRows[i], zigRows[i])
		}
	}
}

func emptyBoardFEN(dim int) string {
	return strings.TrimSuffix(strings.Repeat(fmt.Sprintf("%d/", dim), dim), "/")
}

// TestAutoplayFrontEnd runs Macondo's autoplay command twice, Macondo
// playing (engine "go") and the Zig engine playing (its autoplay, the logs
// written from its rows): the logs must have the same rows. And runs with a
// filtering bot and a searching bot, which only the engine can replay,
// play their games.
func TestAutoplayFrontEnd(t *testing.T) {
	t.Parallel()
	macondoAutoplay.Lock()
	defer macondoAutoplay.Unlock()
	enginePath, err := BinaryPath()
	if err != nil || enginePath == "" {
		t.Skip("no engine binary")
	}
	dataPath := altLeavesDataPath(t)
	run := func(engine string, p2 *pb.AutoplayPlayerConfig, pairs bool) (turns, games []string) {
		t.Helper()
		cfg := config.DefaultConfig()
		// Go's autoplay: no engine path (and none beside the test).
		cfg.Set(config.ConfigZigEngine, map[bool]string{true: "", false: enginePath}[engine == "go"])
		cfg.Set(config.ConfigDataPath, dataPath)
		dir := t.TempDir()
		id, err := automatic.StartAutoplayFromConfig(context.Background(), cfg, &pb.AutoplayConfig{
			Lexicon:   "NWL23",
			NumGames:  10,
			Threads:   2,
			OutputDir: dir,
			Player1:   &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_HASTY_BOT},
			Player2:   p2,
			Block:     true,
			Seed:      77,
			GamePairs: pairs,
		})
		if err != nil {
			t.Fatal(err)
		}
		return logRows(t, filepath.Join(dir, id+".txt")), logRows(t, filepath.Join(dir, "games-"+id+".txt"))
	}
	hasty := &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_HASTY_BOT}
	for _, pairs := range []bool{false, true} {
		goTurns, goGames := run("go", hasty, pairs)
		zigTurns, zigGames := run("zig", hasty, pairs)
		compareRows(t, "turn", goTurns, zigTurns)
		compareRows(t, "game", goGames, zigGames)
	}
	// A player's own leave values (CSW24's, under another name) or
	// pre-endgame table, and the no-leave bot: the engine plays them as
	// Macondo does, and they play other games than HastyBot.
	plainTurns, _ := run("go", hasty, true)
	for _, p2 := range []*pb.AutoplayPlayerConfig{
		{BotCode: pb.BotRequest_HASTY_BOT, LeaveFile: "alt.klv2"},
		{BotCode: pb.BotRequest_HASTY_BOT, PegFile: "quackle_preendgame.json"},
		{BotCode: pb.BotRequest_NO_LEAVE_BOT},
	} {
		goTurns, goGames := run("go", p2, true)
		zigTurns, zigGames := run("zig", p2, true)
		compareRows(t, p2.String()+" turn", goTurns, zigTurns)
		compareRows(t, p2.String()+" game", goGames, zigGames)
		if strings.Join(goTurns, "\n") == strings.Join(plainTurns, "\n") {
			t.Fatalf("%s: the same games as HastyBot", p2)
		}
	}
	// A player given as an engine spec, and one the engine refuses.
	_, games := run("zig", &pb.AutoplayPlayerConfig{Engine: "gen random 1 60"}, true)
	if len(games) != 20 {
		t.Fatalf("%d games, want 20 (10 pairs)", len(games))
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigZigEngine, enginePath)
	cfg.Set(config.ConfigDataPath, dataPath)
	_, err = automatic.StartAutoplayFromConfig(context.Background(), cfg, &pb.AutoplayConfig{
		Lexicon: "NWL23", NumGames: 2, Threads: 1, OutputDir: t.TempDir(), Block: true, Seed: 1,
		Player1: &pb.AutoplayPlayerConfig{Engine: "gen nosuchoption"},
	})
	if err == nil || !strings.Contains(err.Error(), "bad-autoplayer") {
		t.Fatalf("a bad engine spec: %v", err)
	}
	_, games = run("zig", &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_LEVEL1_PROBABILISTIC}, true)
	if len(games) != 20 {
		t.Fatalf("%d games, want 20 (10 pairs)", len(games))
	}
	// A small sim bot with endgames and pre-endgames, seeded, twice: the
	// same games.
	simBot := &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_SIMMING_BOT,
		FixedSimPlies: 1, SimPlays: 3, SimStopCap: 8, SimPlayCap: 16, NoSimEndgameLeaves: true}
	turns1, games1 := run("zig", simBot, true)
	turns2, games2 := run("zig", simBot, true)
	if len(games1) != 20 {
		t.Fatalf("%d games, want 20 (10 pairs)", len(games1))
	}
	compareRows(t, "sim bot turn", turns1, turns2)
	compareRows(t, "sim bot game", games1, games2)
}

// TestAutoplayMixed plays a custom bot (a program that always passes)
// against HastyBot, Macondo refereeing: with the engine at hand it plays
// HastyBot's turns (go turn), and the games are Macondo's own, row for row.
func TestAutoplayMixed(t *testing.T) {
	t.Parallel()
	macondoAutoplay.Lock()
	defer macondoAutoplay.Unlock()
	enginePath, err := BinaryPath()
	if err != nil || enginePath == "" {
		t.Skip("no engine binary")
	}
	passer := filepath.Join(t.TempDir(), "passer.sh")
	if err := os.WriteFile(passer, []byte("#!/bin/sh\necho '{\"action\":\"pass\"}'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	run := func(engine string, p2 *pb.AutoplayPlayerConfig) (turns, games []string) {
		t.Helper()
		cfg := config.DefaultConfig()
		// Go's autoplay: no engine path (and none beside the test).
		cfg.Set(config.ConfigZigEngine, map[bool]string{true: "", false: enginePath}[engine == "go"])
		dir := t.TempDir()
		id, err := automatic.StartAutoplayFromConfig(context.Background(), cfg, &pb.AutoplayConfig{
			Lexicon: "NWL23", NumGames: 4, Threads: 2, OutputDir: dir, Block: true, Seed: 9,
			Player1: &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_CUSTOM_BOT, ExternalEngineBinary: passer},
			Player2: p2,
		})
		if err != nil {
			t.Fatal(err)
		}
		return logRows(t, filepath.Join(dir, id+".txt")), logRows(t, filepath.Join(dir, "games-"+id+".txt"))
	}
	hasty := &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_HASTY_BOT}
	goTurns, goGames := run("go", hasty)
	zigTurns, zigGames := run("zig", hasty)
	if len(goGames) != 4 {
		t.Fatalf("%d games, want 4", len(goGames))
	}
	compareRows(t, "turn", goTurns, zigTurns)
	compareRows(t, "game", goGames, zigGames)
	// A player only the engine plays: the random bot, seeded, the same
	// games twice, and not HastyBot's.
	random := &pb.AutoplayPlayerConfig{Engine: "gen random 1 60"}
	r1, _ := run("zig", random)
	r2, _ := run("zig", random)
	compareRows(t, "random turn", r1, r2)
	if strings.Join(r1, "\n") == strings.Join(zigTurns, "\n") {
		t.Fatal("the random bot played HastyBot's games")
	}
}
