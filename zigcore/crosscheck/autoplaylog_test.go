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
	run := func(engine string, p2 *pb.AutoplayPlayerConfig, pairs bool) (turns, games []string) {
		t.Helper()
		cfg := config.DefaultConfig()
		cfg.Set(config.ConfigEngine, engine)
		cfg.Set(config.ConfigZigEngine, enginePath)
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
	_, games := run("zig", &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_LEVEL1_PROBABILISTIC}, true)
	if len(games) != 20 {
		t.Fatalf("%d games, want 20 (10 pairs)", len(games))
	}
	// A small sim bot with endgames and pre-endgames, seeded, twice: the
	// same games.
	simBot := &pb.AutoplayPlayerConfig{BotCode: pb.BotRequest_SIMMING_BOT, SimThreads: 1,
		FixedSimPlies: 1, SimPlays: 3, SimStopCap: 8, SimPlayCap: 16, NoSimEndgameLeaves: true}
	turns1, games1 := run("zig", simBot, true)
	turns2, games2 := run("zig", simBot, true)
	if len(games1) != 20 {
		t.Fatalf("%d games, want 20 (10 pairs)", len(games1))
	}
	compareRows(t, "sim bot turn", turns1, turns2)
	compareRows(t, "sim bot game", games1, games2)
}
