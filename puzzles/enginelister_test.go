package puzzles

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/siuengine"
)

// testEngine starts the Zig engine (MACONDO_ZIG_ENGINE, or the one
// zigcore/ builds), or skips.
func testEngine(t *testing.T) *siuengine.Engine {
	t.Helper()
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		p, err := filepath.Abs("../zigcore/zig-out/bin/macondo-zig")
		if err != nil {
			t.Fatal(err)
		}
		path = p
	}
	if _, err := os.Stat(path); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	e, err := siuengine.Start(path, siuengine.Options{
		DataPath: DefaultConfig.GetString(config.ConfigDataPath),
		Threads:  1,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { e.Close() })
	return e
}

func gcgGame(t *testing.T, gcgfile string) *game.Game {
	t.Helper()
	h, err := gcgio.ParseGCG(DefaultConfig, fmt.Sprintf("./testdata/%s.gcg", gcgfile))
	if err != nil {
		t.Fatal(err)
	}
	h.ChallengeRule = pb.ChallengeRule_FIVE_POINT
	rules, err := game.NewBasicGameRules(DefaultConfig, "CSW21", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	g, err := game.NewFromHistory(h, rules, 0)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// The engine's move lists make the same puzzles as Go's: every test game,
// every tag, the same turns, answers, tags and stats.
func TestEngineListerSamePuzzles(t *testing.T) {
	is := is.New(t)
	e := testEngine(t)
	for _, gcg := range []string{"bingo_nine_or_above", "cel_only", "equity", "only_bingo", "phony_tiles_returned", "well_played_game"} {
		req := proto.Clone(DefaultPuzzleGenerationReq).(*pb.PuzzleGenerationRequest)
		is.NoErr(InitializePuzzleGenerationRequest(req))
		want, err := CreatePuzzlesFromGame(DefaultConfig, 1000, gcgGame(t, gcg), req, goMoves)
		is.NoErr(err)
		req = proto.Clone(DefaultPuzzleGenerationReq).(*pb.PuzzleGenerationRequest)
		is.NoErr(InitializePuzzleGenerationRequest(req))
		got, err := CreatePuzzlesFromGame(DefaultConfig, 1000, gcgGame(t, gcg), req, e.ListMoves)
		is.NoErr(err)
		if len(got) != len(want) {
			t.Fatalf("%s: %d puzzles from the engine, %d from Go", gcg, len(got), len(want))
		}
		for i := range want {
			// Each game loaded gets its own ID.
			got[i].GameId, want[i].GameId = "", ""
			if !proto.Equal(got[i], want[i]) {
				t.Errorf("%s puzzle %d:\nengine %v\ngo     %v", gcg, i, got[i], want[i])
			}
		}
		t.Logf("%s: %d puzzles", gcg, len(want))
	}
}
