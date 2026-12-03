package automatic

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"testing"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

var (
	positionsFile    = flag.String("automatic.positions", "", "TestWritePositions writes positions, one CGP per line, to this file")
	positionsLexicon = flag.String("automatic.lexicon", "NWL23", "lexicon of the positions TestWritePositions writes")
	positionsGames   = flag.Int("automatic.posgames", 100, "games TestWritePositions plays")
)

// TestWritePositions writes every position of seeded HastyBot games, the
// player on turn's rack in each, for the engine's benchmarks (`zig build
// bench`, zigcore/bench/magpie_bench.sh):
//
//	go test ./automatic/ -run TestWritePositions -automatic.positions=<file> [-automatic.lexicon=NWL23 -automatic.posgames=100]
func TestWritePositions(t *testing.T) {
	if *positionsFile == "" {
		t.Skip("no -automatic.positions file")
	}
	cfg := engineConfig(t)
	r := NewGameRunner(nil, cfg)
	r.lexicon = *positionsLexicon
	r.letterDistribution = "english"
	defer r.Close()
	p := AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT}
	if err := r.Init([]AutomaticRunnerPlayer{p, p}); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(*positionsFile)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	defer w.Flush()
	n := 0
	for gi := range *positionsGames {
		var seed [32]byte
		copy(seed[:], fmt.Sprintf("positions-%s-%d", *positionsLexicon, gi))
		r.StartGameWithSeed(gi, seed)
		for r.game.Playing() == pb.PlayState_PLAYING {
			fmt.Fprintln(w, r.game.ToCGP(false))
			n++
			if err := r.PlayBestTurn(r.game.PlayerOnTurn(), true); err != nil {
				t.Fatal(err)
			}
		}
	}
	t.Logf("%d positions written to %s", n, *positionsFile)
}
