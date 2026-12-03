package automatic

import (
	"testing"

	"github.com/matryer/is"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// seededRunner is a runner of HastyBots on the engine, its game started
// with seed.
func seededRunner(t *testing.T, seed [32]byte) *GameRunner {
	t.Helper()
	r := NewGameRunner(nil, engineConfig(t))
	t.Cleanup(r.Close)
	p := AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT}
	if err := r.Init([]AutomaticRunnerPlayer{p, p}); err != nil {
		t.Fatal(err)
	}
	r.StartGameWithSeed(0, seed)
	return r
}

func TestBagSeeding(t *testing.T) {
	is := is.New(t)

	// Two games with the same seed deal the same racks.
	seed1 := [32]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
		17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
	runner1 := seededRunner(t, seed1)
	runner2 := seededRunner(t, seed1)
	for p := range 2 {
		is.Equal(runner1.game.RackLettersFor(p), runner2.game.RackLettersFor(p))
	}

	// Another seed, other racks.
	seed2 := [32]byte{32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
		16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1}
	runner3 := seededRunner(t, seed2)
	is.True(runner1.game.RackLettersFor(0) != runner3.game.RackLettersFor(0))
}
