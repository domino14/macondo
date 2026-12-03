package automatic

import (
	"bufio"
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/gen/api/proto/macondo"
)

// TestOpeningGamesLogColumn plays a small batch with sampled openings in
// the engine's autoplay and checks the turn log: every row carries the game's K, K is one value per
// game, some games have K > 0 and some K == 0, and the games finish.
func TestOpeningGamesLogColumn(t *testing.T) {
	is := is.New(t)
	cfg := engineConfig(t)
	out := filepath.Join(t.TempDir(), "open.txt")
	err := startEngineAutoplay(
		context.Background(), cfg, cfg.ZigEnginePath(), 40, true, 4,
		out, "NWL20", "English",
		[]AutomaticRunnerPlayer{
			{BotCode: macondo.BotRequest_HASTY_BOT},
			{BotCode: macondo.BotRequest_HASTY_BOT},
		}, [2]string{"gen", "gen"}, &DeterministicConfig{MasterSeed: 3}, OpeningConfig{Mean: 2, Temperature: 3, TopN: 50}, 0)
	is.NoErr(err)

	f, err := os.Open(out)
	is.NoErr(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	is.True(sc.Scan())
	header := strings.Split(sc.Text(), ",")
	is.Equal(header[len(header)-1], "openingplies")
	kCol := len(header) - 1
	kByGame := map[string]int{}
	turnsByGame := map[string]int{}
	for sc.Scan() {
		f := strings.Split(sc.Text(), ",")
		is.Equal(len(f), len(header))
		k, err := strconv.Atoi(f[kCol])
		is.NoErr(err)
		if prev, ok := kByGame[f[1]]; ok {
			is.Equal(prev, k) // one K per game
		}
		kByGame[f[1]] = k
		turnsByGame[f[1]]++
	}
	is.Equal(len(kByGame), 40)
	zeros, positives := 0, 0
	for g, k := range kByGame {
		is.True(turnsByGame[g] > 10) // the game was played out
		if k == 0 {
			zeros++
		} else {
			positives++
		}
	}
	is.True(zeros > 0 && positives > 0)
}
