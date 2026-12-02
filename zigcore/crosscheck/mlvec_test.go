package crosscheck

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/domino14/word-golib/kwg"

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
