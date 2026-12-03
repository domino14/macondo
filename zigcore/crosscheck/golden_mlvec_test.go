package crosscheck

import (
	"flag"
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

var mlvecGoldens = flag.String("crosscheck.mlvecgoldens", "",
	"write the value-net features' golden file into this directory (zigcore/src/golden/testdata)")

// TestWriteMLVectorGoldens records Go's value-net features
// (game.MLVectorsForMoves) for candidates of games in NWL23 and FILE2017,
// as TestMLVectorCrossCheck compares them, for the Zig engine's tests once
// the Go engine is gone:
//
//	go test ./zigcore/crosscheck/ -run TestWriteMLVectorGoldens -crosscheck.mlvecgoldens $PWD/zigcore/src/golden/testdata
func TestWriteMLVectorGoldens(t *testing.T) {
	dir := *mlvecGoldens
	if dir == "" {
		t.Skip("no -crosscheck.mlvecgoldens directory")
	}
	cfg := config.DefaultConfig()
	var b strings.Builder
	n := 0
	for _, c := range []struct{ lexicon, dist string }{{"NWL23", "english"}, {"FILE2017", "spanish"}} {
		fmt.Fprintf(&b, "case %s %s\n", c.lexicon, c.dist)
		for gi := range 2 {
			n += writeMLVectorGame(t, &b, cfg, c.lexicon, c.dist, uint64(gi))
		}
	}
	path := filepath.Join(dir, "mlvec.txt")
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d candidates", path, n)
}

// writeMLVectorGame plays a game as mlVectorGame does and writes each
// sampled candidate's features: `mlvec <turns since the opponent's bingo>
// <move> <hash>`, the hash of the engine's two `mlvec` lines as Go has them.
func writeMLVectorGame(t *testing.T, b *strings.Builder, cfg *config.Config, lexicon, dist string, seed uint64) int {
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
	copy(bagSeed[:], fmt.Sprintf("golden-mlvec-%s-%d", lexicon, seed))
	g.SeedBag(bagSeed)
	g.StartGame()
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
	n := 0
	for g.Playing() == pb.PlayState_PLAYING {
		all := gen.GenAll(g.RackFor(g.PlayerOnTurn()), g.Bag().TilesRemaining() >= game.RackTileLimit)
		if len(all) == 0 {
			break
		}
		fmt.Fprintf(b, "position %s\n", g.ToCGP(true))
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
			fmt.Fprintf(b, "mlvec %d %s %s\n", oppBingo, siuengine.MoveToSIU(m, g.Board(), alph), hashLines([]string{want.String()}))
			n++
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
	return n
}
