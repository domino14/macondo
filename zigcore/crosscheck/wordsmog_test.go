package crosscheck

import (
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

var wordSmogGames = flag.Int("crosscheck.wsgames", 2, "games per lexicon in the WordSmog cross-check")

// TestWordSmogCrossCheck plays WordSmog games in the Go engine (any
// arrangement of a word's tiles is a word: an alpha DAWG) and, at every
// turn, checks that the Zig engine has the same cross-sets, cross-scores,
// anchors and extension sets, the same pool of best moves (Go's top 100:
// every arrangement being a play, the moves can't all be listed) with the
// same equities in the same order, and the same best move; and every few
// turns the same sims, plain and best-arm.
func TestWordSmogCrossCheck(t *testing.T) {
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
	for _, bc := range []boardCase{
		{lexicon: "NWL23", dist: "english", layout: board.CrosswordGameLayout},
		{lexicon: "CSW21", dist: "english", layout: board.CrosswordGameLayout},
	} {
		t.Run(bc.lexicon, func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", bc.lexicon+".kad")); err != nil {
				t.Skipf("no %s alpha DAWG", bc.lexicon)
			}
			// CI: one game, one lexicon, sims once (Go's WordSmog sims are
			// slow).
			games := *wordSmogGames
			if testing.Short() {
				if bc.lexicon != "NWL23" {
					t.Skip("one lexicon in -short mode")
				}
				games = 1
			}
			positions := 0
			for gi := range games {
				positions += crossCheckWordSmogGame(t, e, cfg, bc, uint64(gi))
				if t.Failed() {
					return
				}
			}
			t.Logf("%d WordSmog positions match", positions)
		})
	}
}

// crossCheckWordSmogGame plays a WordSmog game, comparing the engines at
// every turn: half the moves the best tile play by equity, the rest a
// random one of the best hundred, for odd shapes (the best exchange or a
// pass where the rack makes no word).
func crossCheckWordSmogGame(t *testing.T, e *Engine, cfg *config.Config, bc boardCase, seed uint64) int {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, bc.lexicon, bc.layout, bc.dist, game.CrossScoreAndSet, game.VarWordSmog)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "a", RealName: "a"}, {Nickname: "b", RealName: "b"}}
	g, err := game.NewGame(rules, players)
	if err != nil {
		t.Fatal(err)
	}
	var bagSeed [32]byte
	copy(bagSeed[:], fmt.Sprintf("wordsmog-%s-%d", bc.lexicon, seed))
	g.SeedBag(bagSeed)
	g.StartGame()
	rng := rand.New(rand.NewPCG(seed, 0x5eed))

	positions := 0
	for g.Playing() == pb.PlayState_PLAYING {
		cgpStr := g.ToCGP(false) // says var wordsmog
		comparePosition(t, e, cfg, cgpStr)
		compareMoves(t, e, cfg, cgpStr)
		compareBest(t, e, cfg, cgpStr)
		// Every few turns, sims: their rollouts play WordSmog's best moves.
		if positions%4 == 1 && !(testing.Short() && positions > 1) {
			compareSim(t, e, cfg, cgpStr, simCase{plies: 2, iters: 30, seed: seed + uint64(positions)})
			compareSim(t, e, cfg, cgpStr, simCase{plies: 2, stop: 99, cap: 100, bestCap: 400, seed: seed + uint64(positions), threads: 4})
		}
		positions++
		if t.Failed() {
			return positions
		}
		moves := staticPlayer(t, cfg, g).GenerateMoves(100)
		var tilePlays []*move.Move
		for _, m := range moves {
			if m.Action() == move.MoveTypePlay {
				tilePlays = append(tilePlays, m)
			}
		}
		// No word on the rack: the best exchange (or a pass).
		pick := moves[0]
		if len(tilePlays) > 0 {
			pick = tilePlays[0]
			if rng.IntN(2) == 0 {
				pick = tilePlays[rng.IntN(len(tilePlays))]
			}
		}
		chosen := new(move.Move)
		chosen.CopyFrom(pick)
		if err := g.PlayMove(chosen, false, 0); err != nil {
			t.Fatal(err)
		}
	}
	return positions
}
