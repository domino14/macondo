package crosscheck

import (
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/siuengine"
)

var positionGoldens = flag.String("crosscheck.positiongoldens", "",
	"write the position golden files into this directory (zigcore/src/golden/testdata)")

// TestWritePositionGoldens records the Go engine's answers for the
// positions of TestPositionCrossCheck's board cases (a few games each, and
// boards of random tiles), one file a case, for the Zig engine's tests
// (src/golden in zigcore) once the Go engine is gone. It runs only when
// given a directory:
//
//	go test ./zigcore/crosscheck/ -run TestWritePositionGoldens -crosscheck.positiongoldens $PWD/zigcore/src/golden/testdata
//
// See zigcore/src/golden/testdata/README.md for the format.
func TestWritePositionGoldens(t *testing.T) {
	dir := *positionGoldens
	if dir == "" {
		t.Skip("no -crosscheck.positiongoldens directory")
	}
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	for _, bc := range boardCases {
		name := strings.ToLower(bc.lexicon + "-" + bc.layout)
		if bc.peg {
			name += "-peg"
		}
		t.Run(name, func(t *testing.T) {
			cfg, dataPath := cfg, dataPath
			if bc.peg {
				dataPath = pegDataPath(t, dataPath, bc.lexicon)
				cfg = config.DefaultConfig()
				cfg.Set(config.ConfigDataPath, dataPath)
			}
			var b strings.Builder
			fmt.Fprintf(&b, "case %s %s %s %v\n", bc.lexicon, bc.dist, bc.layout, bc.peg)
			n := 0
			for gi := range 2 {
				for _, p := range goldenGamePositions(t, cfg, bc, uint64(gi)) {
					writePositionGolden(t, &b, cfg, p.cgp, p.leaves, true)
					n++
				}
			}
			for i := range 20 {
				writePositionGolden(t, &b, cfg, randomTilesCGP(t, cfg, bc, uint64(i)), nil, true)
				n++
			}
			path := filepath.Join(dir, "positions-"+name+".txt")
			if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %d positions", path, n)
		})
	}
}

type goldenPosition struct {
	cgp    string
	leaves []string // subsets of the rack, as tiles ("" for none)
}

// goldenGamePositions plays a game as crossCheckGame does (half the moves
// the top scorer, half any play) and returns its positions, each with four
// random subsets of the rack on turn.
func goldenGamePositions(t *testing.T, cfg *config.Config, bc boardCase, seed uint64) []goldenPosition {
	t.Helper()
	rules, err := game.NewBasicGameRules(cfg, bc.lexicon, bc.layout, bc.dist, game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "a", RealName: "a"}, {Nickname: "b", RealName: "b"}}
	g, err := game.NewGame(rules, players)
	if err != nil {
		t.Fatal(err)
	}
	var bagSeed [32]byte
	copy(bagSeed[:], fmt.Sprintf("golden-%s-%d", bc.lexicon, seed))
	g.SeedBag(bagSeed)
	g.StartGame()
	rng := rand.New(rand.NewPCG(seed, 0x601d))
	gd, err := kwg.GetKWG(cfg.WGLConfig(), bc.lexicon, kwg.WithDistribution(bc.dist))
	if err != nil {
		t.Fatal(err)
	}
	gen := movegen.NewGordonGenerator(gd, g.Board(), rules.LetterDistribution())
	tm := rules.LetterDistribution().TileMapping()

	var out []goldenPosition
	for g.Playing() == pb.PlayState_PLAYING {
		cgpStr := g.ToCGP(false)
		tiles := g.RackFor(g.PlayerOnTurn()).TilesOn()
		var leaves []string
		for range 4 {
			var leave tilemapping.MachineWord
			for _, ml := range tiles {
				if rng.IntN(2) == 0 {
					leave = append(leave, ml)
				}
			}
			leaves = append(leaves, leave.UserVisible(tm))
		}
		out = append(out, goldenPosition{cgp: cgpStr, leaves: leaves})

		plays := gen.GenAll(g.RackFor(g.PlayerOnTurn()), false)
		var tilePlays []*move.Move
		for _, m := range plays {
			if m.Action() == move.MoveTypePlay {
				tilePlays = append(tilePlays, m)
			}
		}
		if len(tilePlays) == 0 {
			break
		}
		pick := tilePlays[rng.IntN(len(tilePlays))]
		if rng.IntN(2) == 0 {
			for _, m := range tilePlays {
				if m.Score() > pick.Score() {
					pick = m
				}
			}
		}
		chosen := new(move.Move)
		chosen.CopyFrom(pick)
		if err := g.PlayMove(chosen, false, 0); err != nil {
			t.Fatal(err)
		}
	}
	return out
}

// hashLines is the SHA-256 of the lines joined by newlines, in hex.
func hashLines(lines []string) string {
	h := sha256.Sum256([]byte(strings.Join(lines, "\n")))
	return hex.EncodeToString(h[:])
}

// writePositionGolden writes one position's record: every move (sorted
// lines of move, score and equity's bits, hashed), the generator's raw
// order of tile plays (hashed, with raw), the best move by static equity (its score,
// equity and every move tied with it), every square's cross-sets (sorted,
// hashed) and the given leaves' values.
func writePositionGolden(t *testing.T, b *strings.Builder, cfg *config.Config, cgpStr string, leaves []string, raw bool) {
	t.Helper()
	g := parseCGP(t, cfg, cgpStr)
	alph := g.Alphabet()
	fmt.Fprintf(b, "position %s\n", cgpStr)

	p := staticPlayer(t, cfg, g)
	plays := p.GenerateMoves(1 << 30)
	var lines []string
	for _, m := range plays {
		lines = append(lines, fmt.Sprintf("%s %d %016x", siuengine.MoveToSIU(m, g.Board(), alph), m.Score(), math.Float64bits(m.Equity())))
	}
	sort.Strings(lines)
	fmt.Fprintf(b, "moves %d %s\n", len(lines), hashLines(lines))

	if raw {
		gd, err := kwg.GetKWG(cfg.WGLConfig(), g.LexiconName(), kwg.WithDistribution(g.Rules().LetterDistributionName()))
		if err != nil {
			t.Fatal(err)
		}
		gen := movegen.NewGordonGenerator(gd, g.Board(), g.Rules().LetterDistribution())
		gen.SetSortingParameter(movegen.SortByNone)
		var lines []string
		for _, m := range gen.GenAll(g.RackFor(g.PlayerOnTurn()), false) {
			if m.Action() == move.MoveTypePlay {
				lines = append(lines, fmt.Sprintf("%s %d", siuengine.MoveToSIU(m, g.Board(), alph), m.Score()))
			}
		}
		fmt.Fprintf(b, "raw %d %s\n", len(lines), hashLines(lines))
	}

	// The best-move search and the full list may value a pass or an
	// empty-rack position differently: the tied moves are the list's
	// moves of the best move's own equity, and the best move itself.
	m := turnplayer.GenBestStaticTurn(g, staticPlayer(t, cfg, g), g.PlayerOnTurn())
	tied := []string{siuengine.MoveToSIU(m, g.Board(), alph)}
	for _, pm := range plays {
		if pm.Equity() == m.Equity() && !slices.Contains(tied, siuengine.MoveToSIU(pm, g.Board(), alph)) {
			tied = append(tied, siuengine.MoveToSIU(pm, g.Board(), alph))
		}
	}
	sort.Strings(tied)
	fmt.Fprintf(b, "best %d %016x %s\n", m.Score(), math.Float64bits(m.Equity()), strings.Join(tied, ","))

	bd := g.Board()
	var squares []string
	for row := range bd.Dim() {
		for col := range bd.Dim() {
			for _, dir := range []board.BoardDirection{board.HorizontalDirection, board.VerticalDirection} {
				d := 'h'
				if dir == board.VerticalDirection {
					d = 'v'
				}
				squares = append(squares, fmt.Sprintf("cs %d %d %c set %x score %d anchor %d lext %x rext %x",
					row, col, d, uint64(bd.GetCrossSet(row, col, dir)), bd.GetCrossScore(row, col, dir),
					boolInt(bd.IsAnchor(row, col, dir)), bd.GetLeftExtSet(row, col, dir), bd.GetRightExtSet(row, col, dir)))
			}
		}
	}
	sort.Strings(squares)
	fmt.Fprintf(b, "board %s\n", hashLines(squares))

	calc := p.Calculators()[0].(*equity.CombinedStaticCalculator)
	for _, l := range leaves {
		var leave tilemapping.MachineWord
		if l != "" {
			mw, err := tilemapping.ToMachineWord(l, alph)
			if err != nil {
				t.Fatal(err)
			}
			leave = mw
		}
		name := l
		if name == "" {
			name = "-"
		}
		fmt.Fprintf(b, "leave %s %08x\n", name, math.Float32bits(float32(calc.LeaveValue(leave))))
	}
}

// TestWriteWordSmogGoldens records the Go engine's answers for WordSmog
// positions (TestWordSmogCrossCheck's games: any arrangement of a word's
// tiles is a word), as TestWritePositionGoldens does, without the raw
// order (the engine's WordSmog generator makes its own) or leaves:
//
//	go test ./zigcore/crosscheck/ -run TestWriteWordSmogGoldens -crosscheck.positiongoldens $PWD/zigcore/src/golden/testdata
func TestWriteWordSmogGoldens(t *testing.T) {
	dir := *positionGoldens
	if dir == "" {
		t.Skip("no -crosscheck.positiongoldens directory")
	}
	cfg := config.DefaultConfig()
	for _, lexicon := range []string{"NWL23", "CSW21"} {
		t.Run(lexicon, func(t *testing.T) {
			bc := boardCase{lexicon: lexicon, dist: "english", layout: board.CrosswordGameLayout}
			var b strings.Builder
			fmt.Fprintf(&b, "case %s %s %s false\n", bc.lexicon, bc.dist, bc.layout)
			n := 0
			for gi := range 2 {
				for _, cgpStr := range wordSmogGamePositions(t, cfg, bc, uint64(gi)) {
					writePositionGolden(t, &b, cfg, cgpStr, nil, false)
					n++
				}
			}
			path := filepath.Join(dir, "wordsmog-"+strings.ToLower(lexicon)+".txt")
			if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %d positions", path, n)
		})
	}
}

// wordSmogGamePositions plays a WordSmog game as crossCheckWordSmogGame
// does and returns its positions.
func wordSmogGamePositions(t *testing.T, cfg *config.Config, bc boardCase, seed uint64) []string {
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
	copy(bagSeed[:], fmt.Sprintf("golden-wordsmog-%s-%d", bc.lexicon, seed))
	g.SeedBag(bagSeed)
	g.StartGame()
	rng := rand.New(rand.NewPCG(seed, 0x601d))
	var out []string
	for g.Playing() == pb.PlayState_PLAYING {
		out = append(out, g.ToCGP(false))
		moves := staticPlayer(t, cfg, g).GenerateMoves(100)
		var tilePlays []*move.Move
		for _, m := range moves {
			if m.Action() == move.MoveTypePlay {
				tilePlays = append(tilePlays, m)
			}
		}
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
	return out
}
