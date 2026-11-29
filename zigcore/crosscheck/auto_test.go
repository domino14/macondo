package crosscheck

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/ai/turnplayer"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

var autoPositions = flag.Int("crosscheck.autos", 1,
	"positions per phase (early sim, late sim, pre-endgame, endgame) per case in the go auto cross-check")

// The elite bot's sims, made smaller for the cross-check: fewer candidates
// and smaller best-arm caps (the rest is the bot's: plies, Stop99, bag
// cycles, inference first).
const (
	autoCandidates = 10
	autoCap        = 200
	autoBestCap    = 1000
)

// autoPhase is the search the elite bot makes, by the tiles its player
// can't see.
func autoPhase(unseen int) string {
	switch {
	case unseen <= game.RackTileLimit:
		return "endgame"
	case unseen == game.RackTileLimit+1:
		return "peg"
	case unseen <= 2*game.RackTileLimit:
		return "late"
	}
	return "early"
}

// TestAutoCrossCheck has the elite bot (Go's BestPlay, on one thread, with
// inference in budget mode and the opponent's rack unknown) and the Zig
// engine's go auto choose a move after a turn of a static game, at turns
// of every phase. The sims and the pre-endgame must choose the same move
// (or, in the pre-endgame, one it finds exactly as good: tied plays keep
// each engine's generation order);
// endgame moves, chosen by different searches (and the Zig engine plays a
// move that goes out and wins at once), must be as good by an exact solve:
// the same final spread, or both wins.
func TestAutoCrossCheck(t *testing.T) {
	t.Parallel()
	e := startEngine(t)
	e.Timeout = 10 * time.Minute
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	for _, opt := range []string{"DataPath value " + dataPath, "Threads value 1"} {
		if err := e.Send("setoption name " + opt); err != nil {
			t.Fatal(err)
		}
	}
	const master = 20261129
	byPhase := map[string]int{}
	for _, bc := range boardCases {
		if bc.peg {
			continue
		}
		t.Run(bc.lexicon+"-"+bc.layout, func(t *testing.T) {
			skipLargeBoardInShort(t, bc)
			if testing.Short() && bc.lexicon != "NWL23" {
				t.Skip("one lexicon in -short mode")
			}
			if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", bc.lexicon+".kwg")); err != nil {
				t.Skipf("no %s word graph", bc.lexicon)
			}
			cases := autoCasesFrom(t, cfg, bc, master, *autoPositions)
			for i, c := range cases {
				phase := compareAuto(t, e, cfg, c, uint64(i+1), *inferBudget)
				byPhase[phase]++
			}
		})
	}
	t.Logf("turns that match, by phase: %v", byPhase)
}

// autoCasesFrom plays static games until it has n turns of each phase (as
// seen by the player after the move), or 30 games. The 21x21 board has no
// pre-endgame turns: on one thread Go's pre-endgame values every one of
// thousands of plays there, for hours.
func autoCasesFrom(t *testing.T, cfg *config.Config, bc boardCase, master uint64, n int) []inferCase {
	t.Helper()
	phases := []string{"early", "late", "peg", "endgame"}
	switch {
	case testing.Short():
		// CI: the sims alone (Go's pre-endgame and endgame on one thread
		// take minutes).
		phases = []string{"early", "late"}
	case bc.layout == board.SuperCrosswordGameLayout:
		phases = []string{"early", "late", "endgame"}
	}
	rules, err := game.NewBasicGameRules(cfg, bc.lexicon, bc.layout, bc.dist, game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	players := []*pb.PlayerInfo{{Nickname: "p1", RealName: "p1"}, {Nickname: "p2", RealName: "p2"}}
	got := map[string][]inferCase{}
	full := func() bool {
		for _, ph := range phases {
			if len(got[ph]) < n {
				return false
			}
		}
		return true
	}
	for gi := 0; gi < 30 && !full(); gi++ {
		g, err := game.NewGame(rules, players)
		if err != nil {
			t.Fatal(err)
		}
		g.SeedBag(automatic.DeriveSeed(master, gi))
		g.StartGame()
		p := staticPlayer(t, cfg, g)
		// One early turn a game (the fifth), every later one.
		for turn := 0; g.Playing() == pb.PlayState_PLAYING; turn++ {
			alph := g.Alphabet()
			me := g.PlayerOnTurn()
			before := fmt.Sprintf("%s %s/%s %d/%d %d lex %s; ld %s; bdn %s;",
				g.Board().ToFEN(alph), g.RackFor(me).TilesOn().UserVisible(alph),
				g.RackFor(1-me).TilesOn().UserVisible(alph),
				g.PointsFor(me), g.PointsFor(1-me), g.ScorelessTurns(), bc.lexicon, bc.dist, bc.layout)
			m := new(move.Move)
			m.CopyFrom(turnplayer.GenBestStaticTurn(g, p, me))
			if err := g.PlayMove(m, false, 0); err != nil {
				t.Fatal(err)
			}
			if g.Playing() != pb.PlayState_PLAYING {
				break
			}
			// What the player now on turn can't see.
			unseen := g.Bag().TilesRemaining() + int(g.RackFor(me).NumTiles())
			ph := autoPhase(unseen)
			if ph == "early" && turn != 4 {
				continue
			}
			if len(got[ph]) < n && slices.Contains(phases, ph) {
				got[ph] = append(got[ph], inferCase{before: before, m: m})
			}
		}
	}
	var out []inferCase
	for _, ph := range phases {
		out = append(out, got[ph]...)
	}
	return out
}

// compareAuto plays c's move and has both engines choose the reply; it
// returns the phase.
func compareAuto(t *testing.T, e *Engine, cfg *config.Config, c inferCase, seed uint64, budget int) string {
	t.Helper()
	g := parseCGP(t, cfg, c.before)
	g.SeedBag(automatic.DeriveSeed(seed, 0))
	alph := g.Alphabet()
	mover := g.PlayerOnTurn()
	m := new(move.Move)
	m.CopyFrom(c.m)
	lm := lastMoveNotation(m, g.Board(), alph)
	if err := g.PlayMove(m, true, 0); err != nil {
		t.Fatal(err)
	}
	me := g.PlayerOnTurn()
	after := fmt.Sprintf("%s %s/ %d/%d %d lex %s; ld %s; bdn %s; lm %s %d;",
		g.Board().ToFEN(alph), g.RackFor(me).TilesOn().UserVisible(alph),
		g.PointsFor(me), g.PointsFor(mover), g.ScorelessTurns(),
		g.LexiconName(), g.Rules().LetterDistributionName(), g.Rules().BoardName(), lm, m.Score())
	spread := g.PointsFor(me) - g.PointsFor(mover)

	// Go: the elite bot, as the Zig engine sees the position (the
	// opponent's rack unknown, the bag every unseen tile in order).
	g.ThrowRacksInFor(1 - me)
	slices.Sort(g.Bag().Tiles())
	leaves := ""
	if g.Rules().BoardName() == board.SuperCrosswordGameLayout {
		leaves = "super-leaves.klv2"
	}
	conf := &bot.BotConfig{
		Config:     *cfg,
		LeavesFile: leaves,
		// The bot Lambda's.
		MinSimPlies:           5,
		UseOppRacksInAnalysis: true,
		SimPlays:              autoCandidates,
		SimStopCap:            autoCap,
		SimPlayCap:            autoBestCap,
		InferenceBudget:       budget,
		// The engines' searches of the endgames rollouts reach stop on
		// different limits (Go's time, Zig's nodes).
		NoSimEndgameLeaves:    true,
		SimThreads:            1,
		EndgameThreads:        1,
		PreendgameThreads:     1,
		EndgameTTableFraction: 0.002,
	}
	bp, err := bot.NewBotTurnPlayerFromGame(g, conf, pb.BotRequest_SIMMING_INFER_BOT)
	if err != nil {
		t.Fatal(err)
	}
	goMove, err := bp.BestPlay(context.Background())
	if err != nil {
		t.Fatalf("%s: Go: %v", after, err)
	}
	want := ucgiMove(goMove, alph)

	if err := e.Send("position cgp " + after); err != nil {
		t.Fatal(err)
	}
	cmd := fmt.Sprintf("go auto seed %d candidates %d cap %d bestcap %d inferbudget %d leaves 0 movetime 3600000",
		seed, autoCandidates, autoCap, autoBestCap, budget)
	lines, err := e.Command(cmd, "bestmove")
	if err != nil {
		t.Fatalf("%s: %v", after, err)
	}
	if len(lines) == 0 || !strings.HasPrefix(lines[0], "info string mode ") {
		t.Fatalf("%s: no mode first: %q", after, lines)
	}
	mode := strings.TrimPrefix(lines[0], "info string mode ")
	phase := autoPhase(g.Bag().TilesRemaining() + int(g.RackFor(1-me).NumTiles()))
	if wantMode := map[string]string{"early": "sim", "late": "sim"}[phase]; mode != wantMode && mode != phase {
		t.Fatalf("%s: phase %s, Zig chose %s", after, phase, mode)
	}
	got := strings.TrimPrefix(lines[len(lines)-1], "bestmove ")
	if got == want {
		t.Logf("%s: %s, both chose %s", after, phase, got)
		return phase
	}
	// Plays the pre-endgame finds exactly as good (the same wins, draws,
	// losses and spread) keep the order each engine generated them in.
	if phase == "peg" {
		if zr, ok := pegRecord(lines, got); ok {
			if gr, ok := pegRecord(lines, want); ok && gr == zr {
				t.Logf("%s: peg, Go chose %s, Zig %s: tied (%s)", after, want, got, zr)
				return phase
			}
		}
	}
	if phase != "endgame" {
		t.Fatalf("%s (%s): Go chose %s, Zig %s; Zig said:\n  %s", after, cmd, want, got, strings.Join(lines, "\n  "))
	}
	// Each move solved exactly, alone.
	value := func(mv string) int {
		t.Helper()
		ls, err := e.Command("go endgame only "+mv, "bestmove")
		if err != nil {
			t.Fatalf("%s: %v", after, err)
		}
		return endgameValue(t, ls)
	}
	gv, zv := value(want), value(got)
	if gv != zv && !(spread+gv > 0 && spread+zv > 0) {
		t.Fatalf("%s: Go chose %s (%+d), Zig %s (%+d), spread %d", after, want, gv, got, zv, spread)
	}
	t.Logf("%s: Go chose %s (%+d), Zig %s (%+d): both win", after, want, gv, got, zv)
	return phase
}

// pegRecord is mv's result on its `info peg move` line: points, wins,
// draws, losses and spread.
func pegRecord(lines []string, mv string) (string, bool) {
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) > 4 && f[0] == "info" && f[1] == "peg" && f[2] == "move" && f[3] == mv {
			return strings.Join(f[4:], " "), true
		}
	}
	return "", false
}

// endgameValue is the spread of the last `info endgame` line before
// bestmove.
func endgameValue(t *testing.T, lines []string) int {
	t.Helper()
	for i := len(lines) - 1; i >= 0; i-- {
		f := strings.Fields(lines[i])
		if len(f) < 3 || f[0] != "info" || f[1] != "endgame" {
			continue
		}
		for j := 2; j+1 < len(f); j++ {
			if f[j] == "spread" {
				v, err := strconv.Atoi(f[j+1])
				if err != nil {
					t.Fatalf("bad endgame line %q", lines[i])
				}
				return v
			}
		}
	}
	t.Fatalf("no endgame value in %q", lines)
	return 0
}
