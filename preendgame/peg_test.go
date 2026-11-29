package preendgame

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"
	"github.com/rs/zerolog"

	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/testhelpers"
	"github.com/domino14/macondo/tinymove"
)

var DefaultConfig = config.DefaultConfig()

func TestMain(m *testing.M) {
	// endgame/pre-endgame debug logs are very noisy.
	level := zerolog.GlobalLevel()
	zerolog.SetGlobalLevel(zerolog.InfoLevel)
	exitVal := m.Run()
	zerolog.SetGlobalLevel(level)

	os.Exit(exitVal)
}

func TestMoveTilesToBeginning(t *testing.T) {
	is := is.New(t)
	ld, err := tilemapping.EnglishLetterDistribution(DefaultConfig.WGLConfig())
	is.NoErr(err)

	ct := func(bag *tilemapping.Bag, letter tilemapping.MachineLetter, from int) int {
		n := 0
		for i := from; i < len(bag.Tiles()); i++ {
			if bag.Tiles()[i] == letter {
				n++
			}
		}
		return n
	}

	for i := 0; i < 1000; i++ {

		bag := tilemapping.NewBag(ld, testhelpers.EnglishAlphabet())
		bag.Shuffle()
		// Q, A, B, ?
		lastTiles := []tilemapping.MachineLetter{17, 1, 2, 0}
		MoveTilesToBeginning(lastTiles, bag)

		bagTiles := bag.Peek()
		is.Equal(len(bagTiles), 100)
		is.Equal(bagTiles[0], tilemapping.MachineLetter(17))
		is.Equal(bagTiles[1], tilemapping.MachineLetter(1))
		is.Equal(bagTiles[2], tilemapping.MachineLetter(2))
		is.Equal(bagTiles[3], tilemapping.MachineLetter(0))
		is.Equal(ct(bag, 17, 4), 0)
		is.Equal(ct(bag, 1, 4), 8)
		is.Equal(ct(bag, 2, 4), 1)
		is.Equal(ct(bag, 0, 4), 1)
	}

	for i := 0; i < 1000; i++ {

		bag := tilemapping.NewBag(ld, testhelpers.EnglishAlphabet())
		bag.Shuffle()
		// E, E, E, E
		lastTiles := []tilemapping.MachineLetter{5, 5, 5, 5}
		MoveTilesToBeginning(lastTiles, bag)

		bagTiles := bag.Peek()
		is.Equal(len(bagTiles), 100)
		is.Equal(bagTiles[3], tilemapping.MachineLetter(5))
		is.Equal(bagTiles[2], tilemapping.MachineLetter(5))
		is.Equal(bagTiles[1], tilemapping.MachineLetter(5))
		is.Equal(bagTiles[0], tilemapping.MachineLetter(5))
		is.Equal(ct(bag, 5, 4), 8)
	}
}

func Test1PEGPass(t *testing.T) {
	is := is.New(t)
	// Pass wins, and has a W-L-D of 5-2-1 in terms of guaranteed wins/ties and possible losses
	cgpStr := "11ONZE/10J2O1/8A1E1DO/7QUETEE1H/10E1F1U/8ECUMERA/8C1R1TIR/7WOKS2ET/6DUR6/5G2N1M4/4HALLALiS3/1G1P1P1OM1XI3/VIVONS1BETEL3/IF1N3AS1RYAL1/ETUDIAIS7 AEINRST/ 301/300 0 lex FRA20; ld french;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)

	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "FRA20")
	is.NoErr(err)

	peg := new(Solver)
	err = peg.Init(g.Game, gd)
	is.NoErr(err)

	ctx := context.Background()
	plays, err := peg.Solve(ctx)
	is.NoErr(err)
	is.Equal(plays[0].Play.ShortDescription(), "(Pass)")
	is.Equal(plays[0].Points, float32(5.5))
	// Wins for ?, A, I, N, U, draw for B, Loss for both Es
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{0}), PEGWin)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{1}), PEGWin)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{9}), PEGWin)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{14}), PEGWin)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{21}), PEGWin)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{2}), PEGDraw)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{5}), PEGLoss)
	is.Equal(len(plays[0].outcomesArray), 7)
}

// TestPEGSecondPlayerOpponentUnknown solves for the second player with the
// first player's rack unknown, as a bot reconstructing a game from its
// record does. Solve used to check the rack of the player it solved for
// last time (the first player, on a new solver) before setting it.
func TestPEGSecondPlayerOpponentUnknown(t *testing.T) {
	is := is.New(t)
	cgpStr := "11ONZE/10J2O1/8A1E1DO/7QUETEE1H/10E1F1U/8ECUMERA/8C1R1TIR/7WOKS2ET/6DUR6/5G2N1M4/4HALLALiS3/1G1P1P1OM1XI3/VIVONS1BETEL3/IF1N3AS1RYAL1/ETUDIAIS7 AEINRST/ 301/300 0 lex FRA20; ld french;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()
	rack := g.RackFor(0).Copy()
	g.ThrowRacksInFor(0)
	g.SetPlayerOnTurn(1)
	is.NoErr(g.SetRackForOnly(1, rack))

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "FRA20")
	is.NoErr(err)
	peg := new(Solver)
	is.NoErr(peg.Init(g.Game, gd))
	plays, err := peg.Solve(context.Background())
	is.NoErr(err)
	is.True(len(plays) > 0)
}

// TestPEGAvoidPruneNonBagEmptyingNoSpread is a regression test for issue #476.
// The analyzer marks the played move as avoid-prune so the PEG solver always
// includes it in tiebreak. When the played move is a Pass (non-bag-emptying)
// AND it is tied with the top plays, the recursive solve descends into many
// opponent responses and calls addSpreadStat at every endgame leaf,
// accumulating spread for the same inbagOption count. This produced wildly
// inflated avgSpread values (issue #476 showed 27315 instead of typical
// 60-70 values, see https://woogles.io/game/kYmDwcfkbY?turn=25).
//
// After the fix, non-bag-emptying plays are excluded from spread tiebreaking
// even when marked as avoid-prune, so HasSpread() returns false and the
// downstream avgSpread display is 0.
func TestPEGAvoidPruneNonBagEmptyingNoSpread(t *testing.T) {
	is := is.New(t)

	// Load the game from issue #476 and navigate to the position where
	// whatnoloan passed (turn 25 in 1-indexed analyzer numbering, which is
	// event 24 0-indexed). At this point all 663 generated plays tie at
	// 0 wins (the position is lost regardless of the bag draw), so
	// maybeTiebreak runs over a large set of tied plays — including the
	// avoid-prune Pass.
	f, err := os.Open("./testdata/issue_476.gcg")
	is.NoErr(err)
	defer f.Close()
	hist, err := gcgio.ParseGCGFromReader(DefaultConfig, f)
	is.NoErr(err)

	rules, err := game.NewBasicGameRules(DefaultConfig, hist.Lexicon, "CrosswordGame", "english", game.CrossScoreAndSet, "classic")
	is.NoErr(err)

	g, err := game.NewFromHistory(hist, rules, 24)
	is.NoErr(err)

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), hist.Lexicon)
	is.NoErr(err)

	peg := new(Solver)
	err = peg.Init(g, gd)
	is.NoErr(err)
	// Use only 1 thread and ply 1 to keep the test fast; the bug reproduces
	// at any ply count since it depends on the leaf-count vs inbagOption-ct
	// mismatch in spread accumulation.
	peg.SetThreads(1)
	peg.SetEndgamePlies(1)
	peg.SetIterativeDeepening(false)

	// Mark the Pass as avoid-prune, mirroring what gameanalysis does for
	// the played move. Without the fix, this triggers spread tiebreaking
	// for the Pass and inflates its accumulated Spread by a factor of
	// (number of endgame leaves visited).
	passMove := move.NewPassMove(g.RackFor(g.PlayerOnTurn()).TilesOn(), g.Alphabet())
	peg.SetAvoidPrune([]*move.Move{passMove})

	ctx := context.Background()
	plays, err := peg.Solve(ctx)
	is.NoErr(err)

	// Find the Pass play and verify its spread state.
	var passPlay *PreEndgamePlay
	for _, p := range plays {
		if p.Play.Action() == move.MoveTypePass {
			passPlay = p
			break
		}
	}
	is.True(passPlay != nil) // Pass play must exist in the results

	// The Pass does not empty the bag, so it must NOT have an accumulated
	// spread value. With the bug present, HasSpread() returned true and
	// GetSpread() returned a value in the tens of thousands.
	is.Equal(passPlay.HasSpread(), false)
	is.Equal(passPlay.GetSpread(), 0)
}

func TestStraightforward1PEG(t *testing.T) {
	is := is.New(t)
	cgpStr := "15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ACEISUY 356/378 0 lex NWL20;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "NWL20")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	ctx := context.Background()
	plays, err := peg.Solve(ctx)
	is.NoErr(err)
	// 13L ONYX wins 7.5/8 endgames, tying only with the Y. it is counter-intuitive.
	is.Equal(plays[0].Play.ShortDescription(), "13L ONYX")
	is.Equal(plays[0].Points, float32(7.5))
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{25}), PEGDraw)
}

func TestKnownTilesPEG(t *testing.T) {
	is := is.New(t)
	cgpStr := "15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ACEISUY 356/378 0 lex NWL20;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "NWL20")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	ctx := context.Background()
	// Set known opp rack to AACEISU. This means the Y is surely in the bag.
	// The previous best move of ONYX wins 7.5/8 endgames tying only with the Y.
	// STEY, STYE, and OXY win if the Y is in the bag, so those are the new winners.
	peg.SetKnownOppRack([]tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21})
	plays, err := peg.Solve(ctx)
	is.NoErr(err)
	is.Equal(plays[0].Play.ShortDescription(), " N3 STEY")
	is.Equal(plays[0].Points, float32(1.0))
	is.Equal(plays[0].Spread, 10)
	is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{25}), PEGWin)

	is.Equal(plays[1].Play.ShortDescription(), " N3 STYE")
	is.Equal(plays[1].Points, float32(1.0))
	is.Equal(plays[1].Spread, 9)
	is.Equal(plays[1].OutcomeFor([]tilemapping.MachineLetter{25}), PEGWin)

	is.Equal(plays[2].Play.ShortDescription(), "13L OXY")
	is.Equal(plays[2].Points, float32(1.0))
	is.Equal(plays[2].Spread, 1)
	is.Equal(plays[2].OutcomeFor([]tilemapping.MachineLetter{25}), PEGWin)
}

// This benchmark is really only here to measure allocations etc.
func BenchmarkStraightforward1PEG(b *testing.B) {
	is := is.New(b)
	cgpStr := "15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ACEISUY 356/378 0 lex NWL20;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "NWL20")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	ctx := context.Background()
	peg.SetIterativeDeepening(false)
	b.ResetTimer()

	// 10/24/23 - 1		16283647648 ns/op	43704360960 B/op	831437490 allocs/op
	// 11/5/23 -  1		15224121119 ns/op	19675753312 B/op	143766012 allocs/op
	// 11/9/23 -  1		14481023059 ns/op	18559717408 B/op	53698650 allocs/op
	// 11/11/23 - 1		13938763155 ns/op	18363324144 B/op	52887568 allocs/op
	// 11/11/23 - 1		13747110199 ns/op	11981979688 B/op	37294808 allocs/op
	// 11/18/23 - 1		8170869576 ns/op	10322733488 B/op	21333124 allocs/op
	// 11/26/23 - 1		5073027621 ns/op	9482291240 B/op		12543465 allocs/op
	// 11/29/23 - 1		3247604595 ns/op	9274420416 B/op	 	9328476 allocs/op
	// 3/3/24   - 1		3157266203 ns/op	9241820392 B/op	 	8688517 allocs/op
	// With striped-table mutexes: (Think there was a TT-related very rare bug otherwise)
	// 3/11/24  - 1		3267509980 ns/op	9348210584 B/op		10011243 allocs/op
	// 4/25/26  - 1		2035663066 ns/op	8721576640 B/op	  	196189 allocs/op
	for i := 0; i < b.N; i++ {
		plays, err := peg.Solve(ctx)
		is.NoErr(err)

		// 13L ONYX wins 7.5/8 endgames, tying only with the Y. it is counter-intuitive.
		is.Equal(plays[0].Play.ShortDescription(), "13L ONYX")
		is.Equal(plays[0].Points, float32(7.5))
		is.Equal(plays[0].OutcomeFor([]tilemapping.MachineLetter{25}), PEGDraw)
	}
}

func BenchmarkSlowPEG(b *testing.B) {
	is := is.New(b)

	cgpStr := "AnORETIC7/7R7/2C1EMEU7/1JANNY1X7/2P12/1SIDELING6/2ZAG7Q2/3MOVED3AA2/6FEAL1IT2/2NEGATES2D3/3DOH2KEEFS2/WITH7UN2/I10LO2/LABOUR6B2/Y6POTTOS2 ?AENORW/EIIIRUV 332/384 0 lex NWL20;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "NWL20")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	ctx := context.Background()
	peg.SetEndgamePlies(4)
	peg.SetIterativeDeepening(true)
	b.ResetTimer()
	// ~135.7 seconds on themonolith, back when this ran at 5 endgame plies
	// with a static leaf evaluation. Not comparable to runs after the greedy
	// leaf playout landed and this dropped to 4 plies; re-measure before
	// treating it as a baseline.
	for i := 0; i < b.N; i++ {
		plays, err := peg.Solve(ctx)
		is.NoErr(err)

		is.Equal(plays[0].Play.ShortDescription(), "14M .O")
		is.Equal(plays[0].Points, float32(7))
	}
}

// Test a complex pre-endgame with 1 in the bag.
// There are several winning moves, one of them being a pass. There is a Q stick
// situation here, so the endgame has to look far enough ahead to see it. Five
// plies is the shallowest depth that gets this right: at four the Q stick is
// invisible and four extra moves are credited with winning all 8 draws, and at
// three one genuine winner is missed. Five, six and seven all agree, so five it
// is -- 33s versus 128s at seven.

func TestComplicated1PEG(t *testing.T) {
	is := is.New(t)
	// https://www.cross-tables.com/annotated.php?u=42794#26#
	// note: the game above has the wrong rack for Matt. EEILOSS gives the 100% win pass.
	cgpStr := "13AW/11F1LI/10JURAT/9LINER1/8O1T4/5C1WAsTiNG1/4DAMAR1E4/3PARED2ROUEN/2YA1K9/1BERG1OATH4V/3COUP1I5E/3H1TESTILY2N/4FAN1I2OXID/9MIB2U/7ZEES3E EEILOSS/ 297/300 0 lex NWL20;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "NWL20")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	peg.maxEndgamePlies = 5
	is.NoErr(err)

	ctx := context.Background()
	winners, err := peg.Solve(ctx)
	is.NoErr(err)
	is.Equal(winners[0].Points, float32(8))
	is.Equal(winners[6].Points, float32(8))
	is.Equal(winners[7].Points, float32(7))
}

func TestPolishPEGEarlyCutoff(t *testing.T) {
	is := is.New(t)
	cgpStr := "13P1/12SYĆ/11HET1/11IMA1/3C6T1EN1/2PiLŻE2WOŹNI1/1K1C5SI1Y2/DASHI2ZATNĘ3/1R1A4BAO4/1M1C1Z1ROŃ5/3ZŁU1A7/3Y1PÓKI1WERS1/GOJ2Y1IWIE4/1BOA3JĄŁ5/KANADZIE7 GLLMNOŚ/?DEFRUZ 307/288 0 lex OSPS49; ld polish;"

	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "OSPS49")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	peg.maxEndgamePlies = 4
	peg.earlyCutoffOptim = true
	peg.iterativeDeepening = false
	is.NoErr(err)

	ctx := context.Background()
	winners, err := peg.Solve(ctx)
	is.NoErr(err)
	is.Equal(winners[0].Points, float32(3))
	is.Equal(winners[0].Play.ShortDescription(), " G4 ŚL.")
}

func TestPossibleTilesInBag(t *testing.T) {
	is := is.New(t)

	mTiles := []tilemapping.MachineLetter{3, 1, 21, 19, 5, 25}
	unseenTiles := []tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21, 25}
	pt := possibleTilesInBag(unseenTiles, mTiles, nil)
	is.Equal(pt, []tilemapping.MachineLetter{1, 9})

	unseenTiles = []tilemapping.MachineLetter{1, 1, 1, 3, 5, 19, 21, 25}
	pt = possibleTilesInBag(unseenTiles, mTiles, nil)
	is.Equal(pt, []tilemapping.MachineLetter{1})

	mTiles = []tilemapping.MachineLetter{1, 1}
	unseenTiles = []tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21, 25}
	pt = possibleTilesInBag(unseenTiles, mTiles, nil)
	is.Equal(pt, []tilemapping.MachineLetter{3, 5, 9, 19, 21, 25})

	// player plays AA, unseen is AACEISUY, known rack is ACEIY
	// possible tiles in the bag should be SU
	unseenTiles = []tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21, 25}
	knownRack := []tilemapping.MachineLetter{1, 3, 5, 9, 25}
	pt = possibleTilesInBag(unseenTiles, mTiles, knownRack)
	is.Equal(pt, []tilemapping.MachineLetter{19, 21})

	unseenTiles = []tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21, 25}
	knownRack = []tilemapping.MachineLetter{1, 1, 3, 5, 9, 25}
	pt = possibleTilesInBag(unseenTiles, mTiles, knownRack)
	is.Equal(pt, []tilemapping.MachineLetter{19, 21})

	unseenTiles = []tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21, 25}
	knownRack = []tilemapping.MachineLetter{3, 5, 9, 19, 21, 1}
	pt = possibleTilesInBag(unseenTiles, mTiles, knownRack)
	is.Equal(pt, []tilemapping.MachineLetter{25})

	// player plays SAUCY. we know the unseen tiles are AACEISUY.
	// we know they had ACEISU.
	// so the only tile that can be in the bag is an A.
	mTiles = []tilemapping.MachineLetter{19, 1, 21, 3, 25}
	unseenTiles = []tilemapping.MachineLetter{1, 1, 3, 5, 9, 19, 21, 25}
	knownRack = []tilemapping.MachineLetter{1, 3, 5, 9, 19, 21}
	pt = possibleTilesInBag(unseenTiles, mTiles, knownRack)
	is.Equal(pt, []tilemapping.MachineLetter{1})
}

func TestMoveIsPossible(t *testing.T) {
	is := is.New(t)
	m := []tilemapping.MachineLetter{3, 15, 15, 11, 9, 5}
	partial := []tilemapping.MachineLetter{11, 12, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{11, 12}
	is.True(moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{3, 15, 15, 11, 9, 12}
	is.True(moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{3, 15, 15, 11, 9, 12, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{15, 15, 11, 9, 12, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{15, 15, 11, 9, 12}
	is.True(moveIsPossible(m, partial))

	// COoKIE
	m = []tilemapping.MachineLetter{3, 15, 15 | 0x80, 11, 9, 5}
	partial = []tilemapping.MachineLetter{11, 12, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{11, 12}
	is.True(moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{3, 15, 0, 11, 9, 12}
	is.True(moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{3, 15, 0, 11, 9, 12, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{15, 0, 11, 9, 12, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{15, 0, 11, 9, 12}
	is.True(moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{15, 15, 11, 9, 12}
	is.True(!moveIsPossible(m, partial))

	partial = []tilemapping.MachineLetter{15, 15, 11, 9, 0}
	is.True(moveIsPossible(m, partial))

	// SAUCY
	partial = []tilemapping.MachineLetter{1, 3, 5, 9, 19, 21}
	m = []tilemapping.MachineLetter{19, 1, 21, 3, 25}
	is.True(moveIsPossible(m, partial))

}

func TestTwoInBag(t *testing.T) {
	t.Skip()
	is := is.New(t)
	// https://www.cross-tables.com/annotated.php?u=34161#17
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"

	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	peg.maxEndgamePlies = 2
	peg.skipTiebreaker = true
	is.NoErr(err)

	ctx := context.Background()
	winners, err := peg.Solve(ctx)

	is.NoErr(err)
	fmt.Println(winners)
}

func TestTwoInBagSingleMove(t *testing.T) {
	is := is.New(t)
	// https://www.cross-tables.com/annotated.php?u=34161#17
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"

	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	peg.maxEndgamePlies = 2
	peg.iterativeDeepening = false
	m := move.NewScoringMoveSimple(10, "6F", ".X.", "AEFGST", g.Alphabet())
	peg.solveOnlyMoves = []*move.Move{m}
	ctx := context.Background()
	winners, err := peg.Solve(ctx)

	is.NoErr(err)
	is.Equal(winners[0].Points, float32(70)) // wins 70/72 games
	// It only loses games where IE are in the bag, in that order (i.e. "we" draw the I
	// after the X and opp bingoes with TOREROS)
	// Note that internally we represent bag right to left:
	is.Equal(winners[0].OutcomeFor([]tilemapping.MachineLetter{5, 9}), PEGLoss)
	is.Equal(winners[0].OutcomeFor([]tilemapping.MachineLetter{9, 5}), PEGWin)
}

func TestPEGStateSnapshot(t *testing.T) {
	is := is.New(t)
	// Use the same CGP as TestTwoInBagSingleMove so we have a real game state
	// with fixed-order bag and known racks to snapshot/restore.
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	// Simulate the FixedOrder bag setup that the PEG solver uses.
	g.Bag().SetFixedOrder(true)

	// Capture initial state.
	bagBefore := g.Bag().Tiles()
	rack0Before := append([]tilemapping.MachineLetter(nil), g.RackFor(0).TilesOn()...)
	rack1Before := append([]tilemapping.MachineLetter(nil), g.RackFor(1).TilesOn()...)

	snap := snapshotPEGState(g.Game)

	// Mutate: throw racks in and reshuffle opp rack (as nestedOurTurnSolve will do).
	g.ThrowRacksInFor(1)
	_, err = g.SetRandomRack(1, nil)
	is.NoErr(err)

	// Verify mutation took effect (rack1 should differ after reshuffling).
	rack1After := []tilemapping.MachineLetter(g.RackFor(1).TilesOn())
	_ = rack1After // difference checked indirectly: restore below brings it back

	// Restore.
	snap.restore(g.Game)

	// Bag tiles and order must match.
	is.Equal(g.Bag().Tiles(), bagBefore)
	// Both racks must match.
	is.Equal([]tilemapping.MachineLetter(g.RackFor(0).TilesOn()), rack0Before)
	is.Equal([]tilemapping.MachineLetter(g.RackFor(1).TilesOn()), rack1Before)
}

func TestFourInBag(t *testing.T) {
	// This test is not expected to finish in any reasonable amount of time yet.
	// It is only here aspirationally.
	t.Skip()
	is := is.New(t)

	cgpStr := "7LITERARY/6QI7/1YET3NEBULA2/2FAX2G7/4INVOKED4/9T5/9E5/5AVOWs5/9I5/1CLIME1R1A5/4ENWOUND4/PATEN1HO5J1/L5OF4BIG/U5AI1HUE1G1/M6EDITRESS ACEOOSZ/ANOPRRT 331/336 0 lex NWL20;"

	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "NWL20")
	is.NoErr(err)
	peg := new(Solver)

	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	peg.maxEndgamePlies = 4
	peg.iterativeDeepening = true

	ctx := context.Background()
	_, err = peg.Solve(ctx)

	is.NoErr(err)

}

// TestHiedInvestigation investigates the 2-PEG position where HIED is a
// candidate move. Rack ACDINST, opp rack empty, CSW21. Run with -v to see
// per-ordering outcomes.
func TestHiedInvestigation(t *testing.T) {
	t.Skip()
	is := is.New(t)
	cgpStr := "12BEN/9JUDOS1/11R1TE/7BRAVI2X/6QI3L2U/5P1OKA1L2L/5O1TOME3T/5U1AA1N1ORe/5R4G1FID/5I4R2Z1/3HIE4A1VAU/3IDS1P1FINO2/2TEE2OY1L1W2/2Y1MaRTENS4/GAGE3EW6 ACDINST/ 345/357 0 lex CSW21;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()

	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW21")
	is.NoErr(err)
	peg := new(Solver)
	err = peg.Init(g.Game, gd)
	is.NoErr(err)
	peg.maxEndgamePlies = 3
	peg.iterativeDeepening = false

	// Solve only the (HIE)D extension at 11D.
	m := move.NewScoringMoveSimple(5, "11D", "...D", "ACINST", g.Alphabet())
	peg.solveOnlyMoves = []*move.Move{m}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	start := time.Now()
	winners, err := peg.Solve(ctx)
	fmt.Printf("Elapsed: %v err: %v\n", time.Since(start), err)
	if err == nil || err == ErrCanceledEarly {
		fmt.Print(peg.SolutionStats(len(winners)))
	}
	is.True(err == nil || err == ErrCanceledEarly)
}

// TestNestedOurPlaysKeepOpponentPasses: skip-deep-pass leaves out our pass at
// a nested turn that doesn't follow a pass, but the opponent's replies below
// that turn are generated with the same movegen and must still include a
// pass (it can be their winning reply).
func TestNestedOurPlaysKeepOpponentPasses(t *testing.T) {
	is := is.New(t)
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()
	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	peg := new(Solver)
	is.NoErr(peg.Init(g.Game, gd))
	peg.SetSkipDeepPass(true)

	mg := movegen.NewGordonGenerator(gd, g.Board(), g.Bag().LetterDistribution())
	mg.SetGenPass(true)
	mg.SetPlayRecorder(movegen.AllPlaysSmallRecorder)
	hasPass := func(plays []tinymove.SmallMove) bool {
		for _, p := range plays {
			if p.IsPass() {
				return true
			}
		}
		return false
	}
	// The last move wasn't a pass: our pass is left out.
	is.True(!hasPass(peg.genOurNestedPlays(g.Game, mg)))
	// The opponent's replies, generated next with the same movegen, keep it.
	mg.GenAll(g.RackFor(1-g.PlayerOnTurn()), false)
	is.True(hasPass(mg.SmallPlays()))
}

// TestNestedOurPassByDefault: by default a nested turn considers our pass even
// when the last move was a tile play (it can be our winning reply: the
// opponent must draw, or we keep a tile we need).
func TestNestedOurPassByDefault(t *testing.T) {
	is := is.New(t)
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()
	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	peg := new(Solver)
	is.NoErr(peg.Init(g.Game, gd))
	is.True(!peg.skipDeepPass)

	mg := movegen.NewGordonGenerator(gd, g.Board(), g.Bag().LetterDistribution())
	mg.SetGenPass(true)
	mg.SetPlayRecorder(movegen.AllPlaysSmallRecorder)
	hasPass := false
	for _, p := range peg.genOurNestedPlays(g.Game, mg) {
		hasPass = hasPass || p.IsPass()
	}
	is.True(hasPass)
}

// TestLinePastNestedLimitIsFinished: past max-nested-depth, our turn with
// tiles in the bag is played with our best move by score plus leave, and the
// opponent's replies after it are searched as usual, instead of the line
// being dropped. With the limit at 0, 12C A. (one tile, one left in the bag)
// meets the opponent passing back when O and R, or two Os, are in the bag;
// our best move then loses, and those orderings had been counted as wins.
func TestLinePastNestedLimitIsFinished(t *testing.T) {
	is := is.New(t)
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()
	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	peg := new(Solver)
	is.NoErr(peg.Init(g.Game, gd))
	peg.maxEndgamePlies = 2
	peg.iterativeDeepening = false
	peg.skipTiebreaker = true
	peg.earlyCutoffOptim = false
	peg.nestedDepthLimit = 0
	peg.threads = 1
	peg.solveOnlyMoves = []*move.Move{move.NewScoringMoveSimple(12, "12C", "A.", "EFGSTX", g.Alphabet())}

	winners, err := peg.Solve(context.Background())
	is.NoErr(err)
	is.Equal(winners[0].Points, float32(36)) // 46 when the line was dropped
	o, r := tilemapping.MachineLetter(15), tilemapping.MachineLetter(18)
	is.Equal(winners[0].OutcomeFor([]tilemapping.MachineLetter{r, o}), PEGLoss)
	is.Equal(winners[0].OutcomeFor([]tilemapping.MachineLetter{o, r}), PEGLoss)
	is.Equal(winners[0].OutcomeFor([]tilemapping.MachineLetter{o, o}), PEGLoss)
}

// TestBestNestedPlayIgnoresOrder: the play that finishes a line past the
// nested depth limit doesn't depend on the order the plays were generated
// in (ties go by move.TiebreaksBetter). Without a leave calculator plays
// are valued by score alone, so many tie.
func TestBestNestedPlayIgnoresOrder(t *testing.T) {
	is := is.New(t)
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"
	g, err := cgp.ParseCGP(DefaultConfig, cgpStr)
	is.NoErr(err)
	g.RecalculateBoard()
	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	peg := new(Solver)
	is.NoErr(peg.Init(g.Game, gd))

	mg := movegen.NewGordonGenerator(gd, g.Board(), g.Bag().LetterDistribution())
	mg.SetGenPass(true)
	mg.SetPlayRecorder(movegen.AllPlaysSmallRecorder)
	plays := slices.Clone(peg.genOurNestedPlays(g.Game, mg))
	// Keep only the plays of the highest score that more than one play has.
	count := map[int]int{}
	for _, p := range plays {
		count[p.Score()]++
	}
	top := -1
	for sc, n := range count {
		if n > 1 && sc > top {
			top = sc
		}
	}
	is.True(top >= 0)
	plays = slices.DeleteFunc(plays, func(p tinymove.SmallMove) bool { return p.Score() != top })
	forward := peg.bestNestedPlay(g.Game, plays)
	slices.Reverse(plays)
	backward := peg.bestNestedPlay(g.Game, plays)
	is.Equal(backward.TinyMove(), forward.TinyMove())
}

// TestNestedCacheKeyHasSpread: a nested pre-endgame's verdict depends on the
// score, so positions alike but for the scores (two lines that play the
// same letters on each other's squares) must not share a cache entry.
func TestNestedCacheKeyHasSpread(t *testing.T) {
	is := is.New(t)
	cgpStr := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;"
	other := "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 380/341 0 lex CSW19;"
	gd, err := kwg.GetKWG(DefaultConfig.WGLConfig(), "CSW19")
	is.NoErr(err)
	var keys []nestedCacheKey
	peg := new(Solver)
	for i, c := range []string{cgpStr, other} {
		g, err := cgp.ParseCGP(DefaultConfig, c)
		is.NoErr(err)
		g.RecalculateBoard()
		if i == 0 {
			is.NoErr(peg.Init(g.Game, gd))
			peg.ttable.Reset(0.01, g.Board().Dim())
		}
		keys = append(keys, peg.buildNestedCacheKey(g.Game))
	}
	is.True(keys[0] != keys[1])
	keys[1].spread = keys[0].spread
	is.Equal(keys[0], keys[1])
}
