package gameanalysis

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gcgio"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// An endgame whose played move puts one tile down, written down the board
// (G8 .O, an O under an S that also makes OOF across): the engine writes
// it across (9G O..), and the analysis used to fail with "played move not
// found in variations".
func TestEndgameOneTilePlayWrittenDown(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeEndgameTurn(t, "testdata/one_tile_endgame.gcg", 26)
	is.NoErr(err)
	is.Equal(ta.PlayedMove.BoardCoords(), "G8")
	// Written with the S it plays through.
	is.Equal(ta.PlayedDescription(), "G8 (S)O")
	is.True(ta.WasOptimal)
	is.Equal(ta.OptimalMove.Score(), 10)
}

// The same turn with a phony that stood (9C .Q: NQ and TQO): the engine
// doesn't generate it, and solves it as given.
func TestEndgamePhonyPlayed(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeEndgameTurn(t, "testdata/phony_endgame.gcg", 26)
	is.NoErr(err)
	is.Equal(ta.PlayedMove.Score(), 23)
	// It does better than the best move the lexicon allows: it unloads the Q.
	is.Equal(ta.SpreadLoss, int16(-42))
	is.Equal(ta.OptimalMove.Score(), 10)
	found := false
	for _, v := range ta.OtherVariations {
		if len(v.Moves) > 0 && v.Moves[0].MoveDescription == ta.PlayedDescription() {
			found = true
		}
	}
	is.True(found)
}

func analyzeEndgameTurn(t *testing.T, gcg string, turn int) (*TurnAnalysis, error) {
	t.Helper()
	return analyzeTurn(t, gcg, "CSW24", turn)
}

// A phony that stood in a sim (doug's junk NDT instead of the DONATES
// bingo): simmed with the plays, and graded on win probability.
func TestSimPhonyPlayed(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeTurn(t, "testdata/phony_sim.gcg", "NWL23", 4)
	is.NoErr(err)
	is.True(ta.IsPhony)
	is.Equal(ta.PlayedMove.Score(), 13)
	is.Equal(strings.TrimSpace(ta.OptimalMove.ShortDescription()), "10B DONATES")
	is.True(ta.PlayedWinProb > 0)
	is.True(ta.WinProbLoss > 0.07) // a Large mistake
	is.Equal(ta.MistakeCategory, "Large")
	is.True(!ta.WasOptimal)
	is.True(hasPlayedSim(ta))
}

// A phony with 4 tiles in the bag: simmed, graded on win probability.
func TestSimPhonyPlayedLate(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeTurn(t, "testdata/phony_sim_late.gcg", "NWL23", 23)
	is.NoErr(err)
	is.Equal(ta.Phase, PhaseEarlyPreEndgame)
	is.True(ta.IsPhony)
	is.Equal(ta.PlayedMove.Score(), 21)
	is.True(ta.WinProbLoss > 0.0025 && ta.WinProbLoss <= 0.03) // a Small mistake
	is.Equal(ta.MistakeCategory, "Small")
	is.True(hasPlayedSim(ta))
}

// A phony that stood in a pre-endgame (UOHT, keeping the Q): solved, and,
// every play losing every ordering, graded on the spread tiebreak.
func TestPEGPhonyPlayed(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeTurn(t, "testdata/phony_peg.gcg", "NWL23", 24)
	is.NoErr(err)
	is.Equal(ta.Phase, PhasePreEndgame)
	is.True(ta.IsPhony)
	is.Equal(strings.TrimSpace(ta.OptimalMove.ShortDescription()), "M2 QUOTH")
	is.Equal(ta.OptimalWinProb, 0.0)
	is.Equal(ta.WinProbLoss, 0.0)
	// The spread tiebreak: 21 since the pre-endgame's endgame playouts
	// count what going out earns (16 before).
	is.Equal(ta.SpreadLoss, int16(21))
	is.Equal(ta.MistakeCategory, "Large")
	played := 0
	for _, p := range ta.TopPEGPlays {
		if p.IsPlayedMove {
			played++
		}
		// Every play loses every ordering it was solved over.
		if !p.IsIgnored {
			is.Equal(p.Wins+p.Draws, 0.0)
			is.True(p.Losses > 0)
		}
	}
	is.Equal(played, 1)
	// How the search went: the depth it finished, of those asked for.
	is.Equal(ta.PEGStatus, "done")
	is.Equal(ta.PEGPlies, 2) // analyzeTurnWith's
	is.Equal(ta.PEGDepth, ta.PEGPlies)
	is.Equal(ta.PEGModel, "pessimistic")
	is.True(ta.PEGEndgames > 0)
	is.True(ta.PEGOrderings > 0)
	t.Logf("peg: %s, depth %d of %d, %d endgames, %d ms, %d orderings", ta.PEGStatus, ta.PEGDepth, ta.PEGPlies, ta.PEGEndgames, ta.PEGMs, ta.PEGOrderings)
}

// A phony challenged off with one in the bag (HERTU), every play losing
// every ordering: graded as the pass it came to, which the pre-endgame has
// no spread for, and not as the best move.
func TestPEGPhonyChallengedOff(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeTurn(t, "testdata/phony_peg_off.gcg", "RD29", 21)
	is.NoErr(err)
	is.Equal(ta.Phase, PhasePreEndgame)
	is.True(ta.IsPhony && ta.PhonyChallenged)
	is.Equal(ta.PlayedMove.Action(), move.MoveTypePass)
	is.Equal(ta.OptimalWinProb, 0.0)
	is.Equal(ta.WinProbLoss, 0.0)
	t.Logf("best %s, %d points lost, %s", ta.OptimalMoveStr, ta.SpreadLoss, ta.MistakeCategory)
	is.True(ta.SpreadLoss >= 21 && ta.SpreadLoss <= 27) // 24; 25 solved
	finalizeGrade(ta)
	is.Equal(ta.MistakeCategory, "Large")
	is.True(!ta.WasOptimal)
	for _, p := range ta.TopPEGPlays {
		is.Equal(p.HasSpread, !p.IsPlayedMove)
		is.True(len(p.Outcomes) > 0) // the pre-endgame's, not lost to the sim
	}
}

// A challenge that cost the turn (a valid TiTBITS challenged under double
// challenge), which a GCG reads back as the lost turn: graded as the pass it
// amounts to, as it was when the GCG read it as a pass.
func TestLostChallengeGradedAsPass(t *testing.T) {
	is := is.New(t)
	ta, err := analyzeTurn(t, "testdata/lost_challenge.gcg", "NWL23", 10)
	is.NoErr(err)
	is.Equal(ta.PlayedMove.Action(), move.MoveTypePass)
	is.True(!ta.WasOptimal)
	is.True(hasPlayedSim(ta))
	t.Logf("win%% loss %.4f, spread loss %d, %s", ta.WinProbLoss, ta.SpreadLoss, ta.MistakeCategory)
}

func hasPlayedSim(ta *TurnAnalysis) bool {
	for _, p := range ta.TopSimPlays {
		if p.IsPlayedMove {
			return true
		}
	}
	return false
}

// analyzeTurn analyzes one turn of a game on the engine, with small sims.
func analyzeTurn(t *testing.T, gcg, lexicon string, turn int) (*TurnAnalysis, error) {
	t.Helper()
	return analyzeTurnWith(t, gcg, lexicon, turn, nil)
}

// analyzeTurnWith is analyzeTurn with the configuration changed by tweak.
func analyzeTurnWith(t *testing.T, gcg, lexicon string, turn int, tweak func(*AnalysisConfig)) (*TurnAnalysis, error) {
	t.Helper()
	path := enginePath(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", lexicon+".kwg")); err != nil {
		t.Skip("no " + lexicon + " in the data path; set MACONDO_DATA_PATH")
	}
	h, err := gcgio.ParseGCG(cfg, gcg)
	if err != nil {
		t.Fatal(err)
	}
	e, err := siuengine.Start(path, siuengine.Options{DataPath: dataPath, Threads: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { e.Close() })
	ac := DefaultAnalysisConfig()
	ac.Threads = 1
	ac.SimPlaysEarlyMid, ac.SimPliesEarlyMid, ac.SimStopEarlyMid = 10, 2, 95
	ac.SimPlaysEarlyPreEndgame, ac.SimPliesEarlyPreEndgame, ac.SimStopEarlyPreEndgame = 10, 2, 95
	ac.SimBestPlayCap = 2000
	ac.PEGPlies = 2
	if tweak != nil {
		tweak(ac)
	}
	a := New(cfg, ac, "test")
	a.SetEngine(e)
	return a.AnalyzeSingleTurnFromHistory(context.Background(), h, turn)
}

// The tiles of a phony challenged off stay known on its player's rack
// until they play them, every turn of the opponent's analyzed meanwhile
// dealing them: emely's 4B TIL(AX) comes off, doug's 9G EAU right after
// and A5 LATINO (her Z(AX) kept them) both know ILT; after her TEIID, which
// played the T and an I, L.
func TestKnownOppTilesHeld(t *testing.T) {
	is := is.New(t)
	for turn, want := range map[int]string{7: "ILT", 9: "ILT", 11: "L"} {
		ta, err := analyzeTurn(t, "../gcgio/testdata/doug_v_emely.gcg", "NWL23", turn)
		is.NoErr(err)
		is.Equal(ta.PlayerName, "doug")
		is.Equal(ta.KnownOppRack, want)
	}
}
