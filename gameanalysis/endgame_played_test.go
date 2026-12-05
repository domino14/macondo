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
		if len(v.Moves) > 0 && v.Moves[0].MoveDescription == strings.TrimSpace(ta.PlayedMove.ShortDescription()) {
			found = true
		}
	}
	is.True(found)
}

// analyzeEndgameTurn analyzes one turn of a CSW24 game on the engine.
func analyzeEndgameTurn(t *testing.T, gcg string, turn int) (*TurnAnalysis, error) {
	t.Helper()
	path := enginePath(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if _, err := os.Stat(filepath.Join(dataPath, "lexica", "gaddag", "CSW24.kwg")); err != nil {
		t.Skip("no CSW24 in the data path; set MACONDO_DATA_PATH")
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
	a := New(cfg, ac, "test")
	a.SetEngine(e)
	return a.AnalyzeSingleTurnFromHistory(context.Background(), h, turn)
}
