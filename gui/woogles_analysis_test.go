package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gamesource"
)

// A Woogles game loaded shows Woogles' analysis of it, when the store has
// none: most games have none, and a game without one, or Woogles not
// answering, is no analysis and no error.
func TestWooglesAnalysis(t *testing.T) {
	is := is.New(t)
	gcg, err := os.ReadFile("../gcgio/testdata/vs_frentz.gcg")
	is.NoErr(err)
	analyses := map[string]string{
		"done": `{"found": true, "result": {"analyzerVersion": "v1.0.5", "turns": [
			{"turnNumber": 1, "playerName": "cesar", "playedMove": "8D CRAAlED", "playedScore": 74, "optimalMove": "8D CRAAlED", "wasOptimal": true}]},
			"run_info": {"analyzed_by_username": "vol", "completed_at_ms": "1765000000000"}}`,
		"none": `{"found": false, "result_proto": "", "game_changed": false}`,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			GameID string `json:"gameId"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		switch {
		case strings.HasSuffix(r.URL.Path, "/GetGCG"):
			json.NewEncoder(w).Encode(map[string]string{"gcg": string(gcg)})
		case strings.HasSuffix(r.URL.Path, "/GetMetadata"):
			io.WriteString(w, `{"game_request": {"challenge_rule": "FIVE_POINT"}}`)
		case strings.HasSuffix(r.URL.Path, "/GetAnalysisResult"):
			if a, ok := analyses[req.GameID]; ok {
				io.WriteString(w, a)
				return
			}
			http.Error(w, "<html>down</html>", http.StatusBadGateway)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	old := gamesource.WooglesAPI()
	gamesource.SetWooglesAPI(srv.URL)
	defer gamesource.SetWooglesAPI(old)
	s := &GameService{cfg: config.DefaultConfig(), storeDir: t.TempDir()}

	_, err = s.Load("woog:done")
	is.NoErr(err)
	u, err := s.SavedAnalysis()
	is.NoErr(err)
	is.True(u != nil)
	is.True(u.Report.Woogles)
	is.Equal(u.Report.By, "vol")
	is.Equal(u.Report.When, int64(1765000000000))
	is.Equal(u.Report.Analyzer, "v1.0.5")
	is.Equal(u.Saved, "") // not kept in the Library
	is.Equal(len(u.Report.Turns), 1)
	is.Equal(u.Report.Turns[0].Played.Score, 74)

	for _, id := range []string{"none", "down"} {
		_, err = s.Load("woog:" + id)
		is.NoErr(err)
		u, err = s.SavedAnalysis()
		is.NoErr(err)
		is.True(u == nil)
	}
}
