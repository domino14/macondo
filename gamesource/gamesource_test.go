package gamesource

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

func TestWooglesID(t *testing.T) {
	is := is.New(t)
	for url, want := range map[string]string{
		"https://woogles.io/game/gxqK7xHQTC":            "gxqK7xHQTC",
		"https://woogles.io/game/gxqK7xHQTC/":           "gxqK7xHQTC",
		"https://www.woogles.io/game/gxqK7xHQTC?turn=3": "gxqK7xHQTC",
		"https://woogles.io/game/gxqK7xHQTC#comments":   "gxqK7xHQTC",
		"https://example.com/game/gxqK7xHQTC":           "",
		"woog:gxqK7xHQTC":                               "",
		// Annotated games, and links without the scheme.
		"https://woogles.io/anno/Mg9vSnGMGruBgKpY":     "Mg9vSnGMGruBgKpY",
		"https://woogles.io/anno/Mg9vSnGMGruBgKpY?t=3": "Mg9vSnGMGruBgKpY",
		"woogles.io/anno/Mg9vSnGMGruBgKpY/":            "Mg9vSnGMGruBgKpY",
		"www.woogles.io/game/gxqK7xHQTC":               "gxqK7xHQTC",
		" https://woogles.io/game/gxqK7xHQTC ":         "gxqK7xHQTC",
		"https://woogles.io/anno/":                     "",
		"https://woogles.io/annotate/x":                "",
		"https://woogles.io/game/a/b":                  "",
	} {
		is.Equal(WooglesID(url), want)
	}
}

// A GCG file becomes a game at its start, with its whole record.
func TestFileToGame(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	h, err := History(cfg, "../gcgio/testdata/vs_frentz.gcg")
	is.NoErr(err)
	is.True(h.Lexicon != "")
	is.True(len(h.Events) > 20)
	g, err := Game(cfg, h)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(g.Turn(), 0)
	is.Equal(g.Board().TilesPlayed(), 0)
	_, err = History(cfg, "no/such/file.gcg")
	is.True(err != nil)
}

// A refused request says why, in the site's words when it gives them.
func TestFailure(t *testing.T) {
	is := is.New(t)
	is.Equal(failure([]byte(`{"code":"invalid_argument","message":"please wait until the game is over to download GCG"}`)),
		"please wait until the game is over to download GCG")
	is.Equal(failure([]byte("game not found\n")), "game not found")
	is.Equal(failure([]byte("<html><body>Bad Request</body></html>")), "")
	is.Equal(failure(nil), "")
}

// An annotated game's page: its dictionary, and the players' names.
func TestParseCrossTablesPage(t *testing.T) {
	is := is.New(t)
	page := `<div class='infoblock'>
					<div style='float: right; padding-right: 5px;'>
				<a href="annoedit.php?u=32680">Edit Info</a> |
			</div>
				<!-- <div style='float: right; padding-right: 10px;'>Go to a <a href='annotated.php?random'>random tournament game</a></div> -->
			Alec Sjoholm <a href='anno.php?p=20978' class='showallanno'>(games)</a> vs. Cesar Del Solar <a href='anno.php?p=13509' class='showallanno'>(games)</a>							 | <a href='tourney.php?t=10791'>30th National Championship</a> (07/20/19) | Round 25
			<p>Dictionary: <b>NWL18</b></p>		</div>`
	info := ParseCrossTablesPage(page)
	is.Equal(info.Lexicon, "NWL18")
	is.Equal(info.Players, [2]string{"Alec Sjoholm", "Cesar Del Solar"})

	// No "Dictionary:" line: the one the page's form has selected.
	form := `<select name="dictionary" id="dictionary">
		<option value="">choose a dictionary</option>
		<option value="NWL23"
		       >NWL23</option>
		<option value="TWL06"
		    SELECTED       >TWL06</option>
	</select>`
	is.Equal(ParseCrossTablesPage(form).Lexicon, "TWL06")
	is.Equal(ParseCrossTablesPage("<html>an old game</html>").Lexicon, "")
}

func TestCrossTablesID(t *testing.T) {
	is := is.New(t)
	is.Equal(CrossTablesID("https://www.cross-tables.com/annotated.php?u=32680#0#"), "32680")
	is.Equal(CrossTablesID("http://cross-tables.com/annotated.php?u=5"), "5")
	is.Equal(CrossTablesID("cross-tables.com/annotated.php?x=1&u=77"), "77")
	is.Equal(CrossTablesID("https://www.cross-tables.com/results.php?p=1"), "")
	is.Equal(CrossTablesID("xt:32680"), "")
}

// A game's name in the analysis store.
func TestName(t *testing.T) {
	is := is.New(t)
	is.Equal(Name("woog:abc"), "woog:abc")
	is.Equal(Name("https://woogles.io/game/abc?turn=3"), "woog:abc")
	is.Equal(Name("xt:123"), "xt:123")
	is.Equal(Name("https://www.cross-tables.com/annotated.php?u=123#0"), "xt:123")
	is.Equal(Name("https://example.com/g.gcg"), "https://example.com/g.gcg")
	is.Equal(Name("/tmp/a.GCG"), "/tmp/a.GCG")
	wd, _ := os.Getwd()
	is.Equal(Name("a.gcg"), filepath.Join(wd, "a.gcg"))
	is.Equal(Name("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 A/B 0/0 0"), "")
	is.Equal(Name("pos.cgp"), "")
	is.Equal(Name(""), "")
}

// A Woogles game's record has its challenge rule, void too, which its GCG
// doesn't keep: Woogles gives it with the game's history. Where it
// doesn't, the record doesn't say.
func TestWooglesRule(t *testing.T) {
	is := is.New(t)
	gcg, err := os.ReadFile("../gcgio/testdata/vs_frentz.gcg")
	is.NoErr(err)
	meta := `{"game_request": {"challenge_rule": "FIVE_POINT", "lexicon": "NWL18"}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), `"gameId":"abc"`) {
			http.Error(w, `{"code": "not_found", "message": "no rows in result set"}`, http.StatusNotFound)
			return
		}
		switch {
		case strings.HasSuffix(r.URL.Path, "/GetGCG"):
			json.NewEncoder(w).Encode(map[string]string{"gcg": string(gcg)})
		case strings.HasSuffix(r.URL.Path, "/GetMetadata"):
			io.WriteString(w, meta)
		default:
			http.Error(w, `{"code": "invalid_argument", "message": "nope"}`, http.StatusBadRequest)
		}
	}))
	defer srv.Close()
	old := wooglesAPI
	wooglesAPI = srv.URL + "/"
	defer func() { wooglesAPI = old }()
	cfg := config.DefaultConfig()

	h, err := History(cfg, "woog:abc")
	is.NoErr(err)
	is.Equal(h.ChallengeRule, pb.ChallengeRule_FIVE_POINT)
	is.True(len(h.Events) > 20)

	meta = `{"game_request": {"lexicon": "NWL18"}}` // void, left out
	h, err = History(cfg, "https://woogles.io/game/abc")
	is.NoErr(err)
	is.Equal(h.ChallengeRule, pb.ChallengeRule_VOID)

	meta = `{"game_request": {"challenge_rule": "SEVENFOLD"}}`
	_, err = History(cfg, "woog:abc")
	is.True(strings.Contains(err.Error(), "unknown challenge rule SEVENFOLD"))

	_, err = Woogles(cfg, "nope")
	is.True(strings.Contains(err.Error(), "no rows in result set"))

	is.True(HasRule("woog:abc"))
	is.True(HasRule("https://woogles.io/anno/abc"))
	is.True(!HasRule("../gcgio/testdata/vs_frentz.gcg"))
	is.True(!HasRule("xt:123"))
}

// A GCG that doesn't name its lexicon, in German tiles: the default
// lexicon (English) can't read it; the German lexica can, and it loads as
// one of them.
func TestLexiconsFor(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	gcg := "#character-encoding UTF-8\n#player1 a A\n#player2 b B\n>a: ÄBDEIRT H8 ÄB +10 10\n"
	path := filepath.Join(t.TempDir(), "de.gcg")
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
	lexica := []string{"NWL23", "RD29", "CSW24", "RD28"}

	_, err := History(cfg, path)
	is.True(err != nil)
	is.Equal(LexiconsFor(cfg, path, lexica), []string{"RD29", "RD28"})
	h, err := HistoryAs(cfg, path, "RD28")
	is.NoErr(err)
	is.Equal(h.Lexicon, "RD28")
	is.Equal(h.Events[0].PlayedTiles, "ÄB")

	// One that names its lexicon is read with it: no other is offered.
	named := filepath.Join(t.TempDir(), "named.gcg")
	is.NoErr(os.WriteFile(named, []byte(strings.Replace(gcg, "#player1", "#lexicon RD29\n#player1", 1)), 0o600))
	is.Equal(len(LexiconsFor(cfg, named, lexica)), 0)
	h, err = HistoryAs(cfg, named, "CSW24")
	is.NoErr(err)
	is.Equal(h.Lexicon, "RD29")

	// Nor for a game from Woogles.
	is.Equal(len(LexiconsFor(cfg, "woog:abc", lexica)), 0)
}

// Woogles' analysis of a game: found, or none (never analyzed, edited
// since, an empty game) without an error; an error only when Woogles
// can't be read.
func TestFetchWooglesAnalysis(t *testing.T) {
	is := is.New(t)
	answers := map[string]string{
		"done": `{"found": true, "result": {"analyzerVersion": "v1.0.5", "turns": [{"turnNumber": 1, "playedMove": "8D WINDY", "someNewField": 1}]},
			"run_info": {"analyzed_by_username": "vol", "completed_at_ms": "1765000000000"}}`,
		"camel":   `{"found": true, "result": {"turns": [{"turnNumber": 1}]}, "runInfo": {"analyzedByUsername": "vol2", "completedAtMs": 5}}`,
		"none":    `{"found": false, "result_proto": "", "game_changed": false}`,
		"edited":  `{"found": true, "game_changed": true, "result": {"turns": [{"turnNumber": 1}]}}`,
		"edited2": `{"found": true, "gameChanged": true, "result": {"turns": [{"turnNumber": 1}]}}`,
		"empty":   `{"found": true, "result": {}}`,
		"garbled": `{"found": true, "result": {"turns": 7}}`,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		is.True(strings.HasSuffix(r.URL.Path, "/analysis_service.AnalysisService/GetAnalysisResult"))
		var req struct {
			GameID string `json:"gameId"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		a, ok := answers[req.GameID]
		if !ok {
			http.Error(w, `{"code": "unavailable", "message": "down"}`, http.StatusServiceUnavailable)
			return
		}
		io.WriteString(w, a)
	}))
	defer srv.Close()
	old := wooglesAPI
	wooglesAPI = srv.URL + "/"
	defer func() { wooglesAPI = old }()
	ctx := context.Background()

	a, err := FetchWooglesAnalysis(ctx, "done")
	is.NoErr(err)
	is.Equal(a.By, "vol")
	is.Equal(a.When.UnixMilli(), int64(1765000000000))
	is.Equal(a.Result.AnalyzerVersion, "v1.0.5")
	is.Equal(a.Result.Turns[0].PlayedMove, "8D WINDY")

	a, err = FetchWooglesAnalysis(ctx, "camel")
	is.NoErr(err)
	is.Equal(a.By, "vol2")
	is.Equal(a.When.UnixMilli(), int64(5))

	for _, id := range []string{"none", "edited", "edited2", "empty"} {
		a, err := FetchWooglesAnalysis(ctx, id)
		is.NoErr(err)
		is.True(a == nil)
	}
	_, err = FetchWooglesAnalysis(ctx, "garbled")
	is.True(err != nil)
	_, err = FetchWooglesAnalysis(ctx, "down")
	is.True(strings.Contains(err.Error(), "down"))
}
