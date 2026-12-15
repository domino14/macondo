package gamesource

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A fake cross-tables: its API (recentanno.php, players.php, annotated.php)
// and its GCGs, the requests it was asked kept.
func fakeCrossTables(t *testing.T) *[]string {
	t.Helper()
	var asked []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked = append(asked, r.URL.RequestURI())
		switch r.URL.Path {
		case "/api/recentanno.php":
			io.WriteString(w, `{"anno": [
				{"id": "62113", "player1name": "Ann O'Hara", "player1id": "11", "player2name": "Bob Day", "player2id": "12", "bingos": "LIMBIER, CURITEs",
				 "lexicon": "NWL23", "videourl": "", "tourneyid": "1", "tourneyname": "Albany, NY", "tourneyround": "6", "tourneydate": "2025-12-30"},
				{"id": "61723", "player1name": "Cy Ng", "player1id": "13", "player2name": "Ann O'Hara", "player2id": "11", "bingos": "",
				 "lexicon": "CSW24", "videourl": "https://youtu.be/x", "tourneyname": "", "tourneyround": "0", "tourneydate": "0000-00-00"}],
				"overallcount": "1271"}`)
		case "/api/players.php":
			io.WriteString(w, `{"players": [{"playerid": "1587", "name": "Roy Kamen", "w": "1647"}, {"playerid": "2627", "name": "Roy Peshkin"}], "overallcount": "7"}`)
		case "/api/annotated.php":
			if r.URL.Query().Get("annotatedid") != "12345" {
				io.WriteString(w, `{"error": "error: no annotated game with id=1"}`)
				return
			}
			io.WriteString(w, `{"source": "x", "lexicon": "nwl23", "player1name": "Ann Ash", "player2name": "Bo Day", "gamehistory": "CisaB0FC"}`)
		case "/annotated/selfgcg/123/anno12345.gcg", "/annotated/selfgcg/0/anno7.gcg":
			io.WriteString(w, "#player1 ann Ann\n#player2 bo Bo\n>ann: QUIXOTE 8D QUIXOTE +130 130\n")
		default:
			http.NotFound(w, r)
		}
	}))
	oldSite, oldAPI := crossTablesSite, crossTablesAPISite
	crossTablesSite, crossTablesAPISite = srv.URL+"/", srv.URL+"/api/"
	t.Cleanup(func() {
		srv.Close()
		crossTablesSite, crossTablesAPISite = oldSite, oldAPI
	})
	return &asked
}

// A page of annotated games: what it asks for (the players by ID or else
// by part of a name, the words, the lexicon, the page's offset) and what
// it reads of each game.
func TestCrossTablesGames(t *testing.T) {
	is := is.New(t)
	asked := fakeCrossTables(t)

	l, err := CrossTablesGames(CrossTablesQuery{Players: [2]string{" Del Solar ", "Kamen"}, PlayerIDs: [2]int{0, 1587},
		Words: " colonial,  weapons ", Lexicon: "CSW24", Page: 3})
	is.NoErr(err)
	is.Equal((*asked)[0], "/api/recentanno.php?lexicon=CSW24&maxcount=100&offset=200&playerid2=1587&playernamefragment=Del+Solar&words=colonial+weapons")
	is.Equal(l.Page, 3)
	is.Equal(l.Pages, 13) // 1,271 games, 100 a page
	is.Equal(len(l.Games), 2)
	is.Equal(l.Games[0], Found{Source: "xt:62113", Players: [2]string{"Ann O'Hara", "Bob Day"}, Lexicon: "NWL23", Note: "LIMBIER, CURITEs",
		Event: "Albany, NY, round 6", When: time.Date(2025, 12, 30, 12, 0, 0, 0, time.UTC).UnixMilli()})
	is.Equal(l.Games[1], Found{Source: "xt:61723", Players: [2]string{"Cy Ng", "Ann O'Hara"}, Lexicon: "CSW24", Video: true})

	_, err = CrossTablesGames(CrossTablesQuery{})
	is.NoErr(err)
	is.Equal((*asked)[1], "/api/recentanno.php?maxcount=100&offset=0")
}

// Players found by name, as cross-tables' own search finds them.
func TestCrossTablesPlayers(t *testing.T) {
	is := is.New(t)
	asked := fakeCrossTables(t)
	ps, err := CrossTablesPlayers("  roy   k ", 10)
	is.NoErr(err)
	is.Equal((*asked)[0], "/api/players.php?maxcount=10&search=roy+k")
	is.Equal(ps, []CrossTablesPlayer{{ID: 1587, Name: "Roy Kamen"}, {ID: 2627, Name: "Roy Peshkin"}})
	ps, err = CrossTablesPlayers(" ", 10)
	is.NoErr(err)
	is.Equal(len(ps), 0)
	is.Equal(len(*asked), 1) // a blank name asks nothing
}

// A game is read in the dictionary the API says it's played in, its GCG
// naming none: whatever the default lexicon, here a German one, whose
// tiles an English game's don't fit; its players by their names. A game
// the API doesn't know goes by its GCG.
func TestCrossTablesReadsAsAPISays(t *testing.T) {
	is := is.New(t)
	fakeCrossTables(t)
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDefaultLexicon, "RD29") // this run only
	h, err := CrossTables(cfg, "12345")
	if err != nil && strings.Contains(err.Error(), "lexicon") {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(err)
	is.Equal(h.Lexicon, "NWL23")
	is.Equal(h.Players[0].RealName, "Ann Ash")
	is.Equal(h.Players[1].RealName, "Bo Day")
	is.Equal(len(h.Events), 1)

	cfg.Set(config.ConfigDefaultLexicon, "NWL23")
	h, err = CrossTables(cfg, "7")
	is.NoErr(err)
	is.Equal(h.Players[0].RealName, "Ann")
}

// Through Woogles (the analysis board's way to cross-tables' GCGs): the
// GCG from Woogles' CrossTablesService, not from the site; the lexicon and
// names from cross-tables' API, or Woogles' where the API can't say.
func TestCrossTablesThroughWoogles(t *testing.T) {
	is := is.New(t)
	fakeCrossTables(t)
	var asked []string
	woogles := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		asked = append(asked, r.URL.Path+" "+string(b))
		io.WriteString(w, `{"gcg":"#player1 ann Ann\n#player2 bo Bo\n>ann: QUIXOTE 8D QUIXOTE +130 130\n","lexicon":"CSW24","player_names":["Woog Ann","Woog Bo"]}`)
	}))
	defer woogles.Close()
	crossTablesSite = "http://cross-tables.invalid/" // never read
	SetCrossTablesAPI(woogles.URL + "/api")
	defer SetCrossTablesAPI("")

	cfg := config.DefaultConfig()
	h, err := CrossTables(cfg, "12345")
	if err != nil && strings.Contains(err.Error(), "lexicon") {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(err)
	is.Equal(asked[0], `/api/crosstables_service.CrossTablesService/GetAnnotatedGame {"id":12345}`)
	is.Equal(h.Lexicon, "NWL23") // the API's
	is.Equal(h.Players[0].RealName, "Ann Ash")

	h, err = CrossTables(cfg, "7") // the API doesn't know it
	is.NoErr(err)
	is.Equal(h.Lexicon, "CSW24")
	is.Equal(h.Players[0].RealName, "Woog Ann")
}
