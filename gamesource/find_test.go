package gamesource

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A page of cross-tables' annotated games, as annolistself.php writes one
// (two rows, the second with a video), and its links to other pages: the
// last one's offset starts a game sooner than its page.
const crossTablesListPage = `<html><body>
<a href='annolistself.php?player=ann&offset=101'>2</a> <a href='annolistself.php?player=ann&offset=1300'>Last</a>
<table id="xtdatatable" class='xtdatatable'> <tbody>
<tr class='headerrow' id='headerrow'> <td class='tdc nobr'>View</td> <td class='tdc nobr'></td> <td class='tdc nobr'>Lexicon</td> <td class='nobr'>Players</td> <td width='70%'>Bingos</td> </tr><tr class='row1' id='row1'><td class='tdc nobr'><a href='annotated.php?u=62113'>View</a></td><td class='tdc nobr'></td><td class='tdc nobr'>NWL23</a></td><td class='nobr'><a href='results.php?p=11'>Ann O&#039;Hara</a> vs. <a href='results.php?p=12'>Bob Day</a></td> <td> <div style="margin-bottom:5px;"> <div class="smallfont"><input type="button" value="Show Bingos"> </div> <div class="alt2" style="margin: 0px; display: inline;"> <div style="display: none;"> LIMBIER,
 CURITEs </div> </div> </div> </td> </tr><tr class='row0' id='row2'><td class='tdc nobr'><a href='annotated.php?u=61723'>View</a></td><td class='tdc nobr'><a href='annotated.php?u=61723'> <img style='vertical-align: middle; height: 16px;' src='i/youtube.png'></a></td><td class='tdc nobr'>CSW24</a></td><td class='nobr'><a href='results.php?p=13'>Cy Ng</a> vs. <a href='results.php?p=11'>Ann O&#039;Hara</a></td> <td> </td> </tr>
</tbody></table></body></html>`

func TestParseCrossTablesList(t *testing.T) {
	is := is.New(t)
	l := ParseCrossTablesList(crossTablesListPage)
	is.Equal(len(l.Games), 2)
	is.Equal(l.Games[0], Found{Source: "xt:62113", Players: [2]string{"Ann O'Hara", "Bob Day"}, Lexicon: "NWL23", Note: "LIMBIER, CURITEs"})
	is.Equal(l.Games[1], Found{Source: "xt:61723", Players: [2]string{"Cy Ng", "Ann O'Hara"}, Lexicon: "CSW24", Video: true})
	is.Equal(l.Pages, 14) // the last link's offset, 1300, is in the 14th page (1301 on)
	is.Equal(len(ParseCrossTablesList("<html>no games</html>").Games), 0)
	is.Equal(ParseCrossTablesList("<html>no games</html>").Pages, 1)
}

// The page asked for: its player, lexicon and offset.
func TestCrossTablesGames(t *testing.T) {
	is := is.New(t)
	var asked string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked = r.URL.RequestURI()
		io.WriteString(w, crossTablesListPage)
	}))
	defer srv.Close()
	old := crossTablesSite
	crossTablesSite = srv.URL + "/"
	defer func() { crossTablesSite = old }()
	l, err := CrossTablesGames(" ann ", "CSW24", 3)
	is.NoErr(err)
	is.Equal(asked, "/annolistself.php?annodictionary=CSW24&offset=201&player=ann")
	is.Equal(l.Page, 3)
	is.Equal(l.Pages, 14)
	_, err = CrossTablesGames("", "", 0)
	is.NoErr(err)
	is.Equal(asked, "/annolistself.php?annodictionary=any&offset=1")
}

// Woogles' lists: annotated games, recent or by their annotator (found by
// username, case aside); a player's games; a user's collections and a
// collection's games, with their metadata.
func TestWooglesLists(t *testing.T) {
	is := is.New(t)
	asked := map[string]map[string]any{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		asked[r.URL.Path] = req
		switch r.URL.Path {
		case "/user_service.AutocompleteService/GetCompletion":
			io.WriteString(w, `{"users":[{"uuid":"u1","username":"Annie"},{"uuid":"u2","username":"Annie2"}]}`)
		case "/omgwords_service.GameEventService/GetRecentAnnotatedGames", "/omgwords_service.GameEventService/GetGamesForEditor":
			io.WriteString(w, `{"games":[{"game_id":"g1","private":true,"players_info":[{"nickname":"Ann","full_name":"Ann A"},{"nickname":"Bob"}],
				"lexicon":"NWL23","created_at":"2026-12-12T21:19:54.563560Z","creator_username":"annie"}]}`)
		case "/game_service.GameMetadataService/GetRecentGames":
			io.WriteString(w, `{"game_info":[{"game_id":"p1","players":[{"nickname":"annie"},{"nickname":"cy"}],"scores":[400,380],
				"created_at":"2026-12-01T00:00:00Z","game_request":{"lexicon":"CSW24"}}]}`)
		case "/collections_service.CollectionsService/GetUserCollections":
			io.WriteString(w, `{"collections":[{"uuid":"c1","title":"Club","creator_username":"Annie","game_count":2,"updated_at":"2026-12-02T00:00:00Z"}]}`)
		case "/collections_service.CollectionsService/GetCollection":
			io.WriteString(w, `{"collection":{"uuid":"c1","games":[{"game_id":"p1","chapter_title":"Round 1"},{"game_id":"gone"}]}}`)
		case "/game_service.GameMetadataService/GetMetadata":
			if req["gameId"] == "gone" {
				http.Error(w, "not found", http.StatusNotFound)
				return
			}
			io.WriteString(w, `{"game_id":"p1","players":[{"nickname":"annie"},{"nickname":"cy"}],"scores":[400,380],"game_request":{"lexicon":"CSW24"}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	old := wooglesAPI
	wooglesAPI = srv.URL + "/"
	defer func() { wooglesAPI = old }()

	recent, err := WooglesAnnotated("", 2)
	is.NoErr(err)
	is.Equal(recent, []Found{{Source: "woog:g1", Players: [2]string{"Ann", "Bob"}, Lexicon: "NWL23", When: 1797110394563, By: "annie"}})
	is.Equal(asked["/omgwords_service.GameEventService/GetRecentAnnotatedGames"]["offset"], float64(WooglesPerPage))

	by, err := WooglesAnnotated("annie", 1)
	is.NoErr(err)
	is.Equal(len(by), 1)
	is.Equal(asked["/omgwords_service.GameEventService/GetGamesForEditor"]["user_id"], "u1")
	_, err = WooglesAnnotated("nobody", 1)
	is.True(err != nil)

	played, err := WooglesPlayed("annie", 1)
	is.NoErr(err)
	is.Equal(played, []Found{{Source: "woog:p1", Players: [2]string{"annie", "cy"}, Lexicon: "CSW24", When: 1796083200000, Note: "400–380"}})

	cs, err := WooglesCollections("ANNIE")
	is.NoErr(err)
	is.Equal(cs, []Collection{{ID: "c1", Title: "Club", By: "Annie", Games: 2, When: 1796169600000}})
	is.Equal(asked["/collections_service.CollectionsService/GetUserCollections"]["user_uuid"], "u1")

	games, err := WooglesCollection("c1")
	is.NoErr(err)
	is.Equal(games, []Found{
		{Source: "woog:p1", Players: [2]string{"annie", "cy"}, Lexicon: "CSW24", Note: "Round 1"},
		{Source: "woog:gone"}, // its metadata not read: the game alone
	})

	users, err := WooglesUsers("ann")
	is.NoErr(err)
	is.Equal(users, []string{"Annie", "Annie2"})
}

// A cross-tables game is read in its page's dictionary, its GCG naming
// none: whatever the default lexicon, here a German one, whose tiles an
// English game's don't fit.
func TestCrossTablesReadsAsPage(t *testing.T) {
	is := is.New(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/annotated.php":
			io.WriteString(w, `Ann Ash <a href='anno.php?p=1' class='showallanno'>(games)</a> vs. Bo Day <a href='anno.php?p=2' class='showallanno'>(games)</a>
				<p>Dictionary: <b>NWL23</b></p>`)
		case "/annotated/selfgcg/123/anno12345.gcg":
			io.WriteString(w, "#player1 ann Ann\n#player2 bo Bo\n>ann: QUIXOTE 8D QUIXOTE +130 130\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	old := crossTablesSite
	crossTablesSite = srv.URL + "/"
	defer func() { crossTablesSite = old }()

	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDefaultLexicon, "RD29") // this run only
	h, err := CrossTables(cfg, "12345")
	if err != nil && strings.Contains(err.Error(), "lexicon") {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(err)
	is.Equal(h.Lexicon, "NWL23")
	is.Equal(h.Players[0].RealName, "Ann Ash")
	is.Equal(len(h.Events), 1)
}

// Through Woogles (the analysis board's way to cross-tables): a game and a
// list, read from Woogles' CrossTablesService, not from the site.
func TestCrossTablesThroughWoogles(t *testing.T) {
	is := is.New(t)
	var asked []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		asked = append(asked, r.URL.Path+" "+string(b))
		switch r.URL.Path {
		case "/api/crosstables_service.CrossTablesService/GetAnnotatedGame":
			io.WriteString(w, `{"id":12345,"gcg":"#player1 ann Ann\n#player2 bo Bo\n>ann: QUIXOTE 8D QUIXOTE +130 130\n","lexicon":"NWL23","player_names":["Ann Ash","Bo Day"]}`)
		case "/api/crosstables_service.CrossTablesService/ListAnnotatedGames":
			io.WriteString(w, `{"games":[{"id":62113,"lexicon":"NWL23","player_names":["Ann O'Hara","Bob Day"],"bingos":"LIMBIER, CURITEs"},{"id":61723,"lexicon":"CSW24","player_names":["Cy Ng","Ann O'Hara"],"video":true}],"page":3,"pages":14}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	oldSite := crossTablesSite
	crossTablesSite = "http://cross-tables.invalid/" // never read
	SetCrossTablesAPI(srv.URL + "/api")
	defer func() { crossTablesSite = oldSite; SetCrossTablesAPI("") }()

	l, err := CrossTablesGames(" ann ", "CSW24", 3)
	is.NoErr(err)
	is.Equal(asked[0], `/api/crosstables_service.CrossTablesService/ListAnnotatedGames {"lexicon":"CSW24","page":3,"player":"ann"}`)
	is.Equal(l.Games[0], Found{Source: "xt:62113", Players: [2]string{"Ann O'Hara", "Bob Day"}, Lexicon: "NWL23", Note: "LIMBIER, CURITEs"})
	is.Equal(l.Games[1].Video, true)
	is.Equal(l.Page, 3)
	is.Equal(l.Pages, 14)

	cfg := config.DefaultConfig()
	h, err := CrossTables(cfg, "12345")
	if err != nil && strings.Contains(err.Error(), "lexicon") {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(err)
	is.Equal(asked[1], `/api/crosstables_service.CrossTablesService/GetAnnotatedGame {"id":12345}`)
	is.Equal(h.Lexicon, "NWL23")
	is.Equal(h.Players[0].RealName, "Ann Ash")
	is.Equal(len(h.Events), 1)
}
