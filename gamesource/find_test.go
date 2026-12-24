package gamesource

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/matryer/is"
)

// Woogles' lists: annotated games, recent or by their annotator (found by
// username, case aside); a player's games; a user's collections and a
// collection's games, with their metadata.
func TestWooglesLists(t *testing.T) {
	is := is.New(t)
	// The server answers requests at once (a collection's games are
	// fetched in parallel), so the requests it was asked are kept under a
	// lock.
	var mu sync.Mutex
	asked := map[string]map[string]any{}
	askedAt := func(path, key string) any {
		mu.Lock()
		defer mu.Unlock()
		return asked[path][key]
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		asked[r.URL.Path] = req
		mu.Unlock()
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
	is.Equal(askedAt("/omgwords_service.GameEventService/GetRecentAnnotatedGames", "offset"), float64(WooglesPerPage))

	by, err := WooglesAnnotated("annie", 1)
	is.NoErr(err)
	is.Equal(len(by), 1)
	is.Equal(askedAt("/omgwords_service.GameEventService/GetGamesForEditor", "user_id"), "u1")
	_, err = WooglesAnnotated("nobody", 1)
	is.True(err != nil)

	played, err := WooglesPlayed("annie", 1)
	is.NoErr(err)
	is.Equal(played, []Found{{Source: "woog:p1", Players: [2]string{"annie", "cy"}, Lexicon: "CSW24", When: 1796083200000, Note: "400–380"}})

	cs, err := WooglesCollections("ANNIE")
	is.NoErr(err)
	is.Equal(cs, []Collection{{ID: "c1", Title: "Club", By: "Annie", Games: 2, When: 1796169600000}})
	is.Equal(askedAt("/collections_service.CollectionsService/GetUserCollections", "user_uuid"), "u1")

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
