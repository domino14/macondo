package gamesource

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Finding games to load or analyze: lists of cross-tables' annotated games
// (by player and lexicon) and of Woogles' games (annotated ones, recent or
// by their annotator; a player's games; a user's collections), each game
// given as a source to load (xt:<id>, woog:<id>).

// Found is a game in a list: its source, its players, its lexicon, when it
// was made (unix ms, 0 where the list doesn't say), who annotated it, and
// a note: the bingos (cross-tables), the result (a played Woogles game), a
// chapter's title (a collection).
type Found struct {
	Source  string    `json:"source"`
	Players [2]string `json:"players"`
	Lexicon string    `json:"lexicon"`
	When    int64     `json:"when"`
	By      string    `json:"by"`
	Note    string    `json:"note"`
	Video   bool      `json:"video"`
}

// crossTablesSite is cross-tables' address (a test's server, in tests).
var crossTablesSite = "https://www.cross-tables.com/"

// CrossTablesPerPage is how many games a page of cross-tables' annotated
// games lists.
const CrossTablesPerPage = 100

// CrossTablesList is a page of cross-tables' annotated games, newest
// first: those of a player (part of a name, either player's), in a lexicon
// ("" any), the page counted from 1. Pages: how many there are.
type CrossTablesList struct {
	Games []Found `json:"games"`
	Page  int     `json:"page"`
	Pages int     `json:"pages"`
}

// CrossTablesGames lists a page of cross-tables' annotated games.
func CrossTablesGames(player, lexicon string, page int) (*CrossTablesList, error) {
	page = max(page, 1)
	if crossTablesAPI != "" {
		return crossTablesGamesThroughAPI(player, lexicon, page)
	}
	q := url.Values{}
	q.Set("annodictionary", "any")
	if lexicon = strings.TrimSpace(lexicon); lexicon != "" {
		q.Set("annodictionary", lexicon)
	}
	if player = strings.TrimSpace(player); player != "" {
		q.Set("player", player)
	}
	q.Set("offset", strconv.Itoa((page-1)*CrossTablesPerPage+1))
	req, err := http.NewRequest("GET", crossTablesSite+"annolistself.php?"+q.Encode(), nil)
	if err != nil {
		return nil, err
	}
	body, err := fetch(req)
	if err != nil {
		return nil, fmt.Errorf("cross-tables' annotated games: %w", err)
	}
	l := ParseCrossTablesList(string(body))
	l.Page = page
	l.Pages = max(l.Pages, page)
	if len(l.Games) == 0 {
		l.Pages = min(l.Pages, page)
	}
	return l, nil
}

// crossTablesGamesThroughAPI is CrossTablesGames through Woogles
// (SetCrossTablesAPI).
func crossTablesGamesThroughAPI(player, lexicon string, page int) (*CrossTablesList, error) {
	var r struct {
		Games []struct {
			ID          int      `json:"id"`
			Lexicon     string   `json:"lexicon"`
			PlayerNames []string `json:"player_names"`
			Bingos      string   `json:"bingos"`
			Video       bool     `json:"video"`
		} `json:"games"`
		Page  int `json:"page"`
		Pages int `json:"pages"`
	}
	q := map[string]any{"player": strings.TrimSpace(player), "lexicon": strings.TrimSpace(lexicon), "page": page}
	if err := apiPost(crossTablesAPI, "crosstables_service.CrossTablesService/ListAnnotatedGames", q, &r); err != nil {
		return nil, fmt.Errorf("cross-tables' annotated games: %w", err)
	}
	l := &CrossTablesList{Games: []Found{}, Page: max(r.Page, page), Pages: max(r.Pages, 1)}
	for _, g := range r.Games {
		f := Found{Source: "xt:" + strconv.Itoa(g.ID), Lexicon: g.Lexicon, Note: g.Bingos, Video: g.Video}
		copy(f.Players[:], g.PlayerNames)
		l.Games = append(l.Games, f)
	}
	return l, nil
}

var (
	crossTablesRowRe    = regexp.MustCompile(`(?s)<tr class='row\d' id='row\d+'>(.*?)</tr>`)
	crossTablesGameRe   = regexp.MustCompile(`annotated\.php\?u=(\d+)'>View</a>`)
	crossTablesLexRe    = regexp.MustCompile(`View</a></td><td class='tdc nobr'>.*?</td><td class='tdc nobr'>\s*([A-Za-z0-9_]*)`)
	crossTablesNameRe   = regexp.MustCompile(`results\.php\?p=\d+'>([^<]*)</a>`)
	crossTablesBingosRe = regexp.MustCompile(`(?s)<div style="display: none;">(.*?)</div>`)
	crossTablesOffsetRe = regexp.MustCompile(`annolistself\.php\?[^'"]*offset=(\d+)`)
)

// ParseCrossTablesList reads a page of cross-tables' annotated games
// (annolistself.php): each row's game, lexicon, players, bingos and
// whether it has a video; and, from the links to the other pages, how many
// pages there are. A page starts at an offset counted from 1 (1, 101,
// 201...), but the link to the last page may start a game sooner, so a
// link's offset counts the page it falls in, rounded up.
func ParseCrossTablesList(page string) *CrossTablesList {
	l := &CrossTablesList{Games: []Found{}, Pages: 1}
	for _, row := range crossTablesRowRe.FindAllStringSubmatch(page, -1) {
		r := row[1]
		m := crossTablesGameRe.FindStringSubmatch(r)
		if m == nil {
			continue
		}
		f := Found{Source: "xt:" + m[1], Video: strings.Contains(r, "youtube.png")}
		if m := crossTablesLexRe.FindStringSubmatch(r); m != nil {
			f.Lexicon = m[1]
		}
		for i, n := range crossTablesNameRe.FindAllStringSubmatch(r, 2) {
			f.Players[i] = strings.TrimSpace(html.UnescapeString(n[1]))
		}
		if m := crossTablesBingosRe.FindStringSubmatch(r); m != nil {
			f.Note = strings.Join(strings.Fields(html.UnescapeString(m[1])), " ")
		}
		l.Games = append(l.Games, f)
	}
	for _, m := range crossTablesOffsetRe.FindAllStringSubmatch(page, -1) {
		if o, err := strconv.Atoi(m[1]); err == nil && o > 0 {
			l.Pages = max(l.Pages, (o-1+CrossTablesPerPage-1)/CrossTablesPerPage+1)
		}
	}
	return l
}

// WooglesPerPage is how many games a page of a Woogles list holds: the
// most Woogles gives annotated games in one call.
const WooglesPerPage = 50

// WooglesMe is the username of whoever is logged in to Woogles, where the
// requests carry their session (the analysis board, on Woogles' own site);
// "" for no one. Woogles' socket token says whom it's for, as Woogles' own
// pages read it.
func WooglesMe() (string, error) {
	var r struct {
		Token string `json:"token"`
	}
	if err := wooglesPost("user_service.AuthenticationService/GetSocketToken", struct{}{}, &r); err != nil {
		return "", err
	}
	parts := strings.Split(r.Token, ".")
	if len(parts) != 3 {
		return "", errors.New("Woogles' token isn't one")
	}
	b, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return "", err
	}
	var c struct {
		Username string `json:"unn"`
		Authed   bool   `json:"a"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return "", err
	}
	if !c.Authed {
		return "", nil
	}
	return c.Username, nil
}

// wooglesPost calls a method of Woogles' API (service.Service/Method) with
// a request, and reads its answer into out.
func wooglesPost(method string, request, out any) error {
	return apiPost(wooglesAPI, method, request, out)
}

// apiPost calls a method of a Connect API at api with a request, in JSON,
// and reads its answer into out.
func apiPost(api, method string, request, out any) error {
	b, err := json.Marshal(request)
	if err != nil {
		return err
	}
	req, err := http.NewRequest("POST", api+method, strings.NewReader(string(b)))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	body, err := fetch(req)
	if err != nil {
		return err
	}
	return json.Unmarshal(body, out)
}

type wooglesPlayer struct {
	Nickname string `json:"nickname"`
	FullName string `json:"full_name"`
}

func playerNames(ps []wooglesPlayer) [2]string {
	var out [2]string
	for i, p := range ps[:min(2, len(ps))] {
		out[i] = p.Nickname
	}
	return out
}

func unixMilli(ts string) int64 {
	t, err := time.Parse(time.RFC3339Nano, ts)
	if err != nil {
		return 0
	}
	return t.UnixMilli()
}

// WooglesUsers are the Woogles usernames that start with a prefix, case
// aside, first in byte order.
func WooglesUsers(prefix string) ([]string, error) {
	users, err := wooglesUsersByPrefix(prefix)
	if err != nil {
		return nil, err
	}
	out := make([]string, 0, len(users))
	for _, u := range users {
		out = append(out, u.Username)
	}
	return out, nil
}

type wooglesUser struct {
	UUID     string `json:"uuid"`
	Username string `json:"username"`
}

func wooglesUsersByPrefix(prefix string) ([]wooglesUser, error) {
	prefix = strings.TrimSpace(prefix)
	if prefix == "" {
		return nil, nil
	}
	var resp struct {
		Users []wooglesUser `json:"users"`
	}
	if err := wooglesPost("user_service.AutocompleteService/GetCompletion", map[string]string{"prefix": prefix}, &resp); err != nil {
		return nil, fmt.Errorf("Woogles' users: %w", err)
	}
	return resp.Users, nil
}

// wooglesUserID is a Woogles user's ID, by their username, case aside.
func wooglesUserID(username string) (string, error) {
	users, err := wooglesUsersByPrefix(username)
	if err != nil {
		return "", err
	}
	for _, u := range users {
		if strings.EqualFold(u.Username, strings.TrimSpace(username)) {
			return u.UUID, nil
		}
	}
	return "", fmt.Errorf("no Woogles user %s", strings.TrimSpace(username))
}

// WooglesAnnotated is a page of Woogles' annotated games (the finished
// ones), newest first: all of them, or those a user annotated (by their
// username). The page is counted from 1.
func WooglesAnnotated(annotator string, page int) ([]Found, error) {
	offset := (max(page, 1) - 1) * WooglesPerPage
	var resp struct {
		Games []struct {
			GameID          string          `json:"game_id"`
			Players         []wooglesPlayer `json:"players_info"`
			Lexicon         string          `json:"lexicon"`
			CreatedAt       string          `json:"created_at"`
			CreatorUsername string          `json:"creator_username"`
		} `json:"games"`
	}
	var err error
	if strings.TrimSpace(annotator) == "" {
		err = wooglesPost("omgwords_service.GameEventService/GetRecentAnnotatedGames",
			map[string]any{"limit": WooglesPerPage, "offset": offset}, &resp)
	} else {
		var id string
		if id, err = wooglesUserID(annotator); err != nil {
			return nil, err
		}
		err = wooglesPost("omgwords_service.GameEventService/GetGamesForEditor",
			map[string]any{"user_id": id, "limit": WooglesPerPage, "offset": offset}, &resp)
	}
	if err != nil {
		return nil, fmt.Errorf("Woogles' annotated games: %w", err)
	}
	out := make([]Found, 0, len(resp.Games))
	for _, g := range resp.Games {
		by := g.CreatorUsername
		if strings.TrimSpace(annotator) != "" {
			by = strings.TrimSpace(annotator) // the list doesn't say: it's theirs
		}
		out = append(out, Found{Source: "woog:" + g.GameID, Players: playerNames(g.Players), Lexicon: g.Lexicon,
			When: unixMilli(g.CreatedAt), By: by})
	}
	return out, nil
}

// wooglesGame is a game as Woogles' GetMetadata and GetRecentGames give
// it.
type wooglesGame struct {
	GameID      string          `json:"game_id"`
	Players     []wooglesPlayer `json:"players"`
	Scores      []int           `json:"scores"`
	Winner      int             `json:"winner"`
	CreatedAt   string          `json:"created_at"`
	GameRequest struct {
		Lexicon string `json:"lexicon"`
	} `json:"game_request"`
}

func (g wooglesGame) found() Found {
	f := Found{Source: "woog:" + g.GameID, Players: playerNames(g.Players), Lexicon: g.GameRequest.Lexicon,
		When: unixMilli(g.CreatedAt)}
	if len(g.Scores) == 2 {
		f.Note = fmt.Sprintf("%d–%d", g.Scores[0], g.Scores[1])
	}
	return f
}

// WooglesPlayed is a page of a Woogles user's games, newest first, the
// page counted from 1.
func WooglesPlayed(username string, page int) ([]Found, error) {
	username = strings.TrimSpace(username)
	if username == "" {
		return nil, errors.New("name the player")
	}
	var resp struct {
		Games []wooglesGame `json:"game_info"`
	}
	if err := wooglesPost("game_service.GameMetadataService/GetRecentGames",
		map[string]any{"username": username, "num_games": WooglesPerPage, "offset": (max(page, 1) - 1) * WooglesPerPage}, &resp); err != nil {
		return nil, fmt.Errorf("%s's Woogles games: %w", username, err)
	}
	out := make([]Found, 0, len(resp.Games))
	for _, g := range resp.Games {
		out = append(out, g.found())
	}
	return out, nil
}

// Collection is a Woogles collection of games: its ID, title, description,
// who made it, how many games it has and when it last changed (unix ms).
type Collection struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Description string `json:"description"`
	By          string `json:"by"`
	Games       int    `json:"games"`
	When        int64  `json:"when"`
}

type wooglesCollection struct {
	UUID            string `json:"uuid"`
	Title           string `json:"title"`
	Description     string `json:"description"`
	CreatorUsername string `json:"creator_username"`
	UpdatedAt       string `json:"updated_at"`
	GameCount       int    `json:"game_count"`
	Games           []struct {
		GameID       string `json:"game_id"`
		ChapterTitle string `json:"chapter_title"`
	} `json:"games"`
}

// WooglesCollections are a Woogles user's collections, the last changed
// first.
func WooglesCollections(username string) ([]Collection, error) {
	id, err := wooglesUserID(username)
	if err != nil {
		return nil, err
	}
	var out []Collection
	// 50 a page, the most Woogles gives.
	for offset := 0; ; offset += 50 {
		var resp struct {
			Collections []wooglesCollection `json:"collections"`
		}
		if err := wooglesPost("collections_service.CollectionsService/GetUserCollections",
			map[string]any{"user_uuid": id, "limit": 50, "offset": offset}, &resp); err != nil {
			return nil, fmt.Errorf("%s's collections: %w", strings.TrimSpace(username), err)
		}
		for _, c := range resp.Collections {
			out = append(out, Collection{ID: c.UUID, Title: c.Title, Description: c.Description, By: c.CreatorUsername,
				Games: c.GameCount, When: unixMilli(c.UpdatedAt)})
		}
		if len(resp.Collections) < 50 || offset >= 1000 {
			return out, nil
		}
	}
}

// WooglesCollection are a Woogles collection's games, in its order, each
// with its chapter's title and, as Woogles' metadata of the game has
// them, its players, lexicon and date.
func WooglesCollection(id string) ([]Found, error) {
	var resp struct {
		Collection wooglesCollection `json:"collection"`
	}
	if err := wooglesPost("collections_service.CollectionsService/GetCollection",
		map[string]string{"collection_uuid": id}, &resp); err != nil {
		return nil, fmt.Errorf("the collection: %w", err)
	}
	games := resp.Collection.Games
	out := make([]Found, len(games))
	done := make(chan struct{})
	sem := make(chan struct{}, 4) // a few at once
	for i, g := range games {
		go func() {
			defer func() { done <- struct{}{} }()
			sem <- struct{}{}
			defer func() { <-sem }()
			f := Found{Source: "woog:" + g.GameID}
			var m wooglesGame
			if b, err := wooglesCall("GetMetadata", g.GameID); err == nil && json.Unmarshal(b, &m) == nil {
				f = m.found()
				f.Source = "woog:" + g.GameID
			}
			if g.ChapterTitle != "" {
				f.Note = g.ChapterTitle
			}
			out[i] = f
		}()
	}
	for range games {
		<-done
	}
	return out, nil
}
