package gamesource

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// cross-tables: its annotated games, listed and read, and its players, by
// name, through its JSON API (https://api.cross-tables.com/, which any
// site's pages may read). The API's page says what recentanno.php and
// players.php take; the filters of the list (an offset, a lexicon, words
// played, players) and annotated.php are those cross-tables' own pages
// use. A game's GCG is a file on the site, which other sites' pages can't
// read: the analysis board reads it through Woogles (SetCrossTablesAPI).

// crossTablesSite is cross-tables' address, where its games' GCGs are,
// and crossTablesAPISite its API's (tests' servers, in tests).
var (
	crossTablesSite    = "https://www.cross-tables.com/"
	crossTablesAPISite = "https://api.cross-tables.com/"
)

// CrossTablesPerPage is how many games a page of cross-tables' annotated
// games lists (the API gives at most 200 at a time).
const CrossTablesPerPage = 100

// CrossTablesQuery is a list of cross-tables' annotated games to find,
// newest first: those of up to two players (each by their cross-tables ID
// or else a part of their name; with two, the games between them), with
// any of the words played (whole words, of three letters or more), in a
// lexicon ("" any), the page counted from 1.
type CrossTablesQuery struct {
	Players   [2]string
	PlayerIDs [2]int
	Words     string
	Lexicon   string
	Page      int
}

// CrossTablesList is a page of cross-tables' annotated games. Pages: how
// many there are.
type CrossTablesList struct {
	Games []Found `json:"games"`
	Page  int     `json:"page"`
	Pages int     `json:"pages"`
}

// CrossTablesGames lists a page of cross-tables' annotated games.
func CrossTablesGames(q CrossTablesQuery) (*CrossTablesList, error) {
	page := max(q.Page, 1)
	v := url.Values{}
	v.Set("maxcount", strconv.Itoa(CrossTablesPerPage))
	v.Set("offset", strconv.Itoa((page-1)*CrossTablesPerPage))
	if lex := strings.TrimSpace(q.Lexicon); lex != "" {
		v.Set("lexicon", lex)
	}
	// Words apart by spaces or commas, as cross-tables' own search takes.
	if words := strings.Fields(strings.ReplaceAll(q.Words, ",", " ")); len(words) > 0 {
		v.Set("words", strings.Join(words, " "))
	}
	for i, suffix := range []string{"", "2"} {
		if id := q.PlayerIDs[i]; id > 0 {
			v.Set("playerid"+suffix, strconv.Itoa(id))
		} else if name := strings.TrimSpace(q.Players[i]); name != "" {
			v.Set("playernamefragment"+suffix, name)
		}
	}
	var r struct {
		Anno []struct {
			ID      string `json:"id"`
			Player1 string `json:"player1name"`
			Player2 string `json:"player2name"`
			Bingos  string `json:"bingos"`
			Lexicon string `json:"lexicon"`
			Video   string `json:"videourl"`
			Tourney string `json:"tourneyname"`
			Round   string `json:"tourneyround"`
			Date    string `json:"tourneydate"`
		} `json:"anno"`
		Count flexInt `json:"overallcount"`
	}
	if err := crossTablesAPIGet("recentanno.php?"+v.Encode(), &r); err != nil {
		return nil, fmt.Errorf("cross-tables' annotated games: %w", err)
	}
	pages := max(1, (int(r.Count)+CrossTablesPerPage-1)/CrossTablesPerPage)
	l := &CrossTablesList{Games: []Found{}, Page: page, Pages: pages}
	for _, g := range r.Anno {
		f := Found{Source: "xt:" + g.ID, Players: [2]string{g.Player1, g.Player2}, Lexicon: g.Lexicon,
			Note: g.Bingos, Video: g.Video != "", Event: event(g.Tourney, g.Round)}
		// The day, at noon UTC: the same day wherever it's shown, near
		// enough.
		if t, err := time.Parse(time.DateOnly, g.Date); err == nil {
			f.When = t.Add(12 * time.Hour).UnixMilli()
		}
		l.Games = append(l.Games, f)
	}
	return l, nil
}

// event is a game's tourney and round, as a list shows them.
func event(tourney, round string) string {
	tourney = strings.TrimSpace(tourney)
	if round = strings.TrimSpace(round); tourney != "" && round != "" && round != "0" {
		return tourney + ", round " + round
	}
	return tourney
}

// CrossTablesPlayer is a player on cross-tables.
type CrossTablesPlayer struct {
	ID   int    `json:"id"`
	Name string `json:"name"`
}

// CrossTablesPlayers are up to max players whose names have every part of
// search (in any order, case aside), by rating, as cross-tables' own
// player search finds them.
func CrossTablesPlayers(search string, max int) ([]CrossTablesPlayer, error) {
	out := []CrossTablesPlayer{}
	if search = strings.Join(strings.Fields(search), " "); search == "" {
		return out, nil
	}
	v := url.Values{}
	v.Set("search", search)
	v.Set("maxcount", strconv.Itoa(max))
	var r struct {
		Players []struct {
			ID   flexInt `json:"playerid"`
			Name string  `json:"name"`
		} `json:"players"`
	}
	if err := crossTablesAPIGet("players.php?"+v.Encode(), &r); err != nil {
		return nil, fmt.Errorf("cross-tables' players: %w", err)
	}
	for _, p := range r.Players {
		out = append(out, CrossTablesPlayer{ID: int(p.ID), Name: p.Name})
	}
	return out, nil
}

// CrossTables fetches an annotated cross-tables game's record by its ID.
// Its GCG often doesn't say the game's dictionary (cross-tables takes
// GCGs without one, and goes by the one chosen for the game), nor the
// players' names but their nicknames: the API does (crossTablesInfo). The
// GCG is read in that dictionary (its tiles that dictionary's, whatever
// the default lexicon), which the record keeps over the GCG's, with those
// names. If the API can't say, the record goes by the GCG, its lexicon the
// default if the GCG has none.
func CrossTables(cfg *config.Config, gameID string) (*pb.GameHistory, error) {
	id, err := strconv.Atoi(gameID)
	if err != nil {
		return nil, errors.New("badly formatted game ID")
	}
	info, body, err := crossTablesGame(id)
	if err != nil {
		return nil, fmt.Errorf("cross-tables game %s: %w", gameID, err)
	}
	h, err := gcgio.ParseGCGAs(cfg, strings.NewReader(string(body)), info.Lexicon)
	if err != nil {
		return nil, err
	}
	if info.Lexicon != "" {
		h.Lexicon = info.Lexicon
	}
	for i, name := range info.Players {
		if name != "" && i < len(h.Players) {
			h.Players[i].RealName = name
		}
	}
	return h, nil
}

// CrossTablesInfo is what cross-tables says of an annotated game besides
// its GCG: its dictionary (the lexicon), and the players' names.
type CrossTablesInfo struct {
	Lexicon string
	Players [2]string
}

// crossTablesInfo is what the API says of a game (annotated.php).
func crossTablesInfo(id int) (CrossTablesInfo, error) {
	var r struct {
		Error   string `json:"error"`
		Lexicon string `json:"lexicon"`
		Player1 string `json:"player1name"`
		Player2 string `json:"player2name"`
	}
	if err := crossTablesAPIGet("annotated.php?annotatedid="+strconv.Itoa(id), &r); err != nil {
		return CrossTablesInfo{}, err
	}
	if r.Error != "" {
		return CrossTablesInfo{}, errors.New(r.Error)
	}
	return CrossTablesInfo{Lexicon: strings.ToUpper(strings.TrimSpace(r.Lexicon)),
		Players: [2]string{strings.TrimSpace(r.Player1), strings.TrimSpace(r.Player2)}}, nil
}

// crossTablesGame reads what the API says of a game (empty if it can't
// say) and the game's GCG: from cross-tables, or through Woogles where
// it's the way to it (SetCrossTablesAPI), which says the lexicon and names
// too where the API couldn't.
func crossTablesGame(id int) (CrossTablesInfo, []byte, error) {
	info, _ := crossTablesInfo(id)
	if crossTablesAPI != "" {
		var g struct {
			GCG         string   `json:"gcg"`
			Lexicon     string   `json:"lexicon"`
			PlayerNames []string `json:"player_names"`
		}
		if err := apiPost(crossTablesAPI, "crosstables_service.CrossTablesService/GetAnnotatedGame", map[string]int{"id": id}, &g); err != nil {
			return info, nil, err
		}
		if info.Lexicon == "" {
			info.Lexicon = g.Lexicon
		}
		for i, name := range g.PlayerNames {
			if i < len(info.Players) && info.Players[i] == "" {
				info.Players[i] = name
			}
		}
		return info, []byte(g.GCG), nil
	}
	req, err := http.NewRequest("GET", fmt.Sprintf("%sannotated/selfgcg/%d/anno%d.gcg", crossTablesSite, id/100, id), nil)
	if err != nil {
		return info, nil, err
	}
	body, err := fetch(req)
	return info, body, err
}

// crossTablesAPI, when set, is where cross-tables' GCGs are read from
// instead of the site: Woogles' API, whose CrossTablesService reads them
// for pages that can't (the site lets no other site's pages read them).
var crossTablesAPI string

// SetCrossTablesAPI says to read cross-tables' GCGs through Woogles' API
// at url: the analysis board's way to them.
func SetCrossTablesAPI(url string) {
	if url != "" && !strings.HasSuffix(url, "/") {
		url += "/"
	}
	crossTablesAPI = url
}

// crossTablesAPIGet reads one of the API's answers into out.
func crossTablesAPIGet(path string, out any) error {
	req, err := http.NewRequest("GET", crossTablesAPISite+path, nil)
	if err != nil {
		return err
	}
	body, err := fetch(req)
	if err != nil {
		return err
	}
	return json.Unmarshal(body, out)
}

// flexInt reads a number the API writes in a string ("1271"), or as a
// number; "" or null is 0.
type flexInt int

func (n *flexInt) UnmarshalJSON(b []byte) error {
	s := string(bytes.Trim(b, `"`))
	if s == "" || s == "null" {
		*n = 0
		return nil
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return err
	}
	*n = flexInt(v)
	return nil
}
