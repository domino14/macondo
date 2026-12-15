package main

import (
	"errors"
	"strings"

	"github.com/domino14/macondo/gamesource"
)

// Finding games on cross-tables and Woogles, to open or to analyze as a
// batch (gamesource's lists).

// FindQuery is a list of games to find: on cross-tables ("xt"), annotated
// games by up to two players (Player and Player2, each by their
// cross-tables ID, PlayerID and PlayerID2, or else a part of their name;
// with two, the games between them), with any of Words played, in a
// lexicon ("" any); on Woogles ("woogles"), by kind: "recent" annotated
// games, those of an "annotator", a player's "played" games, a user's
// "collections", or a "collection"'s games. User is the Woogles username,
// Collection the collection's ID; Page counts from 1.
type FindQuery struct {
	Site       string `json:"site"`
	Kind       string `json:"kind"`
	Player     string `json:"player"`
	Player2    string `json:"player2"`
	PlayerID   int    `json:"playerID"`
	PlayerID2  int    `json:"playerID2"`
	Words      string `json:"words"`
	Lexicon    string `json:"lexicon"`
	User       string `json:"user"`
	Collection string `json:"collection"`
	Page       int    `json:"page"`
}

// FoundPage is a page of games found (or of a user's collections), the
// page, how many there are (0 where the site doesn't say: More is whether
// there may be another), and the games found that the library has an
// analysis of (by source).
type FoundPage struct {
	Games       []gamesource.Found      `json:"games"`
	Collections []gamesource.Collection `json:"collections"`
	Page        int                     `json:"page"`
	Pages       int                     `json:"pages"`
	More        bool                    `json:"more"`
	Analyzed    []string                `json:"analyzed"`
}

// FindGames lists games on cross-tables or Woogles.
func (s *GameService) FindGames(q FindQuery) (*FoundPage, error) {
	page := max(q.Page, 1)
	out := &FoundPage{Page: page, Games: []gamesource.Found{}, Collections: []gamesource.Collection{}, Analyzed: []string{}}
	var err error
	switch q.Site {
	case "xt":
		var l *gamesource.CrossTablesList
		xq := gamesource.CrossTablesQuery{Players: [2]string{q.Player, q.Player2}, PlayerIDs: [2]int{q.PlayerID, q.PlayerID2},
			Words: q.Words, Lexicon: q.Lexicon, Page: page}
		if l, err = gamesource.CrossTablesGames(xq); err == nil {
			out.Games, out.Pages = l.Games, l.Pages
			out.More = page < l.Pages
		}
	case "woogles":
		switch q.Kind {
		case "recent", "annotator":
			user := ""
			if q.Kind == "annotator" {
				if user = strings.TrimSpace(q.User); user == "" {
					return nil, errors.New("name the annotator")
				}
			}
			out.Games, err = gamesource.WooglesAnnotated(user, page)
			out.More = len(out.Games) == gamesource.WooglesPerPage
		case "played":
			out.Games, err = gamesource.WooglesPlayed(q.User, page)
			out.More = len(out.Games) == gamesource.WooglesPerPage
		case "collections":
			if strings.TrimSpace(q.User) == "" {
				return nil, errors.New("name the user")
			}
			out.Collections, err = gamesource.WooglesCollections(q.User)
			out.Pages = 1
		case "collection":
			out.Games, err = gamesource.WooglesCollection(q.Collection)
			out.Pages = 1
		default:
			return nil, errors.New("no such list of Woogles games: " + q.Kind)
		}
	default:
		return nil, errors.New("no such site: " + q.Site)
	}
	if err != nil {
		return nil, err
	}
	if out.Games == nil {
		out.Games = []gamesource.Found{}
	}
	if out.Collections == nil {
		out.Collections = []gamesource.Collection{}
	}
	if store, err := s.analysisStore(); err == nil {
		for _, g := range out.Games {
			if store.Exists(gamesource.Name(g.Source)) {
				out.Analyzed = append(out.Analyzed, g.Source)
			}
		}
		store.Close()
	}
	return out, nil
}

// WooglesMe is the username of whoever is logged in to Woogles here: the
// analysis board's player, on Woogles' own site ("" for no one, and in the
// desktop app, which has no Woogles session).
func (s *GameService) WooglesMe() string {
	return hostWooglesMe()
}

// WooglesUsers are the Woogles usernames that start with a prefix.
func (s *GameService) WooglesUsers(prefix string) ([]string, error) {
	users, err := gamesource.WooglesUsers(prefix)
	if users == nil {
		users = []string{}
	}
	return users, err
}

// CrossTablesPlayers are up to ten cross-tables players whose names have
// every part of search, by rating: a player's name completed as it's
// typed.
func (s *GameService) CrossTablesPlayers(search string) ([]gamesource.CrossTablesPlayer, error) {
	return gamesource.CrossTablesPlayers(search, 10)
}
