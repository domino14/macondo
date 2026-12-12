package main

import (
	"slices"

	"github.com/domino14/macondo/gameanalysis"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// A report on many games at once, as the shell's analyze-batch prints
// one: each game's turns, one game after another, and each player's
// totals over them. Read from the library's analyses; nothing is analyzed.

// reportGames is the most games a report shows the turns of; its totals
// are over every game it finds.
const reportGames = 200

// GamesReport is the report on the games a library query finds: the
// first analyzed first, the turns of the first reportGames of them
// (Total says how many there are), and each player's totals over all of
// them, the most games first.
type GamesReport struct {
	Games   []ReportGame  `json:"games"`
	Total   int           `json:"total"`
	Players []ReportTotal `json:"players"`
}

// ReportGame is a game of a report: its name in the library (which loads
// it), lexicon and batch, when it was analyzed (ms), its players' names,
// and its analysis's report, its moves as the analysis writes them (no
// tiles to show, nor the plays each search compared). Error: why its
// analysis can't be read.
type ReportGame struct {
	Name    string      `json:"name"`
	Lexicon string      `json:"lexicon"`
	Batch   string      `json:"batch"`
	When    int64       `json:"when"`
	Players []string    `json:"players"`
	Report  *GameReport `json:"report"`
	Error   string      `json:"error"`
}

// ReportTotal is a player over a report's games whose moves of theirs
// were analyzed: those games, the turns, the best moves among them, their
// mistakes by size, their average mistake index (per game) and the rating
// it suggests, and the bingos they had and missed.
type ReportTotal struct {
	Name            string  `json:"name"`
	Games           int     `json:"games"`
	Turns           int     `json:"turns"`
	Optimal         int     `json:"optimal"`
	Small           int     `json:"small"`
	Medium          int     `json:"medium"`
	Large           int     `json:"large"`
	MistakeIndex    float64 `json:"mistakeIndex"`
	Rating          float64 `json:"rating"`
	AvailableBingos int     `json:"availableBingos"`
	MissedBingos    int     `json:"missedBingos"`
}

// GamesReport reports on the library's games a query finds (its page
// aside).
func (s *GameService) GamesReport(q LibraryQuery) (*GamesReport, error) {
	games, err := s.library()
	if err != nil {
		return nil, err
	}
	found := q.find(games)
	slices.Reverse(found) // the first analyzed first
	store, err := s.analysisStore()
	if err != nil {
		return nil, err
	}
	defer store.Close()
	out := &GamesReport{Games: []ReportGame{}, Total: len(found), Players: []ReportTotal{}}
	for i, g := range found {
		rg := ReportGame{Name: g.Name, Lexicon: g.Lexicon, Batch: g.Batch, When: g.When}
		for _, p := range g.Players {
			rg.Players = append(rg.Players, p.Name)
		}
		r, err := s.storedReport(store, g.Name)
		if err != nil {
			rg.Error = err.Error()
		} else {
			out.Players = addTotals(out.Players, r.Players)
		}
		if i < reportGames {
			rg.Report = r
			out.Games = append(out.Games, rg)
		}
	}
	for i := range out.Players {
		t := &out.Players[i]
		t.MistakeIndex /= float64(t.Games)
		t.Rating = gameanalysis.EstimateELO(t.MistakeIndex)
	}
	slices.SortStableFunc(out.Players, func(a, b ReportTotal) int { return b.Games - a.Games })
	return out, nil
}

// storedReport is the report of a game's analysis in the store, without
// the plays each turn's search compared or its endgame's line.
func (s *GameService) storedReport(store *gameanalysis.AnalysisStore, name string) (*GameReport, error) {
	sa, err := store.Get(name)
	if err != nil {
		return nil, err
	}
	p := &pb.GameAnalysisResult{}
	if err := gameanalysis.ReadJSON.Unmarshal(sa.ResultJSON, p); err != nil {
		return nil, err
	}
	r := report(p, nil, nil, sa.UpdatedAt)
	for i := range r.Turns {
		r.Turns[i].Plays, r.Turns[i].Line = nil, nil
	}
	return r, nil
}

// addTotals adds a game's players to the totals: those whose moves were
// analyzed, a sum of mistake indexes (GamesReport averages it).
func addTotals(totals []ReportTotal, players []PlayerReport) []ReportTotal {
	for _, p := range players {
		if p.Turns == 0 {
			continue
		}
		i := slices.IndexFunc(totals, func(t ReportTotal) bool { return samePlayer(t.Name, p.Name) })
		if i < 0 {
			totals = append(totals, ReportTotal{Name: p.Name})
			i = len(totals) - 1
		}
		t := &totals[i]
		t.Games++
		t.Turns += p.Turns
		t.Optimal += p.Optimal
		t.Small += p.Small
		t.Medium += p.Medium
		t.Large += p.Large
		t.MistakeIndex += p.MistakeIndex
		t.AvailableBingos += p.AvailableBingos
		t.MissedBingos += p.MissedBingos
	}
	return totals
}
