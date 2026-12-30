package main

import (
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/siuengine"
)

// A GCG loads with every position, and the engine lists the moves of one.
func TestLoadAndMoves(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	is.Equal(v.Dim, 15)
	is.Equal(len(v.Positions), len(v.Turns)+1)
	// Moves show the tiles they play through, as the shell writes them.
	is.Equal(v.Turns[0].Move, "8D WINDY")
	is.Equal(v.Turns[2].Move, "E3 JAVE(LI)N")
	is.Equal(len(v.Positions[0].Tiles), 0)
	is.Equal(v.Bonuses[7][7], "DWS")
	is.Equal(v.Bonuses[0][0], "TWS")
	// After the first play: its tiles, all of them last.
	p1 := v.Positions[1]
	is.True(len(p1.Tiles) > 0)
	is.Equal(len(p1.Last), len(p1.Tiles))
	is.Equal(p1.Scores[v.Turns[0].Player], v.Turns[0].Cumulative)
	// Unseen: everything but the board and the rack on turn.
	n := len(p1.Tiles) + len([]rune(p1.Rack))
	for _, c := range p1.Unseen {
		n += c
	}
	is.Equal(n, 100)

	list, err := s.Moves(1, 10, false)
	is.NoErr(err)
	is.Equal(list.From, "") // the rack's all known
	moves := list.Moves
	is.Equal(len(moves), 10)
	is.True(moves[0].Equity >= moves[9].Equity)
	is.True(len(moves[0].Tiles) > 0 || moves[0].Move != "")

	// Each listed move plays as listed, from what it gives Play or
	// Exchange.
	list, err = s.Moves(1, 40, false)
	is.NoErr(err)
	for _, m := range list.Moves {
		var v *GameView
		switch m.Kind {
		case "play":
			v, err = s.Play(1, "", m.Coords, m.Word)
		case "exchange":
			v, err = s.Exchange(1, "", m.Exchanged)
		default:
			v, err = s.Pass(1, "")
		}
		is.NoErr(err)
		is.Equal(v.Turns[1].Score, m.Score)
		_, err = s.SwitchLine(0)
		is.NoErr(err)
	}
}

// The moves listed come with the one played there, and its rank among all
// the position's moves, in the list or below it; a phony has no rank, and
// where the game goes no further there's none.
func TestPlayedMoveListed(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)

	below := 0
	for turn, tn := range v.Turns {
		if tn.Kind != "play" || !v.Positions[turn].Playing {
			continue
		}
		all, err := s.Moves(turn, 100000, false)
		is.NoErr(err)
		top, err := s.Moves(turn, 3, false)
		is.NoErr(err)
		is.Equal(len(top.Moves), min(3, len(all.Moves)))
		p := top.Played
		is.True(p != nil)
		is.Equal(p.Move.Move, tn.Move)
		is.Equal(p, all.Played)
		if p.Rank == 0 {
			t.Logf("turn %d: %s isn't valid", turn, tn.Move)
			continue
		}
		is.Equal(all.Moves[p.Rank-1], p.Move)
		if p.Rank > 3 {
			below++
		}
	}
	is.True(below > 0)

	list, err := s.Moves(len(v.Turns), 3, false)
	is.NoErr(err)
	is.True(list.Played == nil)

	// A phony: valued, with no rank.
	rack := v.Positions[0].Rack
	phony := string([]rune(rack)[:5])
	_, err = s.Play(0, "", "8H", phony)
	is.NoErr(err)
	list, err = s.Moves(0, 3, false)
	is.NoErr(err)
	is.True(list.Played != nil)
	is.Equal(list.Played.Rank, 0)
	is.True(list.Played.Move.Score > 0)
}

// Where only some of the rack is known, the moves listed can be those of
// the known tiles alone (the rest are drawn at random), each made as well
// on the rack topped up; or those of the whole rack.
func TestKnownMoves(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	_, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	v, err := s.SetRack(1, 1, "OXO")
	is.NoErr(err)
	is.Equal(len(v.Positions[1].Rack), 7)
	is.Equal(len(v.Positions[1].Drawn), 4)
	line := v.Line
	known := v.Positions[1].Rack
	for _, d := range v.Positions[1].Drawn {
		known = strings.Replace(known, string(d), "", 1)
	}

	list, err := s.Moves(1, 40, true)
	is.NoErr(err)
	is.Equal(list.From, known)
	is.True(len(list.Moves) > 0)
	for _, m := range list.Moves {
		is.True(len(m.Leave)+len(m.Tiles) <= 3) // of OXO alone
		var v *GameView
		switch m.Kind {
		case "play":
			v, err = s.Play(1, "", m.Coords, m.Word)
		case "exchange":
			v, err = s.Exchange(1, "", m.Exchanged)
		default:
			v, err = s.Pass(1, "")
		}
		is.NoErr(err)
		is.Equal(v.Turns[1].Score, m.Score)
		_, err = s.SwitchLine(line)
		is.NoErr(err)
	}

	list, err = s.Moves(1, 40, false)
	is.NoErr(err)
	is.Equal(list.From, "")
	for _, m := range list.Moves {
		if m.Kind == "play" {
			is.Equal(len(m.Leave)+len(m.Tiles), 7) // the whole rack's
		}
	}
}

// An edit at an earlier turn cuts the game there; a rack the record
// doesn't know is drawn at random, and marked as drawn.
func TestEdit(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(v.Positions[0].Rack, "DINNVWY")
	v, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	is.Equal(len(v.Turns), 1)
	is.Equal(len(v.Positions), 2)
	is.Equal(len(v.Positions[1].Last), 4)
	// emely's rack isn't known here: all of it is drawn.
	is.Equal(len(v.Positions[1].Rack), 7)
	is.Equal(v.Positions[1].Drawn, v.Positions[1].Rack)
	_, err = s.Play(1, "", "8Z", "QI")
	is.True(err != nil)
	v, err = s.SetRack(1, 1, "AEEGILD")
	is.NoErr(err)
	is.Equal(v.Positions[1].Rack, "ADEEGIL")
	unseen := 0
	for _, n := range v.Positions[1].Unseen {
		unseen += n
	}
	is.Equal(unseen, 100-4-7)
}

// A challenge's words; the words challenged, a bonus for each under the
// 5-point rule; a time penalty at the end, shown as a turn.
func TestChallengeAndPenalty(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(v.Challenge, "double") // NWL20's usual rule
	is.True(!v.PerWord)
	n := len(v.Turns)
	words, err := s.ChallengeWords(5)
	is.NoErr(err)
	is.Equal(words, []ChallengeWord{{"DONATES", true}, {"JAVELINA", true}})
	v, err = s.SetChallengeRule("5pt")
	is.NoErr(err)
	is.Equal(v.Challenge, "5pt")
	_, err = s.SetChallengeRule("void") // a phony in the game
	is.True(err != nil)
	is.True(v.RuleLocks["void"] != "")
	is.Equal(v.RuleLocks["double"], "")
	v, err = s.Challenge(5, []string{"DONATES", "JAVELINA"}, true)
	is.NoErr(err)
	is.Equal(v.Turns[5].Kind, "bonus")
	is.Equal(v.Turns[5].Score, 10)
	is.True(strings.Contains(v.RuleLocks["double"], "move 6 gave a good play a 10-point bonus"))
	is.Equal(v.RuleLocks["10pt"], "")

	is.NoErr(func() error { _, err := s.SwitchLine(0); return err }())
	v, err = s.SetTimePenalty(1, 10)
	is.NoErr(err)
	is.Equal(len(v.Turns), n+1)
	is.Equal(v.Turns[n].Kind, "time")
	is.Equal(v.Turns[n].Player, 1)
	is.Equal(v.Turns[n].Score, -10)
	is.Equal(v.Turns[n].Cumulative, 335)
}

// A play the record scores as written down, not as the board does: found,
// fixed with the score it had noted, the totals as written down beside
// the record's; a game as loaded stays so.
func TestScores(t *testing.T) {
	is := is.New(t)
	b, err := os.ReadFile("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	gcg := strings.Replace(string(b), "JAVE..N +34 66", "JAVE..N +38 70", 1)
	gcg = strings.Replace(gcg, "DONATES +82 148", "DONATES +82 152", 1)
	path := filepath.Join(t.TempDir(), "misscored.gcg")
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load(path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(v.Misscored, 1)
	is.Equal(*v.Turns[2].Worth, 34)
	is.Equal(v.Turns[2].Score, 38)

	v, err = s.FixScores()
	is.NoErr(err)
	is.Equal(v.Misscored, 0)
	is.True(v.Turns[2].Worth == nil)
	is.Equal(v.Turns[2].Score, 34)
	is.Equal(*v.Turns[2].ScoredAs, 38)
	is.Equal(v.Turns[2].Cumulative, 66)
	is.Equal(*v.Turns[2].Sheet, 70)
	is.Equal(v.Turns[4].Cumulative, 148)
	is.Equal(*v.Turns[4].Sheet, 152)
	is.True(v.Turns[3].Sheet == nil) // emely's totals are as written
	is.Equal(eventsKey(s.game.History()), s.loaded)

	v, err = s.SetScoredAs(0, 30)
	is.NoErr(err)
	is.Equal(*v.Turns[0].ScoredAs, 30)
	is.Equal(*v.Turns[0].Sheet, 30)
	is.Equal(*v.Turns[2].Sheet, 68) // 30 + 38
	is.Equal(eventsKey(s.game.History()), s.loaded)

	// Searches from the totals as written down, when asked.
	is.True(v.Positions[0].Written == nil)
	is.Equal(v.Positions[3].Scores, []int{66, 16})
	is.Equal(v.Positions[3].Written, []int{68, 16})
	g, _, err := s.at(lookPosition, 3)
	is.NoErr(err)
	is.Equal(g.PointsFor(0), 66)
	s.SetScoresAsWritten(true)
	g, _, err = s.at(lookPosition, 3)
	is.NoErr(err)
	is.Equal(g.PointsFor(0), 68)
	is.Equal(g.PointsFor(1), 16)
	is.True(strings.Contains(g.ToCGP(false), " 68/16 ") || strings.Contains(g.ToCGP(false), " 16/68 "))
	s.SetScoresAsWritten(false)
	g, _, err = s.at(lookPosition, 3)
	is.NoErr(err)
	is.Equal(g.PointsFor(0), 66)
}

// A play scored 10 over its worth: maybe a challenge's bonus written into
// its score, and so once said, a bonus after it.
func TestChallengeBonuses(t *testing.T) {
	is := is.New(t)
	b, err := os.ReadFile("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	gcg := strings.Replace(string(b), "JAVE..N +34 66", "JAVE..N +44 76", 1)
	gcg = strings.Replace(gcg, "DONATES +82 148", "DONATES +82 158", 1)
	path := filepath.Join(t.TempDir(), "bonus.gcg")
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load(path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(v.Misscored, 1)
	is.Equal(*v.Turns[2].Worth, 34)
	is.Equal(*v.Turns[2].Bonus, 10)
	is.True(v.Turns[0].Bonus == nil)

	v, err = s.ChallengeBonuses([]int{2})
	is.NoErr(err)
	is.Equal(v.Misscored, 0)
	is.Equal(v.Turns[2].Score, 34)
	is.Equal(v.Turns[3].Player, v.Turns[2].Player)
	is.Equal(v.Turns[3].Score, 10)
	is.Equal(v.Turns[3].Cumulative, 76)
	is.Equal(v.Turns[5].Cumulative, 158) // DONATES
}

// A new game starts with no turns, being played, no rack known: the one
// shown is drawn.
func TestNew(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.New(NewGameOptions{Players: []string{"Amaranta", "Rebeca"}, Lexicon: "NWL23", Variant: "classic", Challenge: "void"})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(len(v.Turns), 0)
	is.Equal(len(v.Positions), 1)
	is.True(v.Positions[0].Playing)
	is.Equal(len(v.Positions[0].Rack), 7)
	is.Equal(v.Positions[0].Drawn, v.Positions[0].Rack)
	is.Equal(v.Players, []string{"Amaranta", "Rebeca"})
	is.Equal(v.Challenge, "void")
	is.Equal(v.Lexicon, "NWL23")
	_, err = s.New(NewGameOptions{Challenge: "sometimes"})
	is.True(err != nil)
	is.True(len(s.Lexica()) > 0)
}

// An OMGNums game: no lexicon, eight-tile racks, a bingo of eight for 40,
// the going-out rule that transfers the rack, and its choice tiles drawn
// as the operators they're played as. A ± played as − (⊖) comes off the
// ±s unseen.
func TestNewOMGNums(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.New(NewGameOptions{Players: []string{"Amaranta", "Rebeca"}, Lexicon: "NWL23", Variant: "omgnums", Challenge: "double"})
	if err != nil {
		t.Skipf("no OMGNums data: %v", err)
	}
	is.Equal(v.Variant, "omgnums")
	is.Equal(v.Lexicon, "OMGNums")
	is.Equal(v.RackSize, 8)
	is.Equal([]int{v.BingoTiles, v.BingoBonus}, []int{8, 40})
	is.True(v.Transferred)
	faces := map[string][2]string{}
	for _, a := range v.Alphabet {
		faces[a.Letter] = [2]string{a.Face, a.Rack}
	}
	is.Equal(faces["⊖"], [2]string{"−", "±"})
	is.Equal(faces["±"], [2]string{"", ""})
	is.Equal(faces["5"], [2]string{"", ""})
	// Unseen leaves out the rack on turn, drawn at random: the ±s on it
	// count too.
	choices := func(p Position) int { return p.Unseen["±"] + strings.Count(p.Rack, "±") }
	is.Equal(choices(v.Positions[0]), 5)
	v, err = s.Play(0, "5±1=4000", "8H", "5⊖1=4")
	is.NoErr(err)
	// The 5 (2) tripled on the star, ⊖, 1 and = (1 each), the 4 (2)
	// doubled on L8.
	is.Equal(v.Positions[1].Scores[0], 13)
	is.Equal(choices(v.Positions[1]), 4)
	_, there := v.Positions[1].Unseen["⊖"]
	is.True(!there)
}

// A move at an earlier turn is a variation; the lines are switched,
// promoted and deleted.
func TestLines(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	n := len(v.Turns)
	is.Equal(len(v.Lines), 1)
	is.Equal(len(v.Branches), 0)
	v, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	is.Equal(v.Line, 1)
	is.Equal(v.Lines[1], LineView{ID: 1, Turns: 1, Parts: 0, Move: "8G WIND"})
	is.Equal(v.Branches, []BranchView{{Turn: 0, Line: 0, Move: "8D WINDY", Score: 32}})
	v, err = s.SwitchLine(0)
	is.NoErr(err)
	is.Equal(len(v.Turns), n)
	is.Equal(v.Branches[0].Line, 1)
	v, err = s.PromoteLine(1)
	is.NoErr(err)
	is.Equal(v.Line, 1) // the old main line, now variation 1
	is.Equal(len(v.Turns), n)
	v, err = s.DeleteLine(1)
	is.NoErr(err)
	is.Equal(v.Line, 0)
	is.Equal(len(v.Turns), 1)
	is.Equal(len(v.Lines), 1)
}

// A sim of a position: updates at its progress reports and at its end,
// the move the record makes among its plays; moves can't be listed while
// it runs, and it can be stopped.
func TestSim(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan SimUpdate, 100)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(u SimUpdate) { updates <- u }}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)

	// doug's AAEINRU at turn 7: he played 9G EAU.
	u, err := s.Sim(7, simWith(func(st *SimSettings) { st.Plies, st.Candidates, st.MaxTime, st.BestCap = 2, 5, 3, 0 }), nil)
	is.NoErr(err)
	is.True(u.Running)
	is.Equal(u.Turn, 7)
	_, err = s.Moves(7, 10, false)
	is.True(err != nil) // the engine is simming
	var last SimUpdate
	for last = range updates {
		if !last.Running {
			break
		}
	}
	is.Equal(last.Error, "")
	is.True(len(last.Plays) >= 5)
	found := false
	for _, p := range last.Plays {
		is.True(p.Iters > 0)
		if strings.TrimSpace(p.Move.Move) == "9G EAU" {
			found = true
		}
	}
	is.True(found)
	is.Equal(s.SimState().Plays[0].Move.Move, last.Plays[0].Move.Move)

	// Its details: each play by ply, the heat map and play stats of one.
	top := last.Plays[0]
	is.Equal(len(top.Plies), 2)
	is.True(top.Plies[0].Score > 0)
	h, err := s.SimHeatmap(top.Move.Siu, 0)
	is.NoErr(err)
	is.Equal(h.Dim, 15)
	is.Equal(len(h.Counts), 225)
	is.True(h.Max > 0)
	ps, err := s.SimPlayStats(top.Move.Siu)
	is.NoErr(err)
	is.True(len(ps.OppReplies) > 0)
	is.True(ps.TotalOppReplies > 0)
	// Every reply the engine kept, not only the likeliest: all those made,
	// unless they were more than it keeps.
	is.True(len(ps.OppReplies) > 15)
	made := 0
	for _, f := range ps.OppReplies {
		made += f.Count
	}
	is.True(made <= ps.TotalOppReplies)
	is.Equal(len(ps.OppTopScoring), len(ps.OppReplies))
	_, err = s.SimHeatmap(top.Move.Siu, 2)
	is.True(err != nil) // the reply and the next move only
	// What the replies scored: as many as the play stats' replies, lowest
	// first.
	sc, err := s.SimScores(top.Move.Siu, 0)
	is.NoErr(err)
	n := 0
	for i, c := range sc {
		is.True(i == 0 || c.Score > sc[i-1].Score)
		n += c.Count
	}
	is.Equal(n, ps.TotalOppReplies)
	// Where they went: shares of the same replies, most first.
	ls, err := s.SimLanes(top.Move.Siu, 0)
	is.NoErr(err)
	is.Equal(ls.Total, n)
	is.True(len(ls.Lanes) > 0)
	is.True(ls.Lanes[0].Count >= ls.Lanes[len(ls.Lanes)-1].Count)
	// The opponent's tiles, over the racks drawn for them: chances of
	// one at least, which no average falls short of.
	tiles, racks, err := s.SimTiles()
	is.NoErr(err)
	is.True(racks > 0)
	is.True(len(tiles) > 0)
	for _, tc := range tiles {
		is.True(tc.Chance > 0 && tc.Chance <= 100)
		// Equal when no rack held two: the percentage's rounding may
		// put the chance a last digit above.
		is.True(tc.Expected >= tc.Chance/100-1e-12)
	}
	// A search since, and they're gone.
	_, err = s.Moves(7, 10, false)
	is.NoErr(err)
	_, err = s.SimPlayStats(top.Move.Siu)
	is.True(err != nil)

	// Stopped: no time limit, no stopping rule. A progress report comes
	// once a second.
	_, err = s.Sim(7, simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.Stop, st.BestCap, st.Cycle, st.EndgameLeavesBag = 2, 3, "", 0, false, 0
	}), nil)
	is.NoErr(err)
	first := <-updates
	is.True(first.Running)
	is.True(first.Ms >= 900)
	is.Equal(len(first.Plays), 3) // 9G EAU among them
	s.StopSim()
	for u := range updates {
		if !u.Running {
			is.Equal(u.Status, "stop")
			break
		}
	}
	_, err = s.Moves(7, 10, false)
	is.NoErr(err)
}

// The settings go to gui.yaml and back; none until saved; a sim's known
// opponent tiles and bag cycles aren't kept.
func TestSettings(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "macondo", SettingsFileName)
	s := &GameService{cfg: config.DefaultConfig(), settingsPath: path}
	st, err := s.Settings()
	is.NoErr(err)
	is.True(!st.Saved)
	is.Equal(*st.Sim, *DefaultSettings().Sim) // no file: the defaults

	want := Settings{
		Look:    &Look{Style: "lagoon", TileColor: "white", BoardColor: "jade", Mode: "light"},
		NewGame: &NewGameOptions{Players: []string{"Amaranta", "Rebeca"}, Lexicon: "CSW24", Variant: "classic", Challenge: "5pt"},
		Sim:     &SimSettings{Plies: 5, Candidates: 100, Stop: "99", BestCap: 10000, Cycle: true, EndgameLeavesBag: 7, OppRack: "QZ"},

		Play: &PlaySettings{Name: "Amaranta", First: "random", Lexicon: "CSW24", Challenge: "5pt", Level: "HASTY_BOT", Seconds: 30, Minutes: 25, Hints: true},

		AutoMoves: true,
	}
	is.Equal(st.Play.Name, "Me")
	is.True(!st.AutoMoves) // off until asked for
	is.NoErr(s.SaveSettings(want))
	b, err := os.ReadFile(path)
	is.NoErr(err)
	is.True(strings.Contains(string(b), "\n  tile-color: white\n"))
	is.True(strings.Contains(string(b), "\n  mode: light\n"))
	is.True(strings.Contains(string(b), "best-cap: 10000"))
	is.True(!strings.Contains(string(b), "QZ"))

	st, err = s.Settings()
	is.NoErr(err)
	is.True(st.Saved)
	is.Equal(*st.Look, *want.Look)
	is.True(st.AutoMoves)
	is.Equal(st.NewGame.Players, want.NewGame.Players)
	is.Equal(*st.Play, *want.Play)
	is.Equal(st.Sim.Plies, 5)
	is.Equal(st.Sim.OppRack, "")
	is.Equal(st.Sim.Cycle, true) // not saved: the default

	is.NoErr(os.WriteFile(path, []byte("look: [nonsense"), 0o600))
	_, err = s.Settings()
	is.True(err != nil)
}

// The user's plays in a sim: one matched to the leader ends with as many
// rollouts as the most sampled play, one not is simmed as any other; the
// move played is matched when asked.
func TestSimExtra(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan SimUpdate, 100)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(u SimUpdate) { updates <- u }}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)

	// doug's AAEINRU at turn 7; he played 9G EAU.
	eau, err := s.MoveAt(7, "play", "9H", "EAU", "")
	is.NoErr(err)
	is.Equal(eau.Score, 10)
	exch, err := s.MoveAt(7, "exchange", "", "", "aa")
	is.NoErr(err)
	is.Equal(exch.Kind, "exchange")
	_, err = s.MoveAt(7, "play", "9H", "ZAX", "")
	is.True(err != nil) // not on the rack
	_, err = s.MoveAt(7, "exchange", "", "", "Q")
	is.True(err != nil)

	_, err = s.Sim(7, simWith(func(st *SimSettings) { st.Plies, st.Candidates, st.MaxTime, st.BestCap = 2, 3, 5, 0 }),
		[]SimExtra{{Siu: eau.Siu, Match: true}, {Siu: exch.Siu}})
	is.NoErr(err)
	var last SimUpdate
	for last = range updates {
		if !last.Running {
			break
		}
	}
	is.Equal(last.Error, "")
	most := 0
	byMove := map[string]SimPlay{}
	for _, p := range last.Plays {
		most = max(most, p.Iters)
		byMove[strings.TrimSpace(p.Move.Move)] = p
	}
	is.True(byMove["9H EAU"].Matched)
	is.Equal(byMove["9H EAU"].Iters, most)
	is.True(byMove["9G EAU"].Matched) // the move played
	ex := byMove[strings.TrimSpace(exch.Move)]
	is.True(ex.Iters > 0)
	is.True(!ex.Matched)
}

// A CGP loads as a position to go on from: no turns, its tiles and rack.
func TestLoadCGP(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("15/15/15/15/15/15/2GALE9/3WINDY7/15/15/15/15/15/15/15 AEJNOSV/ 32/16 1 lex NWL23;")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(len(v.Turns), 0)
	is.Equal(len(v.Positions[0].Tiles), 9)
	is.Equal(v.Positions[0].Rack, "AEJNOSV")
	is.Equal(v.Positions[0].Scores, []int{32, 16})
	is.True(v.Positions[0].Playing)
	is.Equal(v.Players, []string{"Player 1", "Player 2"})
	v, err = s.Play(0, "", "E3", "JAVE..N")
	is.NoErr(err)
	is.Equal(len(v.Turns), 1)
	is.Equal(v.Positions[1].Scores[0], 66)
	is.Equal(len(v.Positions[1].Last), 5)
}

// An endgame search of a position with the bag empty: updates as it goes,
// the best line (its first move the player on turn's), the other first
// moves asked for; refused with tiles in the bag.
func TestEndgame(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan EndgameUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onEndgame: func(u EndgameUpdate) { updates <- u }}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	turn := -1
	for i, p := range v.Positions {
		if p.InBag == 0 && p.Playing && p.Rack != "" {
			turn = i
			break
		}
	}
	is.True(turn > 0)
	_, err = s.Endgame(turn-1, egWith(func(st *EndgameSettings) { st.Plies = 4 }))
	is.True(err != nil) // tiles in the bag

	_, err = s.Endgame(turn, egWith(func(st *EndgameSettings) { st.Plies, st.Top, st.SolvePlayed = 6, 2, false }))
	is.NoErr(err)
	_, err = s.Moves(turn, 10, false)
	is.True(err != nil) // the engine is solving
	var last EndgameUpdate
	for last = range updates {
		if !last.Running {
			break
		}
	}
	is.Equal(last.Error, "")
	is.Equal(last.Plies, 6)
	is.True(last.Best != nil)
	is.True(len(last.Best.Steps) > 0)
	is.Equal(last.Best.Steps[0].Player, 0)
	is.True(last.Best.Steps[0].Move.Siu != "")
	is.Equal(len(last.Others), 1)
	is.True(last.Others[0].Spread <= last.Best.Spread)
	is.True(last.Others[0].Steps[0].Move.Siu != last.Best.Steps[0].Move.Siu)
	t.Logf("turn %d: best %+d exact %v depth %d: %s; spread now %+d", turn, last.Best.Spread, last.Best.Exact, last.Best.Depth, last.Best.Steps[0].Move.Move, last.Spread)
	_, err = s.Moves(turn, 10, false)
	is.NoErr(err)
}

// The move made in the game is solved too (as a game's analysis does), and
// its line marked, unless the settings say not to.
func TestEndgamePlayed(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan EndgameUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onEndgame: func(u EndgameUpdate) { updates <- u }}
	solve := func(turn int, st EndgameSettings) EndgameUpdate {
		_, err := s.Endgame(turn, st)
		is.NoErr(err)
		var last EndgameUpdate
		for last = range updates {
			if !last.Running {
				break
			}
		}
		is.Equal(last.Error, "")
		is.True(last.Best != nil)
		return last
	}
	played := func(u EndgameUpdate) []EndgameLine {
		var out []EndgameLine
		for _, l := range append([]EndgameLine{*u.Best}, u.Others...) {
			if l.Played {
				out = append(out, l)
			}
		}
		return out
	}
	// One played move is the best (doug_v_emely's turn 25), one 9 points
	// worse (noah_vs_mishu's turn 28): either way its line is found and
	// marked, once.
	for _, c := range []struct {
		gcg  string
		turn int
		best bool
	}{{"../gcgio/testdata/doug_v_emely.gcg", 25, true}, {"../gcgio/testdata/noah_vs_mishu.gcg", 28, false}} {
		v, err := s.Load(c.gcg)
		is.NoErr(err)
		u := solve(c.turn, egWith(func(st *EndgameSettings) { st.Plies = 6 }))
		pl := played(u)
		is.Equal(len(pl), 1)
		is.Equal(strings.TrimSpace(pl[0].Steps[0].Move.Move), strings.TrimSpace(v.Turns[c.turn].Move))
		is.Equal(u.Best.Played, c.best)
		if !c.best {
			is.Equal(u.Best.Spread-pl[0].Spread, 9)
			// Not asked for: not solved.
			is.Equal(len(played(solve(c.turn, egWith(func(st *EndgameSettings) { st.Plies, st.SolvePlayed = 6, false })))), 0)
		}
	}
}

// The app's engine starts with a 1 GB table for endgame searches (not the
// shell's quarter of memory, which takes seconds to clear before each
// search), unless the config sets one; an endgame's setting resizes it.
func TestEndgameTable(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	e := &Engine{cfg: cfg}
	if cfg.GetInt(config.ConfigEndgameHash) == 0 {
		quarter, _ := cfg.EndgameHashMB()
		is.Equal(e.tableMB(), min(1024, quarter))
	}
	s := &GameService{cfg: cfg, engine: e}
	ts := s.EndgameTableSizes()
	is.Equal(ts.Sizes[0], 256)
	is.Equal(ts.Default, e.tableMB())

	// A sim's endgames have their own: from 64 MB, the default by the
	// machine's memory, among the sizes.
	sim := s.SimTableSizes()
	is.Equal(sim.Sizes[0], 64)
	is.Equal(sim.Default, config.SimTableMB())
	is.True(slices.Contains(sim.Sizes, sim.Default))
	is.True(slices.Contains(sim.Sizes, 1024))
}

func TestInfer(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	done := make(chan InferUpdate, 100)
	s := &GameService{cfg: cfg, engine: engine, onInfer: func(u InferUpdate) {
		if !u.Running {
			done <- u
		}
	}}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	// Turn 0: nothing to read.
	_, err = s.Infer(0, *DefaultSettings().Infer)
	is.True(err != nil)
	// After emely's 7C GALE (turn 2), doug reads her leave.
	st := inferWith(func(st *InferSettings) { st.Budget, st.Threads = 200, 2 })
	u, err := s.Infer(2, st)
	is.NoErr(err)
	is.True(u.Running)
	is.Equal(u.Of, "7C GALE")
	r := <-done
	is.Equal(r.Error, "")
	is.True(r.Read != nil)
	is.Equal(r.Read.Kept, 3)
	is.True(r.Read.Leaves > 0)
	is.True(len(r.Top) > 0)
	is.Equal(r.Top[0].Rank, 1)
	is.True(r.Top[0].Source == "measured" || r.Top[0].Source == "imputed")
	is.True(len(r.Tiles) > 0)
	is.True(r.Pairs != nil && r.Pairs.Covered > 0.5)
	// Lookups: a leave in the read, one they can't have kept.
	ls, err := s.InferLeave(r.Top[0].Leave + " QQQQ")
	is.NoErr(err)
	is.Equal(len(ls), 2)
	is.Equal(ls[0].Rank, 1)
	is.Equal(ls[1].Dropped, "impossible")
	rk, err := s.InferRanks("", 5, "")
	is.NoErr(err)
	is.Equal(len(rk.Leaves), 5)
	rk, err = s.InferRanks(r.Top[0].Leave[:1], 3, "measured")
	is.NoErr(err)
	is.True(rk.Matched > 0 && rk.Prob > 0)
	for _, l := range rk.Leaves {
		is.Equal(l.Source, "measured")
		is.True(strings.Contains(l.Leave, r.Top[0].Leave[:1]))
	}
	// The engine's next search makes the read's leaves stale.
	_, err = s.Moves(2, 5, false)
	is.NoErr(err)
	_, err = s.InferLeave("A")
	is.True(err != nil)
}

// A sim that reads first says it's reading, then what it read; after an
// exchange, a read from leave values; with nothing to read, why not.
func TestSimRead(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan SimUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(u SimUpdate) { updates <- u }}
	sim := func(turn int, st SimSettings) (first *SimUpdate, last SimUpdate) {
		u, err := s.Sim(turn, st, nil)
		is.NoErr(err)
		first = u
		for last = range updates {
			if !last.Running {
				break
			}
		}
		return first, last
	}
	st := simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.BestCap, st.EndgameLeavesBag = 2, 5, 100, 0
		st.Infer, st.InferBudget, st.Threads = true, 100, 2
	})

	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	first, last := sim(2, st)
	is.True(first.Infer && first.Reading)
	is.True(!last.Reading)
	is.True(last.Read != nil)
	is.Equal(last.Read.Kept, 3)
	is.Equal(last.Read.Sims, 100)
	is.Equal(last.NoRead, "")

	// The first move: nothing to read, racks at random.
	_, last = sim(0, st)
	is.True(last.Read == nil)
	is.True(last.NoRead != "")

	// After the bot's exchange of four: read from leave values.
	_, err = s.Load("../gcgio/testdata/guy_vs_bot_almost_complete.gcg")
	is.NoErr(err)
	_, last = sim(2, st)
	is.True(last.Read != nil)
	is.Equal(last.Read.Kept, 3)
	is.Equal(last.Read.Sims, 0)
	is.True(last.Read.Leaves > 0)

	// The default budget, 1,000; a time alone (no budget); neither.
	_, args, err := simLine(s.mustAt(t, 2), simWith(func(st *SimSettings) { st.Infer = true }))
	is.NoErr(err)
	is.True(strings.Contains(args, " inferbudget 1000"))
	_, args, err = simLine(s.mustAt(t, 2), simWith(func(st *SimSettings) { st.Infer, st.InferBudget, st.InferTime = true, 0, 5 }))
	is.NoErr(err)
	is.True(!strings.Contains(args, "inferbudget"))
	is.True(strings.Contains(args, " infertime 5000"))
	_, _, err = simLine(s.mustAt(t, 2), simWith(func(st *SimSettings) { st.Infer, st.InferBudget = true, 0 }))
	is.True(err != nil)
}

// A sim that reads as the Inference panel does takes its settings, not the
// sim's own; without the switch, its own, whatever the panel's are.
func TestSimReadsAsInfer(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/guy_vs_bot_almost_complete.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	read := inferWith(func(r *InferSettings) {
		r.Budget, r.MaxTime, r.Tau, r.TauCap = 300, 4, 0.05, 0
		r.Iterations, r.Plays, r.Plies, r.Rounds = 50, 6, 3, 0
	})
	with := func(f func(*SimSettings)) SimSettings {
		return simWith(func(st *SimSettings) {
			st.Infer, st.UseInferSettings, st.InferBudget, st.InferTime, st.Read = true, true, 700, 9, &read
			f(st)
		})
	}
	_, args, err := simLine(s.mustAt(t, 2), with(func(*SimSettings) {}))
	is.NoErr(err)
	is.True(strings.Contains(args, " useinference inferbudget 300 infertime 4000 infertau 0.05 infertaucap 0 inferiterations 50 inferplays 6 inferplies 3 inferrounds 0"))

	// By time: no budget, whatever the panel had.
	read.ByTime = true
	_, args, err = simLine(s.mustAt(t, 2), with(func(*SimSettings) {}))
	is.NoErr(err)
	is.True(strings.Contains(args, " useinference infertime 4000 "))

	_, args, err = simLine(s.mustAt(t, 2), with(func(st *SimSettings) { st.UseInferSettings = false }))
	is.NoErr(err)
	is.True(strings.Contains(args, " useinference inferbudget 700 infertime 9000 infertaucap 0.1 inferiterations 200 inferplays 10 inferplies 2 inferrounds 6"))

	_, _, err = simLine(s.mustAt(t, 2), with(func(st *SimSettings) { st.Read = nil }))
	is.True(err != nil)
}

// A sim searches the endgames its rollouts reach from 7 in the bag (the
// default), or as many as asked, or (0) plays them out; a game analysis's
// 0 is none too, below 0 for the analyzer.
func TestSimLeafBag(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	g := s.mustAt(t, 2)
	_, args, err := simLine(g, *DefaultSettings().Sim)
	is.NoErr(err)
	is.True(strings.Contains(args, " leaves 1 leafbag 7 leafenum 1000"))
	_, args, err = simLine(g, simWith(func(st *SimSettings) { st.EndgameLeavesBag = 3 }))
	is.NoErr(err)
	is.True(strings.Contains(args, " leaves 1 leafbag 3"))
	_, args, err = simLine(g, simWith(func(st *SimSettings) { st.EndgameLeavesBag = 0 }))
	is.NoErr(err)
	is.True(strings.Contains(args, " leaves 0"))
	is.True(!strings.Contains(args, "leafbag"))
	is.Equal(analyzerLeafBag(0), -1)
	is.Equal(analyzerLeafBag(7), 7)
}

func (s *GameService) mustAt(t *testing.T, turn int) *game.Game {
	g, _, err := s.at(lookPosition, turn)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// A sim from the Inference panel's read deals from that read, not a new
// one, and only once.
func TestSimFromRead(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	reads := make(chan InferUpdate, 100)
	sims := make(chan SimUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine,
		onInfer: func(u InferUpdate) {
			if !u.Running {
				reads <- u
			}
		},
		onSim: func(u SimUpdate) {
			if !u.Running {
				sims <- u
			}
		}}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	st := simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.BestCap, st.Threads, st.LastRead, st.EndgameLeavesBag = 2, 5, 100, 2, true, 0
	})
	// No read yet.
	_, err = s.Sim(2, st, nil)
	is.True(err != nil)

	_, err = s.Infer(2, inferWith(func(st *InferSettings) { st.Budget, st.Threads = 150, 2 }))
	is.NoErr(err)
	r := <-reads
	is.True(r.Read != nil)
	// The move list (another search) between the read and the sim.
	_, err = s.Moves(2, 5, false)
	is.NoErr(err)
	_, err = s.Sim(2, st, nil)
	is.NoErr(err)
	marked := <-reads
	is.True(marked.Simmed)
	u := <-sims
	is.Equal(u.Error, "")
	is.True(u.Infer && u.Read != nil)
	// The very read: its numbers, not a new read's.
	is.Equal(*u.Read, *r.Read)
	is.True(len(u.Plays) > 0)
	// Once only.
	_, err = s.Sim(2, st, nil)
	is.True(err != nil)
}

// A read made before the rack on turn is set leaves that rack out (the
// game would deal one at random), and can't be simmed from once the rack
// is set: the position has changed.
func TestReadThenRackSet(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	reads := make(chan InferUpdate, 100)
	sims := make(chan SimUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine,
		onInfer: func(u InferUpdate) {
			if !u.Running {
				reads <- u
			}
		},
		onSim: func(u SimUpdate) {
			if !u.Running {
				sims <- u
			}
		}}
	_, err := s.New(NewGameOptions{Players: []string{"a", "b"}, Lexicon: "NWL23", Variant: "classic", Challenge: "double"})
	if err != nil {
		t.Skipf("no lexicon: %v", err)
	}
	_, err = s.SetRack(0, 0, "II")
	is.NoErr(err)
	_, err = s.Exchange(0, "", "II")
	is.NoErr(err)

	// Their rack unknown: none in the read's position, the same each time.
	g, sess, err := s.at(lookPosition, 1)
	is.NoErr(err)
	pos := readPosition(g, sess, 1)
	is.True(strings.HasPrefix(strings.Fields(pos)[1], "/"))
	g2, _, _ := s.at(lookPosition, 1)
	is.Equal(readPosition(g2, sess, 1), pos)
	_, err = s.Infer(1, inferWith(func(st *InferSettings) { st.Budget, st.Threads = 50, 2 }))
	is.NoErr(err)
	r := <-reads
	is.True(r.Read != nil)
	is.True(s.InferFresh(1))

	// The rack set: the read is stale, and a sim from it is refused here,
	// not by the engine.
	_, err = s.SetRack(1, 1, "AELNOQT")
	is.NoErr(err)
	is.True(!s.InferFresh(1))
	st := simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.BestCap, st.Threads, st.LastRead, st.EndgameLeavesBag = 2, 10, 50, 2, true, 0
	})
	_, err = s.Sim(1, st, nil)
	is.True(err != nil && strings.Contains(err.Error(), "read again"))

	// Read again: fresh, and simmed from.
	_, err = s.Infer(1, inferWith(func(st *InferSettings) { st.Budget, st.Threads = 50, 2 }))
	is.NoErr(err)
	<-reads
	is.True(s.InferFresh(1))
	_, err = s.Sim(1, st, nil)
	is.NoErr(err)
	<-reads // marked simmed
	u := <-sims
	is.Equal(u.Error, "")
	is.True(u.Read != nil && len(u.Plays) > 0)
}

// A sim's report with the engine's counts of rollouts, endgames and time
// (open-protocols' siu.md, all optional): carried to the app's update.
func TestSimReportCounts(t *testing.T) {
	is := is.New(t)
	sm := &sim{moves: map[string]GenMove{"8D.WINDY": {Siu: "8D.WINDY"}}, plies: map[string][]siuengine.SimPly{}, matched: map[string]bool{}}
	_, ok := sm.read("info sim status threshold iters 3000 rollouts 6000 time 2000 threads 8 nodes 90000 rolloutms 1500")
	is.True(!ok)
	u, ok := sm.read("info sim move 8D.WINDY score 32 leave NV wp 61.25 wpse 0.40 eq 31.5 eqse 0.2 iters 3000 " +
		"endgames 412 endgamewp 63.2 rollouttime 5120 ply1score 30.1 ply1sd 12.3 ply1bingo 8.5 ply1iters 2990")
	is.True(ok)
	is.Equal(u.Status, "threshold")
	is.Equal(u.Rollouts, 6000)
	is.Equal(u.Threads, 8)
	is.Equal(u.Ms, 2000)
	is.Equal(u.Nodes, 90000)
	is.Equal(u.RolloutMs, 1500)
	p := u.Plays[0]
	is.Equal(p.Endgames, 412)
	is.Equal(p.EndgameWin, 63.2)
	is.Equal(p.RolloutMs, 5120.0)
	is.Equal(p.Plies[0].Iters, 2990)

	// An engine that doesn't say: none.
	sm = &sim{moves: map[string]GenMove{"8D.WINDY": {Siu: "8D.WINDY"}}, plies: map[string][]siuengine.SimPly{}, matched: map[string]bool{}}
	sm.read("info sim status threshold iters 3000")
	u, ok = sm.read("info sim move 8D.WINDY score 32 leave NV wp 61.25 wpse 0.40 eq 31.5 eqse 0.2 iters 3000 ply1score 30.1 ply1sd 12.3 ply1bingo 8.5")
	is.True(ok)
	is.Equal(u.Rollouts, 0)
	is.Equal(u.Plays[0].Endgames, 0)
	is.Equal(u.Plays[0].RolloutMs, 0.0)
	is.Equal(u.Plays[0].Plies[0].Iters, 0)
	is.Equal(u.EnumJobs, 0)
	is.True(!u.Plays[0].Exact)
}

// A sim searching every endgame of the plays that empty the bag still in
// the running after its first round: how far it has got, then the plays
// it scored so.
func TestSimEnumeratedEndgames(t *testing.T) {
	is := is.New(t)
	sm := &sim{moves: map[string]GenMove{"1H.(T)INGLERS": {Siu: "1H.(T)INGLERS"}}, plies: map[string][]siuengine.SimPly{}, matched: map[string]bool{}}
	_, ok := sm.read("info progress time 3000 nodes 0 nps 0 iters 256 enumsearches 336 enumjobs 1976 enumendgames 988 enumrunning 1 enumemptying 5")
	is.True(!ok)
	u, ok := sm.read("info sim move 1H.(T)INGLERS score 80 leave - wp 41.2 wpse 4 eq 3 eqse 1 iters 128")
	is.True(ok)
	is.Equal(u.EnumSearched, 336)
	is.Equal(u.EnumJobs, 1976)
	is.Equal(u.EnumPerPlay, 988)
	is.Equal(u.EnumEmptying, 5)
	is.True(u.EnumRunning)
	is.True(!u.Plays[0].Exact)

	_, ok = sm.read("info sim status best-arm-limit iters 11376 rollouts 22752 time 99261 threads 4 enumplays 1 enumendgames 988 enumsearches 1588 enumquick 626 enumtime 90000")
	is.True(!ok)
	u, ok = sm.read("info sim move 1H.(T)INGLERS score 80 leave - wp 32.44 wpse 0 eq 67.03 eqse 0 iters 10018 endgames 10018 endgamewp 32.44 exact 1 exactendgames 988 exactlost 640 exacttied 3 exactlostpct 67.1 exacttiedpct 0.4")
	is.True(ok)
	is.True(u.Plays[0].Exact)
	is.Equal(u.Plays[0].ExactEndgames, 988)
	is.Equal(u.Plays[0].ExactLost, 640)
	is.Equal(u.Plays[0].ExactTied, 3)
	is.Equal(u.Plays[0].ExactLostPct, 67.1)
	is.Equal(u.Plays[0].Win, 32.44)
}

// The engine's info: nothing while it isn't running; once it is, what it
// calls itself and how the app runs it.
func TestEngineInfo(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	e := &Engine{cfg: cfg}
	s := &GameService{cfg: cfg, engine: e}
	info := s.EngineInfo()
	is.True(!info.Running)
	is.Equal(info.Name, "")
	is.Equal(info.App, GitVersion)

	_, err := e.get()
	is.NoErr(err)
	defer e.close()
	info = s.EngineInfo()
	is.True(info.Running)
	is.True(strings.HasPrefix(info.Name, "MacondoZig "))
	is.True(strings.HasPrefix(info.Protocol, "siu "))
	is.True(slices.Contains(info.Capabilities, "peg"))
	is.Equal(info.Path, cfg.ZigEnginePath())
	is.True(info.Pid > 0)
	is.Equal(info.TableMB, e.tableMB())
	is.True(info.Started > 0)
	is.Equal(info.Busy, "")

	is.NoErr(e.hold(errAnalyzing))
	is.Equal(s.EngineInfo().Busy, errAnalyzing.Error())
	e.release()
	e.close()
	is.True(!s.EngineInfo().Running)
}

// The lexicon a GCG's tiles fit offered first: the newest edition of the
// family with the most of them.
func TestNewestOfCommonest(t *testing.T) {
	is := is.New(t)
	is.Equal(newestOfCommonest([]string{"CGL", "RD28", "RD29"}), "RD29")
	is.Equal(newestOfCommonest([]string{"America", "CSW07", "CSW19X", "CSW21", "CSW24", "ECWL", "NWL20", "NWL23", "TWL06"}), "CSW24")
	is.Equal(newestOfCommonest([]string{"NWL20", "NWL23", "CSW24"}), "NWL23")
	is.Equal(newestOfCommonest([]string{"FRA20", "FRA24", "OSPS49", "OSPS50"}), "FRA24") // as many: the first
	is.Equal(newestOfCommonest([]string{"CGL"}), "CGL")
	is.Equal(newestOfCommonest(nil), "")
}

// A GCG that doesn't name its lexicon is read as the default, and its
// view says so; read as one chosen, or naming its own, it doesn't.
func TestLexiconDefault(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	untitled := filepath.Join(dir, "untitled.gcg")
	is.NoErr(os.WriteFile(untitled, []byte(strings.Replace(fourTurns, "#lexicon NWL20\n", "", 1)), 0o600))
	named := filepath.Join(dir, "named.gcg")
	is.NoErr(os.WriteFile(named, []byte(fourTurns), 0o600))
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load(untitled)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.True(v.LexiconDefault)
	is.Equal(v.Lexicon, s.cfg.GetString(config.ConfigDefaultLexicon))
	v, err = s.LoadAs(untitled, "CSW24")
	is.NoErr(err)
	is.True(!v.LexiconDefault)
	is.Equal(v.Lexicon, "CSW24")
	v, err = s.Load(named)
	is.NoErr(err)
	is.True(!v.LexiconDefault)
	is.Equal(v.Lexicon, "NWL20")
	v, err = s.New(NewGameOptions{Players: []string{"a", "b"}, Lexicon: "NWL23", Variant: "classic", Challenge: "double"})
	is.NoErr(err)
	is.True(!v.LexiconDefault)
}

// A sim deals the opponent the tiles of their phony taken back, until they
// play them: emely's 4B TIL(AX) comes off (turn 7), Z(AX) keeps them (turn
// 9), TEIID plays the T and an I (turn 11).
func TestSimDealsPhonyTiles(t *testing.T) {
	is := is.New(t)
	cfg := testConfig(t, true)
	s := &GameService{cfg: cfg, engine: &Engine{cfg: cfg}}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	for turns, want := range map[int]string{7: "ILT", 9: "ILT", 11: "L"} {
		g, _, err := s.at(lookPosition, turns)
		is.NoErr(err)
		cgp, _, err := simLine(g, *DefaultSettings().Sim)
		is.NoErr(err)
		racks := strings.Fields(cgp)[1]
		_, theirs, _ := strings.Cut(racks, "/")
		is.Equal(theirs, want) // the tiles known on their rack
	}
}

// A read just after a phony of theirs came off: nothing to read from it,
// but the panel names the tiles known on their rack and the play before
// whose read a two-turn read holds over; that read, asked for, holds the
// phony's tiles in every leave.
func TestInferAfterPhony(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	done := make(chan InferUpdate, 100)
	s := &GameService{cfg: cfg, engine: engine, onInfer: func(u InferUpdate) {
		if !u.Running {
			done <- u
		}
	}}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	// emely's 4B TIL(AX) came off (turn 7).
	_, err = s.Infer(7, inferWith(func(st *InferSettings) { st.Budget, st.Threads = 50, 2 }))
	is.NoErr(err)
	u := <-done
	is.True(u.NothingToRead)
	is.Equal(u.Known, "ILT")
	is.Equal(u.Earlier, "F2 VOX")
	is.True(u.Read == nil)

	_, err = s.Infer(7, inferWith(func(st *InferSettings) { st.Budget, st.Threads, st.Carry = 50, 2, 1 }))
	is.NoErr(err)
	u = <-done
	is.Equal(u.Error, "")
	is.True(!u.NothingToRead)
	is.Equal(u.Earlier, "") // a two-turn read already
	is.True(u.Read != nil && u.Read.Held)
	is.True(len(u.Top) > 0)
	for _, l := range u.Top {
		for _, c := range "ILT" {
			is.True(strings.ContainsRune(l.Leave, c)) // the phony's tiles, kept
		}
	}
}

// A Woogles game's players go by their usernames, as on Woogles; another
// game's by their names, where the record gives them.
func TestPlayerNames(t *testing.T) {
	is := is.New(t)
	cfg := testConfig(t, true)
	// The Woogles game's rule, asked of Woogles: here, of no one.
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	was := gamesource.WooglesAPI()
	gamesource.SetWooglesAPI(srv.URL)
	defer gamesource.SetWooglesAPI(was)
	b, err := os.ReadFile("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	named := strings.Replace(strings.Replace(string(b),
		"#player1 doug doug", "#player1 doug Doug Example", 1),
		"#player2 emely emely", "#player2 emely Emely Example", 1)
	dir := t.TempDir()
	for _, tc := range []struct {
		header string
		want   []string
	}{
		{"", []string{"Doug Example", "Emely Example"}},
		{"#id io.woogles AbCdEfGh\n", []string{"doug", "emely"}},
	} {
		path := filepath.Join(dir, "game.gcg")
		is.NoErr(os.WriteFile(path, []byte(tc.header+named), 0o644))
		s := &GameService{cfg: cfg, engine: &Engine{cfg: cfg}}
		v, err := s.Load(path)
		is.NoErr(err)
		is.Equal(v.Players, tc.want)
	}
}

// A sim that reads and compares sims the same plays first with the
// opponent's racks at random (the baseline, its phase), then with the
// read; with the last read too, which the sim without it leaves kept.
func TestSimCompare(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan SimUpdate, 10000)
	reads := make(chan InferUpdate, 100)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(u SimUpdate) { updates <- u },
		onInfer: func(u InferUpdate) {
			if !u.Running {
				reads <- u
			}
		}}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	run := func(st SimSettings) (sawBaseline, sawMain bool, last SimUpdate) {
		u, err := s.Sim(2, st, nil)
		is.NoErr(err)
		is.Equal(u.Phase, "baseline")
		for last = range updates {
			if last.Phase == "baseline" && len(last.Baseline.Plays) > 0 {
				sawBaseline = true
				is.Equal(len(last.Plays), 0) // the sim with the read not yet
			}
			if last.Phase == "" && len(last.Plays) > 0 {
				sawMain = true
			}
			if !last.Running {
				break
			}
		}
		return
	}
	st := simWith(func(st *SimSettings) {
		st.Plies, st.Candidates, st.BestCap, st.EndgameLeavesBag = 2, 5, 100, 0
		st.Infer, st.InferBudget, st.Threads, st.Compare = true, 100, 2, true
	})
	sawBaseline, sawMain, last := run(st)
	is.True(sawBaseline && sawMain)
	is.Equal(last.Error, "")
	is.Equal(last.Phase, "")
	is.True(last.Read != nil)
	is.True(last.Baseline != nil)
	is.Equal(len(last.Baseline.Plays), len(last.Plays))
	is.True(last.Baseline.Status != "")
	// The racks each dealt them: the read's differ from the random ones.
	is.True(len(last.Baseline.Tiles) > 0 && len(last.Tiles) > 0)
	differ := false
	base := map[string]float64{}
	for _, t := range last.Baseline.Tiles {
		base[t.Letter] = t.Chance
	}
	for _, t := range last.Tiles {
		if math.Abs(t.Chance-base[t.Letter]) > 5 {
			differ = true
		}
	}
	is.True(differ)
	// The same plays, both ways.
	same := map[string]bool{}
	for _, p := range last.Plays {
		same[p.Move.Siu] = true
	}
	for _, p := range last.Baseline.Plays {
		is.True(same[p.Move.Siu])
		is.True(p.Iters > 0)
	}

	// The Inference panel's read, kept through the sim without it.
	_, err = s.Infer(2, inferWith(func(st *InferSettings) { st.Budget, st.Threads = 150, 2 }))
	is.NoErr(err)
	r := <-reads
	st.Infer, st.LastRead = false, true
	_, _, last = run(st)
	<-reads // marked simmed
	is.Equal(last.Error, "")
	is.True(last.Read != nil)
	is.Equal(*last.Read, *r.Read)
	is.Equal(len(last.Baseline.Plays), len(last.Plays))

	// Stopped in the sim without the read: the sim with it never starts.
	stop := st.Stop
	st.LastRead, st.Infer, st.Stop = false, true, ""
	_, err = s.Sim(2, st, nil)
	is.NoErr(err)
	s.StopSim()
	for last = range updates {
		if !last.Running {
			break
		}
	}
	is.Equal(last.Phase, "baseline")
	is.Equal(last.Status, "stop")
	is.Equal(len(last.Plays), 0)

	// No read, nothing to compare: a sim like any.
	st.LastRead, st.Infer, st.Stop = false, false, stop
	u, err := s.Sim(2, st, nil)
	is.NoErr(err)
	is.True(u.Baseline == nil && u.Phase == "")
	for l := range updates {
		if !l.Running {
			break
		}
	}
}

// A file given to the app before its page asks for its game is the game
// it starts with; one given after goes to the page (an event), leaving
// the game it started with as it was.
func TestOpened(t *testing.T) {
	is := is.New(t)
	s := &GameService{initial: "argv.gcg"}
	s.Opened("dropped.gcg")
	is.Equal(s.Initial(), "dropped.gcg")
	s.Opened("later.gcg")
	is.Equal(s.Initial(), "dropped.gcg")
}
