package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/session"
)

// A game analyzed: followed as it goes, the engine refused to the app's
// searches meanwhile; reported (each player, each turn with its moves'
// tiles and chances) and kept in the store, shown again from it while the
// game is as loaded; an edited game's analysis isn't kept; one player's
// moves alone; an analysis stopped.
func TestAnalyzeGame(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	dir := t.TempDir()
	gcg := filepath.Join(dir, "four.gcg")
	is.NoErr(os.WriteFile(gcg, []byte(fourTurns), 0o600))
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan AnalysisUpdate, 10000)
	leafBag := -1
	quick := func(ac *gameanalysis.AnalysisConfig) {
		ac.SimPlaysEarlyMid, ac.SimPliesEarlyMid, ac.SimStopEarlyMid, ac.SimBestPlayCap = 3, 1, 90, 50
		leafBag = ac.SimLeafBag
	}
	s := &GameService{cfg: cfg, engine: engine, storeDir: dir, tuneAnalysis: quick,
		onAnalysis: func(u AnalysisUpdate) { updates <- u }, onSim: func(SimUpdate) {}}
	until := func(f func(AnalysisUpdate) bool) AnalysisUpdate {
		t.Helper()
		timeout := time.After(2 * time.Minute)
		for {
			select {
			case u := <-updates:
				if f(u) {
					return u
				}
			case <-timeout:
				t.Fatal("no update")
			}
		}
	}
	done := func(u AnalysisUpdate) bool { return !u.Running }

	_, err := s.Load(gcg)
	is.NoErr(err)
	saved, err := s.SavedAnalysis()
	is.NoErr(err)
	is.True(saved == nil)

	u0, err := s.AnalyzeGame(analysisWith(""))
	is.NoErr(err)
	is.True(u0.Running)
	is.Equal(leafBag, 7) // endgames searched from 7 in the bag, by default
	var u AnalysisUpdate
	_, err = s.Moves(0, 5, false)
	is.Equal(err, errAnalyzing)
	turns := map[int]bool{}
	u = until(func(u AnalysisUpdate) bool {
		turns[u.Progress.Turn] = true
		return done(u)
	})
	is.Equal(u.Error, "")
	is.True(turns[0] && turns[3])
	is.Equal(len(u.Progress.Turns), 4)
	r := u.Report
	is.True(r != nil)
	is.Equal(u.Saved, gcg)
	is.Equal(len(r.Players), 2)
	is.Equal(r.Players[0].Name, "doug")
	is.Equal(r.Players[0].Turns, 2)
	is.Equal(len(r.Turns), 4)
	t0 := r.Turns[0]
	is.Equal(t0.Turn, 0)
	is.Equal(t0.Player, 0)
	is.Equal(t0.Played.Move, "8D WINDY")
	is.Equal(len(t0.Played.Tiles), 5)
	is.True(len(t0.Best.Tiles) > 0)
	is.True(len(t0.Plays) > 0)
	// Each play has its score and leave: what's left of the rack, for a
	// play through nothing.
	for _, p := range t0.Plays {
		is.True(p.Move.Kind != "play" || p.Move.Score > 0)
		is.Equal(len(p.Move.Tiles)+len(p.Move.Exchanged)+len(p.Move.Leave), len(t0.Rack))
	}
	// A sim's play says what came after it, ply by ply: the opponent's
	// reply first, its bingos as a percentage.
	is.True(len(t0.Plays[0].Plies) > 0)
	is.True(t0.Plays[0].Plies[0].Score > 0)
	for _, p := range t0.Plays[0].Plies {
		is.True(p.Bingo >= 0 && p.Bingo <= 100)
	}
	is.True(t0.Win >= 0 && t0.Win <= 100)
	is.True(t0.BestWin >= t0.Win)
	is.Equal(r.Turns[2].Played.Move, "E3 JAVE(LI)N") // through the board's tiles
	_, err = s.Moves(0, 5, false)
	is.NoErr(err) // the engine is the app's again

	// Shown again from the store.
	saved, err = s.SavedAnalysis()
	is.NoErr(err)
	is.True(saved != nil)
	is.Equal(saved.Saved, gcg)
	is.Equal(len(saved.Report.Turns), 4)
	is.Equal(saved.Report.Turns[2].Played.Move, "E3 JAVE(LI)N")
	is.Equal(saved.Report.Players[1].MistakeIndex, r.Players[1].MistakeIndex)
	is.Equal(saved.Report.Turns[0].Plays[0].Plies, t0.Plays[0].Plies) // kept with it

	// One player's moves.
	_, err = s.AnalyzeGame(analysisWith("1"))
	is.NoErr(err)
	u = until(done)
	is.Equal(len(u.Report.Turns), 2)
	is.Equal(u.Report.Turns[0].Player, 1)

	// Edited, the game's analysis isn't kept, nor the old one shown.
	_, err = s.Pass(4, "")
	is.NoErr(err)
	saved, err = s.SavedAnalysis()
	is.NoErr(err)
	is.True(saved == nil)
	_, err = s.AnalyzeGame(analysisWith("0"))
	is.NoErr(err)
	u = until(done)
	is.Equal(u.Saved, "")
	is.True(u.Report != nil)

	// Stopped.
	s.tuneAnalysis = nil
	_, err = s.AnalyzeGame(analysisWith(""))
	is.NoErr(err)
	s.StopAnalysis()
	u = until(done)
	is.True(u.Stopped)
	is.True(u.Report == nil)
	_, err = s.Moves(0, 5, false)
	is.NoErr(err)
}

// analysisWith are the default analysis settings, for a player's moves
// ("" both), on one thread.
func analysisWith(player string) AnalysisSettings {
	st := *defaultAnalysisSettings()
	st.Player, st.Threads = player, 1
	return st
}

// The default analysis settings are the analyzer's defaults (the
// endgame 14 plies and 5 minutes a turn, the pre-endgame with 1 tile,
// pessimistic); a setting out of range is refused, none taken as a
// default.
func TestAnalysisConfig(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	ac, err := s.analysisConfig(*defaultAnalysisSettings())
	is.NoErr(err)
	d := gameanalysis.DefaultAnalysisConfig()
	is.Equal(ac.EndgamePlies, 14)
	is.Equal(ac.EndgameTime, 5*time.Minute)
	is.Equal(ac.PEGTime, 5*time.Minute)
	is.Equal(ac.PEGMaxBag, 1)
	is.Equal(ac.PEGModel, "pessimistic")
	is.Equal(ac.PEGPlies, d.PEGPlies)
	is.Equal(ac.SimPlaysEarlyMid, d.SimPlaysEarlyMid)
	is.Equal(ac.SimPliesEarlyPreEndgame, d.SimPliesEarlyPreEndgame)
	is.Equal(ac.SimLeafBag, 7)
	is.True(ac.SkipPartialRacks)
	// No reads by default; a read's budget only with reads on.
	is.Equal(ac.ReadBudget, 0)

	for _, bad := range []func(*AnalysisSettings){
		func(st *AnalysisSettings) { st.PegMaxBag = 4 },
		func(st *AnalysisSettings) { st.PegMaxBag = 0 },
		func(st *AnalysisSettings) { st.PegModel = "optimistic" },
		func(st *AnalysisSettings) { st.EndgamePlies = 0 },
		func(st *AnalysisSettings) { st.EndgameMaxTime = 0 },
		func(st *AnalysisSettings) { st.PegPlies = 0 },
		func(st *AnalysisSettings) { st.SimPlaysEarlyMid = 0 },
		func(st *AnalysisSettings) { st.SimStopLate = 97 },
		func(st *AnalysisSettings) { st.Read, st.ReadBudget = true, 0 },
	} {
		st := *defaultAnalysisSettings()
		bad(&st)
		_, err := s.analysisConfig(st)
		is.True(err != nil)
	}
	st := *defaultAnalysisSettings()
	st.PegMaxBag, st.PegModel, st.PegMaxTime = 3, "practical", 1800
	ac, err = s.analysisConfig(st)
	is.NoErr(err)
	is.Equal(ac.PEGMaxBag, 3)
	is.Equal(ac.PEGModel, "practical")
	is.Equal(ac.PEGTime, 30*time.Minute)

	st = *defaultAnalysisSettings()
	st.Read = true
	ac, err = s.analysisConfig(st)
	is.NoErr(err)
	is.Equal(ac.ReadBudget, 1000)
}

// An analysis writes a play with the letters it plays through; a move is
// made from dots in their place. Older analyses wrote the dots.
func TestDotPlaythrough(t *testing.T) {
	ld, err := tilemapping.EnglishLetterDistribution(testConfig(t, false).WGLConfig())
	if err != nil {
		t.Fatal(err)
	}
	alph := ld.TileMapping()
	for _, tc := range []struct{ in, want string }{
		{"(CAR)AT", "...AT"},
		{"...AT", "...AT"},
		{"B(OO)K(S)", "B..K."},
		{"QUIRE", "QUIRE"},
		{"(c)AT", ".AT"},
	} {
		got, ok := dotPlaythrough(tc.in, alph)
		if !ok || got != tc.want {
			t.Errorf("dotPlaythrough(%q) = %q, %v; want %q", tc.in, got, ok, tc.want)
		}
	}
	if _, ok := dotPlaythrough("(CAR", alph); ok {
		t.Error("an unclosed parenthesis was read")
	}
}

// An endgame turn's line in the report is read on the board move by move,
// as the endgame panel's: each move with its tiles, the players taking
// turns. Without the game at the turn, the moves are as written.
func TestReportLine(t *testing.T) {
	is := is.New(t)
	cfg := testConfig(t, true)
	h, err := gcgio.ParseGCG(cfg, "../gameanalysis/testdata/one_tile_endgame.gcg")
	is.NoErr(err)
	sess, err := session.FromHistory(cfg, h)
	is.NoErr(err)
	const turn = 26
	g, err := sess.At(turn)
	is.NoErr(err)
	is.Equal(g.Bag().TilesRemaining(), 0)
	// The game's own moves from the turn on are a line to read.
	pv := &pb.EndgameVariation{FinalSpread: 7}
	c := g.Copy()
	for i := turn; i < len(h.Events); i++ {
		e := h.Events[i]
		if e.Type != pb.GameEvent_TILE_PLACEMENT_MOVE && e.Type != pb.GameEvent_PASS {
			break
		}
		m, err := game.MoveFromEvent(e, c.Alphabet(), c.Board())
		is.NoErr(err)
		pv.Moves = append(pv.Moves, &pb.EndgameMove{
			MoveDescription: strings.TrimSpace(c.Board().MoveDescriptionWithPlaythrough(m)),
			Score:           int32(m.Score()), IsEstimated: len(pv.Moves) >= 1,
		})
		is.NoErr(c.PlayMove(m, false, 0))
	}
	is.True(len(pv.Moves) >= 2)

	l := reportLine(g, pv)
	is.Equal(l.Spread, 7)
	is.Equal(len(l.Steps), len(pv.Moves))
	for i, s := range l.Steps {
		is.Equal(s.Player, i%2)
		is.Equal(s.Searched, i == 0)
		is.Equal(s.Move.Move, pv.Moves[i].MoveDescription)
		is.Equal(s.Move.Score, int(pv.Moves[i].Score))
		is.True(s.Move.Siu != "") // read on the board: it can be shown
	}

	l = reportLine(nil, pv)
	is.Equal(l.Steps[0].Move.Move, pv.Moves[0].MoveDescription)
	is.Equal(l.Steps[0].Move.Siu, "")
}

// A saved sim turn's plays come to the report with what the sim knew of
// them: an exact play's endgames, and another's rollouts that reached an
// endgame and their time.
func TestReportPlayStats(t *testing.T) {
	is := is.New(t)
	tr := turnReport(&pb.TurnAnalysis{
		TurnNumber: 1,
		TopSimPlays: []*pb.SimmedPlayInfo{
			{MoveDescription: "8K (Z)ES(T)Y", WinProb: 0.5, Iterations: 12620, EndgameRollouts: 12620, EndgameWinProb: 0.5,
				Exact: true, ExactEndgames: 988, ExactLost: 640, ExactTied: 3, ExactLossProb: 0.671, ExactTieProb: 0.004},
			{MoveDescription: "10J X(I)S", WinProb: 0.4, Iterations: 10008, EndgameRollouts: 5000, EndgameWinProb: 0.25, RolloutMs: 2000,
				PlyStats: []*pb.PlyStats{{Ply: 1, ScoreMean: 30, BingoPct: 0.1, Rollouts: 10008}}},
		},
	}, nil)
	is.Equal(len(tr.Plays), 2)
	x := tr.Plays[0]
	is.True(x.Exact)
	is.Equal(x.ExactEndgames, 988)
	is.Equal(x.ExactLost, 640)
	is.Equal(x.ExactTied, 3)
	is.True(x.ExactLostPct > 67.09 && x.ExactLostPct < 67.11) // a %, as the live sim's
	r := tr.Plays[1]
	is.True(!r.Exact)
	is.Equal(r.Endgames, 5000)
	is.Equal(r.EndgameWin, 25.0)
	is.Equal(r.RolloutMs, 2000.0)
	is.Equal(r.Plies[0].Bingo, 10.0)
}

// A pre-endgame's turn says how its search went, and each play's orders of
// the bag: their results (a sure one's chances from its result, as in an
// analysis saved before it kept them), the record added up from them when
// the analysis has none, and the play's results by the tile it draws.
func TestReportPeg(t *testing.T) {
	is := is.New(t)
	tr := turnReport(&pb.TurnAnalysis{
		TurnNumber: 1, Phase: pb.GamePhase_PHASE_PREENDGAME,
		PegDepth: 2, PegPlies: 5, PegStatus: "movetime", PegEndgames: 512, PegMs: 2001, PegOrderings: 3, PegModel: "pessimistic",
		TopPegPlays: []*pb.PEGPlayInfo{
			{MoveDescription: "pass", WinProb: 2.0 / 3, Outcomes: []*pb.PEGOutcomeInfo{
				{Tiles: "A", Outcome: pb.PEGOutcomeType_PEG_OUTCOME_WIN, Count: 2},
				{Tiles: "E", Outcome: pb.PEGOutcomeType_PEG_OUTCOME_LOSS, Count: 1},
			}},
			{MoveDescription: "pass", WinProb: 0.5, Wins: 1, Losses: 1, Draws: 1, Outcomes: []*pb.PEGOutcomeInfo{
				{Tiles: "A", Outcome: pb.PEGOutcomeType_PEG_OUTCOME_MIXED, Count: 2, Win: 0.5, Loss: 0.5},
				{Tiles: "E", Outcome: pb.PEGOutcomeType_PEG_OUTCOME_DRAW, Count: 1},
			}},
		},
	}, nil)
	is.Equal(tr.Phase, "pre-endgame")
	is.Equal(*tr.Peg, ReportPeg{Depth: 2, Plies: 5, Status: "movetime", Endgames: 512, Ms: 2001, Orderings: 3, Model: "pessimistic"})
	p := tr.Plays[0]
	is.Equal([]float64{p.Wins, p.Draws, p.Losses}, []float64{2, 0, 1})
	is.Equal(len(p.Outcomes), 2)
	is.Equal(p.Outcomes[0], PegOutcome{Then: "A", Result: "win", Win: 1, Count: 2, Draw: "A"}) // a pass draws nothing
	is.Equal(p.Outcomes[1].Result, "loss")
	q := tr.Plays[1]
	is.Equal([]float64{q.Wins, q.Draws, q.Losses}, []float64{1, 1, 1}) // the analysis's
	is.Equal(q.Outcomes[0].Result, "mixed")
	is.Equal(q.Outcomes[0].Win, 0.5)
	is.Equal(q.Outcomes[1].Tie, 1.0)

	// No search kept (an older analysis): no account of it.
	is.True(turnReport(&pb.TurnAnalysis{TurnNumber: 1, Phase: pb.GamePhase_PHASE_PREENDGAME}, nil).Peg == nil)
}

// testConfig is the default configuration, its data in the repository's
// data folder if MACONDO_DATA_PATH doesn't say where (the letter
// distributions are checked in). With lexica, a test that needs them
// runs; without (as in CI), it's skipped.
func testConfig(t *testing.T, lexica bool) *config.Config {
	t.Helper()
	cfg := config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		cfg.Set(config.ConfigDataPath, "../data")
	}
	if lexica {
		kwgs, _ := filepath.Glob(filepath.Join(cfg.GetString(config.ConfigDataPath), "lexica", "gaddag", "*.kwg"))
		if len(kwgs) == 0 {
			t.Skip("no lexica in the data folder (set MACONDO_DATA_PATH)")
		}
	}
	return cfg
}

// The report says whether the analysis read, and of each sim's turn what
// its read found, or why it read none, from the saved analysis.
func TestReportReads(t *testing.T) {
	is := is.New(t)
	p := &pb.GameAnalysisResult{ReadBudget: 1000, Turns: []*pb.TurnAnalysis{
		{TurnNumber: 0, ReadSkipped: "NoLastMove"},
		{TurnNumber: 1, SimRead: true, ReadLeaves: 2998, ReadBits: 7.02},
	}}
	r := report(p, nil, nil, time.Time{})
	is.Equal(r.ReadBudget, 1000)
	is.True(!r.Turns[0].Read)
	is.Equal(r.Turns[0].NoRead, "There's no play to read: the opponent hasn't moved.")
	is.True(r.Turns[1].Read)
	is.Equal(r.Turns[1].ReadLeaves, 2998)
	is.Equal(r.Turns[1].ReadBits, 7.02)
	is.Equal(r.Turns[1].NoRead, "")
}
