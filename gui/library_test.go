package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The library lists the store's games, a page at a time, by batch, player
// or text; its batches and players with their average mistake index; a
// player's games, the first first; a game deleted.
func TestLibrary(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	store, err := gameanalysis.OpenStore(dir)
	is.NoErr(err)
	save := func(name, batch string, players ...*pb.PlayerSummary) {
		p := &pb.GameAnalysisResult{PlayerSummaries: players, AnalysisVersion: gameanalysis.CurrentAnalysisVersion,
			Turns: []*pb.TurnAnalysis{{TurnNumber: 1}}}
		b, err := protojson.Marshal(p)
		is.NoErr(err)
		info := players[0].PlayerName + " vs " + players[1].PlayerName
		is.NoErr(store.Save(name, batch, info, "NWL23", int(p.AnalysisVersion), "v", b))
	}
	ps := func(name string, turns int, mi float64) *pb.PlayerSummary {
		return &pb.PlayerSummary{PlayerName: name, TurnsPlayed: int32(turns), MistakeIndex: mi, EstimatedElo: 2000}
	}
	save("/games/a.gcg", "club", ps("cesar", 12, 2), ps("ed", 12, 4))
	save("woog:b", "club", ps("Cesar", 11, 1), ps("mack", 0, 0)) // only cesar's moves
	save("xt:c", "", ps("ann", 10, 3), ps("cesar", 10, 3))
	is.NoErr(store.Close())

	s := &GameService{cfg: config.DefaultConfig(), storeDir: dir}
	lib, err := s.Library(LibraryQuery{})
	is.NoErr(err)
	is.Equal(lib.Total, 3)
	is.Equal(lib.All, 3)
	is.Equal(lib.Games[0].Name, "xt:c") // the latest first
	is.Equal(len(lib.Batches), 1)
	club := lib.Batches[0]
	is.Equal(club.Name, "club")
	is.Equal(club.Games, 2)
	is.Equal(club.Players[0].Name, "Cesar") // two games, named as the latest names them
	is.Equal(club.Players[0].Games, 2)
	is.Equal(club.Players[0].MistakeIndex, 1.5)
	is.Equal(club.Players[0].Rating, gameanalysis.EstimateELO(1.5))
	is.Equal(len(club.Players), 2) // mack's moves weren't analyzed
	is.Equal(lib.Players[0], PlayerCount{Name: "cesar", Games: 3})

	page, err := s.Library(LibraryQuery{Size: 2, Page: 1})
	is.NoErr(err)
	is.Equal(page.Pages, 2)
	is.Equal(len(page.Games), 1)
	is.Equal(page.Games[0].Name, "/games/a.gcg")

	byBatch, err := s.Library(LibraryQuery{Batch: "club"})
	is.NoErr(err)
	is.Equal(byBatch.Total, 2)
	byPlayer, err := s.Library(LibraryQuery{Player: "ED"})
	is.NoErr(err)
	is.Equal(byPlayer.Total, 1)
	byText, err := s.Library(LibraryQuery{Text: "Mack"})
	is.NoErr(err)
	is.Equal(byText.Total, 1)
	is.Equal(byText.Games[0].Name, "woog:b")

	h, err := s.PlayerHistory("CESAR")
	is.NoErr(err)
	is.Equal(len(h.Games), 3)
	is.Equal(h.Games[0].Name, "/games/a.gcg")
	is.Equal(h.Games[0].Opponent, "ed")
	is.Equal(h.Games[2].Opponent, "ann")
	is.Equal(h.MistakeIndex, 2.0)

	is.NoErr(s.DeleteAnalysis("woog:b"))
	lib, err = s.Library(LibraryQuery{})
	is.NoErr(err)
	is.Equal(lib.Total, 2)

	// A batch deleted, its games kept, in no batch; or with them.
	is.NoErr(s.DeleteBatch("club", false))
	lib, err = s.Library(LibraryQuery{})
	is.NoErr(err)
	is.Equal(lib.Total, 2)
	is.Equal(len(lib.Batches), 0)
	is.True(s.DeleteBatch("club", false) != nil) // no batch of that name now
	store, err = gameanalysis.OpenStore(dir)
	is.NoErr(err)
	is.NoErr(store.SetBatch("xt:c", "test run"))
	is.NoErr(store.Close())
	is.NoErr(s.DeleteBatch("test run", true))
	lib, err = s.Library(LibraryQuery{})
	is.NoErr(err)
	is.Equal(lib.Total, 1)
	is.Equal(lib.Games[0].Name, "/games/a.gcg")
}

// A batch's games listed: each player's moves, and how many the record
// gives the whole rack of; the lexicon each is read as, from its record or,
// where it names none, the batch's (and those it could be); a game that
// won't load says why.
func TestBatchGames(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	is.NoErr(os.WriteFile(filepath.Join(dir, "whole.gcg"), []byte(fourTurns), 0o600))
	// From a scoresheet: emely's racks only the tiles she played.
	sheet := strings.NewReplacer("ADEEGIL 7C", "AEGL 7C", "DEILOVX F2", "OVX F2").Replace(fourTurns)
	is.NoErr(os.WriteFile(filepath.Join(dir, "sheet.gcg"), []byte(sheet), 0o600))
	// Its lexicon not named.
	is.NoErr(os.WriteFile(filepath.Join(dir, "untitled.gcg"), []byte(strings.Replace(fourTurns, "#lexicon NWL20\n", "", 1)), 0o600))
	s := &GameService{cfg: config.DefaultConfig(), storeDir: dir}
	list, err := s.BatchGames([]string{dir, filepath.Join(dir, "missing.gcg")}, "")
	is.NoErr(err)
	is.Equal(len(list), 4)
	if list[0].Error != "" {
		t.Skipf("no lexicon data: %s", list[0].Error)
	}
	is.Equal(filepath.Base(list[0].Source), "sheet.gcg")
	is.Equal(list[0].Players, [2]string{"doug", "emely"})
	is.Equal(list[0].Moves, [2]int{2, 2})
	is.Equal(list[0].Whole, [2]int{2, 0})
	is.Equal(list[0].Error, "")
	is.Equal(list[0].Lexicon, "NWL20")
	is.True(list[0].Named)
	is.Equal(len(list[0].Lexica), 0)
	untitled := list[1]
	is.Equal(filepath.Base(untitled.Source), "untitled.gcg")
	is.True(!untitled.Named)
	is.Equal(untitled.Lexicon, s.cfg.GetString(config.ConfigDefaultLexicon)) // the app's default
	is.True(slices.Contains(untitled.Lexica, "CSW24"))                       // English tiles
	is.True(untitled.Pick != "")
	is.Equal(filepath.Base(list[2].Source), "whole.gcg")
	is.Equal(list[2].Whole, [2]int{2, 2})
	is.True(list[3].Error != "")
	is.Equal(len(s.batchLoaded), 3) // for the batch started next

	// Read as the batch's lexicon, where the record names none.
	list, err = s.BatchGames([]string{dir}, "CSW24")
	is.NoErr(err)
	is.Equal(list[1].Lexicon, "CSW24")
	is.Equal(list[0].Lexicon, "NWL20") // its record's
	is.Equal(s.batchLoaded[list[1].Source].lexicon, "CSW24")
}

// A batch analyzes a folder's games and a game that won't load, keeping
// those analyzed in the library in the batch; run again, the games
// analyzed are kept as they are (and join the new batch), or analyzed
// again if asked; only one player's moves; stopped.
func TestBatch(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	dir := t.TempDir()
	games := filepath.Join(dir, "games")
	is.NoErr(os.MkdirAll(games, 0o755))
	is.NoErr(os.WriteFile(filepath.Join(games, "one.gcg"), []byte(fourTurns), 0o600))
	two := strings.Replace(fourTurns, "+39 55", "+39 55\n#note the same game, another file", 1)
	is.NoErr(os.WriteFile(filepath.Join(games, "two.gcg"), []byte(two), 0o600))
	missing := filepath.Join(dir, "missing.gcg")

	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan BatchUpdate, 10000)
	quick := func(ac *gameanalysis.AnalysisConfig) {
		ac.SimPlaysEarlyMid, ac.SimPliesEarlyMid, ac.SimStopEarlyMid, ac.SimBestPlayCap = 3, 1, 90, 50
	}
	s := &GameService{cfg: cfg, engine: engine, storeDir: dir, tuneAnalysis: quick,
		onBatch: func(u BatchUpdate) { updates <- u }, onSim: func(SimUpdate) {}, onAnalysis: func(AnalysisUpdate) {}}
	done := func() BatchUpdate {
		t.Helper()
		timeout := time.After(3 * time.Minute)
		for {
			select {
			case u := <-updates:
				if !u.Running {
					return u
				}
			case <-timeout:
				t.Fatal("the batch didn't end")
			}
		}
	}

	_, err := s.Load(filepath.Join(games, "one.gcg"))
	is.NoErr(err)
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "club", Sources: []string{"  ", "# a comment"}})
	is.True(err != nil) // no games
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: " ", Sources: []string{games}})
	is.True(err != nil) // no name
	// A game that isn't there fails alone.
	u0, err := s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "club", Sources: []string{games, missing}, Threads: 1})
	is.NoErr(err)
	is.True(u0.Running)
	is.Equal(u0.Total, 3)
	_, err = s.Moves(0, 5, false)
	is.Equal(err, errBatch)
	u := done()
	is.True(!u.Stopped)
	is.Equal(len(u.Games), 3)
	is.Equal(u.Games[0].Outcome, "analyzed")
	is.Equal(u.Games[0].Players, "doug vs emely")
	is.Equal(u.Games[1].Outcome, "analyzed")
	is.Equal(u.Games[2].Outcome, "failed")
	is.True(u.Games[2].Error != "")
	lib, err := s.Library(LibraryQuery{Batch: "club"})
	is.NoErr(err)
	is.Equal(lib.Total, 2)
	is.Equal(lib.Games[0].Players[0].Turns, 2)
	_, err = s.Moves(0, 5, false)
	is.True(err != errBatch) // the engine is the app's again

	// Again: kept as they are, in the new batch.
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "again", Sources: []string{filepath.Join(games, "one.gcg")}, Threads: 1})
	is.NoErr(err)
	u = done()
	is.Equal(u.Games[0].Outcome, "kept")
	lib, err = s.Library(LibraryQuery{Batch: "again"})
	is.NoErr(err)
	is.Equal(lib.Total, 1)

	// A batch that reads analyzes a game analyzed without reads again, and
	// its analysis, which read, answers a batch that doesn't.
	reads := *defaultAnalysisSettings()
	reads.Read, reads.ReadBudget = true, 50
	_, err = s.StartBatch(BatchSettings{Analysis: reads, Name: "reads", Sources: []string{filepath.Join(games, "one.gcg")}, Threads: 1})
	is.NoErr(err)
	u = done()
	is.Equal(u.Games[0].Outcome, "analyzed")
	_, err = s.StartBatch(BatchSettings{Analysis: reads, Name: "reads again", Sources: []string{filepath.Join(games, "one.gcg")}, Threads: 1})
	is.NoErr(err)
	u = done()
	is.Equal(u.Games[0].Outcome, "kept")
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "no reads", Sources: []string{filepath.Join(games, "one.gcg")}, Threads: 1})
	is.NoErr(err)
	u = done()
	is.Equal(u.Games[0].Outcome, "kept")

	// One player's moves, analyzed again.
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "emely", Sources: []string{filepath.Join(games, "one.gcg")}, Player: "Emely", Again: true, Threads: 1})
	is.NoErr(err)
	u = done()
	is.Equal(u.Games[0].Outcome, "analyzed")
	h, err := s.PlayerHistory("doug")
	is.NoErr(err)
	is.Equal(len(h.Games), 1) // two.gcg's; one.gcg's has only emely's now

	// One player's moves, but both players' in a game chosen, as listed.
	one := filepath.Join(games, "one.gcg")
	_, err = s.BatchGames([]string{one}, "")
	is.NoErr(err)
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "both", Sources: []string{one}, Player: "Emely", Both: []string{one}, Again: true, Threads: 1})
	is.NoErr(err)
	u = done()
	is.Equal(u.Games[0].Outcome, "analyzed")
	h, err = s.PlayerHistory("doug")
	is.NoErr(err)
	is.Equal(len(h.Games), 2)
	is.Equal(len(s.batchLoaded), 0) // taken by the batch

	// Stopped: the game under way isn't kept.
	s.tuneAnalysis = nil
	_, err = s.StartBatch(BatchSettings{Analysis: *defaultAnalysisSettings(), Name: "stopped", Sources: []string{games}, Again: true, Threads: 1})
	is.NoErr(err)
	s.StopBatch()
	u = done()
	is.True(u.Stopped)
	lib, err = s.Library(LibraryQuery{Batch: "stopped"})
	is.NoErr(err)
	is.Equal(lib.Total, 0)
}

// The library keeps the game with its analysis: its file deleted, it's
// opened from that copy, said so, with its analysis; a file that's there
// is read as ever, and one never analyzed fails as ever.
func TestLibraryCopy(t *testing.T) {
	is := is.New(t)
	cfg := testConfig(t, true)
	dir := t.TempDir()
	path := filepath.Join(dir, "downloaded.gcg")
	is.NoErr(os.WriteFile(path, []byte(fourTurns), 0o600))
	s := &GameService{cfg: cfg, engine: &Engine{cfg: cfg}, storeDir: dir}
	v, err := s.Load(path)
	is.NoErr(err)
	is.Equal(v.Copy, "")
	h := s.game.History()
	p := &pb.GameAnalysisResult{AnalysisVersion: int32(gameanalysis.CurrentAnalysisVersion),
		PlayerSummaries: []*pb.PlayerSummary{{PlayerName: "doug", TurnsPlayed: 2}, {PlayerName: "emely", TurnsPlayed: 2}}}
	is.NoErr(s.saveAnalysis(gamesource.Name(path), h, p))

	is.NoErr(os.Remove(path))
	v, err = s.Load(path)
	is.NoErr(err)
	is.True(strings.Contains(v.Copy, "is gone"))
	is.Equal(v.Source, path)
	is.Equal(len(v.Turns), len(h.Events))
	a, err := s.SavedAnalysis()
	is.NoErr(err)
	is.True(a != nil && a.Report != nil)

	_, err = s.Load(filepath.Join(dir, "never.gcg"))
	is.True(err != nil)
}
