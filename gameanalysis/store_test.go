package gameanalysis

import (
	"database/sql"
	"errors"
	"path/filepath"
	"testing"
	"time"

	"github.com/matryer/is"
	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// Summaries read each analysis's players and turn count without its
// turns, the latest first; a game moves to another batch.
func TestStoreSummaries(t *testing.T) {
	is := is.New(t)
	s, err := OpenStore(t.TempDir())
	is.NoErr(err)
	defer s.Close()

	save := func(name, batch string, p *pb.GameAnalysisResult) {
		b, err := protojson.Marshal(p)
		is.NoErr(err)
		is.NoErr(s.Save(name, batch, "a vs b", "NWL23", int(p.AnalysisVersion), "v1", b))
	}
	save("one.gcg", "club", &pb.GameAnalysisResult{
		Turns: []*pb.TurnAnalysis{{TurnNumber: 1}, {TurnNumber: 2}, {TurnNumber: 3}},
		PlayerSummaries: []*pb.PlayerSummary{
			{PlayerName: "a", TurnsPlayed: 2, MistakeIndex: 1.5, EstimatedElo: 1600},
			{PlayerName: "b", TurnsPlayed: 1},
		},
		AnalysisVersion: 3,
	})
	save("woog:two", "", &pb.GameAnalysisResult{AnalysisVersion: 3})

	sums, err := s.Summaries()
	is.NoErr(err)
	is.Equal(len(sums), 2)
	is.Equal(sums[0].Name, "woog:two")
	is.Equal(sums[0].Turns, 0)
	is.Equal(len(sums[0].Players), 0)
	one := sums[1]
	is.Equal(one.BatchName, "club")
	is.Equal(one.Lexicon, "NWL23")
	is.Equal(one.Turns, 3)
	is.Equal(len(one.Players), 2)
	is.Equal(one.Players[0].PlayerName, "a")
	is.Equal(one.Players[0].MistakeIndex, 1.5)
	is.Equal(one.Players[0].EstimatedElo, 1600.0)
	is.Equal(one.Players[1].MistakeIndex, 0.0)

	is.NoErr(s.SetBatch("woog:two", "club"))
	b, err := s.ListByBatch("club")
	is.NoErr(err)
	is.Equal(len(b), 2)
}

// An analysis an earlier Macondo made, with fields since dropped, still
// lists.
func TestStoreSummariesOld(t *testing.T) {
	is := is.New(t)
	s, err := OpenStore(t.TempDir())
	is.NoErr(err)
	defer s.Close()
	old := `{"turns":[{"turnNumber":1}],"playerSummaries":[{"playerName":"a","turnsPlayed":3,"avgSpreadLoss":8,"mistakeIndex":0.5}]}`
	is.NoErr(s.Save("old.gcg", "", "a vs b", "NWL20", 1, "v0", []byte(old)))
	is.NoErr(s.Save("broken.gcg", "", "c vs d", "NWL20", 1, "v0", []byte(`{"playerSummaries":[{"mistakeIndex":"x"}]}`)))
	sums, err := s.Summaries()
	is.NoErr(err)
	is.Equal(len(sums), 2)
	is.Equal(len(sums[0].Players), 0) // broken
	is.Equal(sums[1].Players[0].MistakeIndex, 0.5)
}

// The game is kept with its analysis; a store made before that gains the
// column, its analyses kept, with no game.
func TestStoreGCG(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	// A store as an earlier Macondo made it.
	db, err := sql.Open("sqlite", filepath.Join(dir, "analysis.db"))
	is.NoErr(err)
	_, err = db.Exec(`CREATE TABLE analyses (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT UNIQUE NOT NULL,
  batch_name TEXT NOT NULL DEFAULT '',
  player_info TEXT NOT NULL DEFAULT '',
  lexicon TEXT NOT NULL DEFAULT '',
  analysis_version INTEGER NOT NULL DEFAULT 0,
  analyzer_version TEXT NOT NULL DEFAULT '',
  result_json TEXT NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME DEFAULT CURRENT_TIMESTAMP);
INSERT INTO analyses (name, result_json) VALUES ('old.gcg', '{}');`)
	is.NoErr(err)
	is.NoErr(db.Close())

	s, err := OpenStore(dir)
	is.NoErr(err)
	defer s.Close()
	gcg, err := s.GCG("old.gcg")
	is.NoErr(err)
	is.Equal(gcg, "")
	is.NoErr(s.Save("new.gcg", "", "a vs b", "NWL23", 3, "v1", []byte("{}")))
	is.NoErr(s.SetGCG("new.gcg", "#player1 a a\n"))
	gcg, err = s.GCG("new.gcg")
	is.NoErr(err)
	is.Equal(gcg, "#player1 a a\n")
	// Saved again (analyzed again): the game kept until it's set anew.
	is.NoErr(s.Save("new.gcg", "club", "a vs b", "NWL23", 3, "v1", []byte("{}")))
	gcg, err = s.GCG("new.gcg")
	is.NoErr(err)
	is.Equal(gcg, "#player1 a a\n")
	_, err = s.GCG("missing.gcg")
	is.True(errors.Is(err, sql.ErrNoRows))
	// Opened again: the column is there.
	is.NoErr(s.Close())
	s, err = OpenStore(dir)
	is.NoErr(err)
	gcg, err = s.GCG("new.gcg")
	is.NoErr(err)
	is.Equal(gcg, "#player1 a a\n")
}

// Two handles on one store, as the app's batch and its library have
// (#738): a write isn't refused while the other reads, nor while it
// writes, but waits for it.
func TestStoreSharedHandles(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	a, err := OpenStore(dir)
	is.NoErr(err)
	defer a.Close()
	b, err := OpenStore(dir)
	is.NoErr(err)
	defer b.Close()
	is.NoErr(a.Save("one.gcg", "", "a vs b", "NWL23", 3, "v1", []byte(`{}`)))

	// a reads, the read still open: b writes.
	tx, err := a.db.Begin()
	is.NoErr(err)
	rows, err := tx.Query(`SELECT name FROM analyses`)
	is.NoErr(err)
	is.True(rows.Next())
	is.NoErr(b.Save("two.gcg", "batch", "a vs b", "NWL23", 3, "v1", []byte(`{}`)))
	rows.Close()
	is.NoErr(tx.Rollback())

	// a writes, its write not yet committed: b's write waits for it.
	tx, err = a.db.Begin()
	is.NoErr(err)
	_, err = tx.Exec(`UPDATE analyses SET batch_name = 'held' WHERE name = 'one.gcg'`)
	is.NoErr(err)
	done := make(chan error, 1)
	go func() { done <- b.SetBatch("two.gcg", "other") }()
	time.Sleep(200 * time.Millisecond)
	is.NoErr(tx.Commit())
	is.NoErr(<-done)

	sa, err := b.Get("one.gcg")
	is.NoErr(err)
	is.Equal(sa.BatchName, "held")
	sa, err = a.Get("two.gcg")
	is.NoErr(err)
	is.Equal(sa.BatchName, "other")
}
