package gameanalysis

import (
	"testing"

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
