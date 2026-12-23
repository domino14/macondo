package main

import (
	"testing"

	"github.com/matryer/is"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gameanalysis"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// A report on the games a query finds: the first analyzed first, each
// game's turns, and each player's totals over them.
func TestGamesReport(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	store, err := gameanalysis.OpenStore(dir)
	is.NoErr(err)
	save := func(name, batch string, turns []*pb.TurnAnalysis, players ...*pb.PlayerSummary) {
		p := &pb.GameAnalysisResult{PlayerSummaries: players, AnalysisVersion: gameanalysis.CurrentAnalysisVersion, Turns: turns}
		b, err := protojson.Marshal(p)
		is.NoErr(err)
		info := players[0].PlayerName + " vs " + players[1].PlayerName
		is.NoErr(store.Save(name, batch, info, "NWL23", int(p.AnalysisVersion), "v", b))
	}
	ps := func(name string, turns, small, large int, mi float64) *pb.PlayerSummary {
		return &pb.PlayerSummary{PlayerName: name, TurnsPlayed: int32(turns), OptimalMoves: int32(turns - small - large),
			SmallMistakes: int32(small), LargeMistakes: int32(large), MistakeIndex: mi, AvailableBingos: 1}
	}
	turn := &pb.TurnAnalysis{TurnNumber: 3, PlayerName: "cesar", Rack: "AEINRST", PlayedMove: "8D WINDY",
		OptimalMove: "8H RETAINS", MistakeSize: pb.MistakeSize_LARGE, OptimalIsBingo: true,
		TopSimPlays: []*pb.SimmedPlayInfo{{MoveDescription: "8H RETAINS"}}}
	save("/games/a.gcg", "club", []*pb.TurnAnalysis{turn}, ps("cesar", 12, 1, 1, 1.2), ps("ed", 12, 0, 0, 0))
	save("woog:b", "club", nil, ps("Cesar", 11, 2, 0, 0.4), ps("mack", 0, 0, 0, 0))
	save("xt:c", "", nil, ps("ann", 10, 0, 0, 0), ps("cesar", 10, 0, 0, 0))
	is.NoErr(store.Close())

	s := &GameService{cfg: config.DefaultConfig(), storeDir: dir}
	r, err := s.GamesReport(LibraryQuery{Batch: "club"})
	is.NoErr(err)
	is.Equal(r.Total, 2)
	is.Equal(len(r.Games), 2)
	g := r.Games[0]
	is.Equal(g.Name, "/games/a.gcg") // the first analyzed first
	is.Equal(g.Players, []string{"cesar", "ed"})
	is.Equal(len(g.Report.Turns), 1)
	tr := g.Report.Turns[0]
	is.Equal(tr.Turn, 2)
	is.Equal(tr.Played.Move, "8D WINDY")
	is.Equal(tr.Best.Move, "8H RETAINS")
	is.Equal(tr.Mistake, "Large")
	is.True(tr.MissedBingo)
	is.Equal(len(tr.Plays), 0) // left out

	is.Equal(len(r.Players), 2) // mack's moves weren't analyzed
	c := r.Players[0]
	is.Equal(c.Name, "cesar")
	is.Equal(c.Games, 2)
	is.Equal(c.Turns, 23)
	is.Equal(c.Small, 3)
	is.Equal(c.Large, 1)
	is.Equal(c.Optimal, 19)
	is.Equal(c.AvailableBingos, 2)
	is.Equal(c.MistakeIndex, 0.8)
	is.Equal(c.Rating, gameanalysis.EstimateELO(0.8))

	all, err := s.GamesReport(LibraryQuery{Player: "CESAR"})
	is.NoErr(err)
	is.Equal(all.Total, 3)
	is.Equal(all.Players[0].Games, 3)
}
