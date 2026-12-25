package session

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// A game lost on time ends there, the other player the winner whatever
// the scores; its GCG says so too.
func TestEndOnTime(t *testing.T) {
	is := is.New(t)
	s := load(t)
	// Cut short, the game is on: doug leads after move 5 (DONATES).
	is.NoErr(s.cut(5, 1, "DEIILTZ"))
	is.Equal(s.Turns(), 5)
	_, lost := s.EndedOnTime()
	is.True(!lost)

	// Doug, ahead, runs out of time; emely is over a little too.
	is.NoErr(s.EndOnTime(0, [2]int{110, 10}))
	h := s.History()
	is.Equal(len(h.Events), 7)
	is.Equal(h.Events[5].Type, pb.GameEvent_TIME_PENALTY)
	is.Equal(h.Events[5].PlayerIndex, uint32(1))
	is.Equal(h.Events[6].PlayerIndex, uint32(0))
	is.Equal(h.Events[6].LostScore, int32(110))
	is.Equal(h.FinalScores, []int32{148 - 110, 55 - 10})
	is.Equal(h.Winner, int32(1))
	g, err := s.At(s.Turns())
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
	p, lost := s.EndedOnTime()
	is.True(lost)
	is.Equal(p, 0)
	is.True(s.EndOnTime(1, [2]int{}) != nil) // over

	// A GCG of it loads as a game lost on time.
	rec, err := s.Record()
	is.NoErr(err)
	text, err := gcgio.GameHistoryToGCG(rec, true)
	is.NoErr(err)
	path := filepath.Join(t.TempDir(), "lost.gcg")
	is.NoErr(os.WriteFile(path, []byte(text), 0o644))
	s2, err := Load(config.DefaultConfig(), path)
	is.NoErr(err)
	p, lost = s2.EndedOnTime()
	is.True(lost)
	is.Equal(p, 0)
	g, err = s2.At(s2.Turns())
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
}

// A game over with a time penalty after it wasn't lost on time.
func TestPenaltyNotTimeLoss(t *testing.T) {
	is := is.New(t)
	s := load(t)
	g, err := s.At(s.Turns())
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
	is.NoErr(s.SetTimePenalty(1, 10))
	_, lost := s.EndedOnTime()
	is.True(!lost)
	is.True(s.EndOnTime(0, [2]int{}) != nil) // the game is over
}
