package session

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// An OMGNums game played in a session, written as a GCG and read back.
func TestOMGNumsSession(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	s, err := New(cfg, NewGame{Players: [2]string{"Ann", "Bo"}, Variant: game.VarOMGNums, ChallengeRule: pb.ChallengeRule_VOID})
	is.NoErr(err)
	is.Equal(s.Rules().RackSize(), 8)
	is.Equal(s.History().Lexicon, "OMGNums")

	is.NoErr(s.Play(0, "123+=?×5", "8A", "1+2×?[17]=35"))
	g, err := s.At(1)
	is.NoErr(err)
	is.Equal(g.PointsFor(0), 88)
	// Not an equation.
	is.True(s.Play(1, "4567−=÷0", "C3", "5−4=7") != nil)
	is.NoErr(s.Play(1, "4567−=÷0", "C3", "50−6÷.=47"))
	g, err = s.At(2)
	is.NoErr(err)
	is.Equal(g.PointsFor(1), 76)
	is.NoErr(s.Exchange(2, "", g.RackFor(0).TilesOn()[:5].UserVisible(g.Alphabet())))

	text, err := gcgio.GameHistoryToGCG(s.History(), true)
	is.NoErr(err)
	t.Log(text)
	h, err := gcgio.ParseGCGFromReader(cfg, strings.NewReader(text))
	is.NoErr(err)
	back, err := FromHistory(cfg, h)
	is.NoErr(err)
	g, err = back.At(2)
	is.NoErr(err)
	is.Equal(g.PointsFor(0), 88)
	is.Equal(g.PointsFor(1), 76)
}
