package turnplayer

import (
	"testing"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/matryer/is"
	"github.com/stretchr/testify/assert"
)

var DefaultConfig = config.DefaultConfig()

func compareCrossScores(t *testing.T, b1 *board.GameBoard, b2 *board.GameBoard) {
	dim := b1.Dim()
	for r := 0; r < dim; r++ {
		for c := 0; c < dim; c++ {
			for _, d := range []board.BoardDirection{board.HorizontalDirection, board.VerticalDirection} {
				assert.Equal(t, b2.GetCrossScore(r, c, d), b1.GetCrossScore(r, c, d), "row %d col %d dir %d", r, c, d)
			}
		}
	}
}

type testMove struct {
	coords string
	word   string
	rack   string
	score  int
}

// Each move scores what it should, and the cross-scores the game updates
// move by move are those worked out from scratch on the board.
func TestScoresAndCrossScores(t *testing.T) {
	is := is.New(t)
	opts := &GameOptions{
		ChallengeRule: pb.ChallengeRule_SINGLE,
	}
	players := []*pb.PlayerInfo{
		{Nickname: "JD", RealName: "Jesse"},
		{Nickname: "cesar", RealName: "César"},
	}
	rules, err := game.NewBasicGameRules(
		DefaultConfig, "America", board.CrosswordGameLayout, "english", "")
	is.NoErr(err)

	var testCases = []testMove{
		{"8D", "QWERTY", "QWERTYU", 62},
		{"H8", "TAEL", "TAELABC", 4},
		{"D7", "EQUALITY", "EUALITY", 90},
		{"E10", "MINE", "MINEFHI", 24},
		{"C13", "AB", "ABIIOOO", 21},
	}

	g, err := BaseTurnPlayerFromRules(opts, players, rules)
	is.NoErr(err)
	for _, tc := range testCases {
		is.NoErr(g.SetCurrentRack(tc.rack))
		m, err := g.NewPlacementMove(g.PlayerOnTurn(), tc.coords, tc.word, false)
		is.NoErr(err)
		is.NoErr(g.PlayMove(m, true, 0))
		assert.Equal(t, tc.score, m.Score())
		fresh := g.Board().Copy()
		fresh.GenAllCrossScores(rules.LetterDistribution())
		compareCrossScores(t, g.Board(), fresh)
	}
}
