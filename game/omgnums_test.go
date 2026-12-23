package game

import (
	"strings"
	"testing"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

func omgnumsGame(t *testing.T) *Game {
	t.Helper()
	rules, err := NewBasicGameRules(DefaultConfig, "", "", "", VarOMGNums)
	if err != nil {
		t.Fatal(err)
	}
	g, err := NewGame(rules, []*pb.PlayerInfo{
		{Nickname: "p1", RealName: "Player 1"},
		{Nickname: "p2", RealName: "Player 2"},
	})
	if err != nil {
		t.Fatal(err)
	}
	g.StartGame()
	g.SetChallengeRule(pb.ChallengeRule_VOID)
	return g
}

func TestOMGNumsRules(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	is.Equal(g.RackSize(), 8)
	is.Equal(int(g.RackFor(0).NumTiles()), 8)
	is.Equal(g.Rules().ExchangeLimit(), 5)
	is.Equal(g.Rules().LexiconName(), "OMGNums")
	is.Equal(g.Board().GetBonus(7, 7), g.Board().GetBonus(1, 5)) // the star: a triple letter
}

func TestOMGNumsBingo(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	is.NoErr(g.SetRackFor(0, tilemapping.RackFromString("123+=?×5", g.Alphabet())))
	// The engine's best first play (zigcore/src/omgnums/engine.zig): all
	// eight tiles, the blank as 17.
	m, err := g.CreateAndScorePlacementMove("8A", "1+2×?[17]=35", g.RackFor(0).String(), false)
	is.NoErr(err)
	is.Equal(m.Score(), 88)
	is.Equal(m.TilesPlayed(), 8)
	is.NoErr(g.PlayMove(m, true, 0))
	is.Equal(g.PointsFor(0), 88)
	is.Equal(int(g.RackFor(0).NumTiles()), 8)
	is.Equal(g.history.Events[0].IsBingo, true)
}

func TestOMGNumsEquationsChecked(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	is.NoErr(g.SetRackFor(0, tilemapping.RackFromString("1234+==×", g.Alphabet())))
	m, err := g.CreateAndScorePlacementMove("8E", "1+2=4", g.RackFor(0).String(), false)
	is.NoErr(err)
	is.True(g.PlayMove(m, true, 0) != nil)
	m, err = g.CreateAndScorePlacementMove("8E", "1+2=3", g.RackFor(0).String(), false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
}

func TestOMGNumsChoiceTile(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	is.NoErr(g.SetRackFor(0, tilemapping.RackFromString("12±3=456", g.Alphabet())))
	// The ± played as +: ⊕ on the board, off the rack as the ±.
	m, err := g.CreateAndScorePlacementMove("8E", "1⊕2=3", g.RackFor(0).String(), false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
	is.Equal(m.Leave().UserVisible(g.Alphabet()), "456")
	// The rack it was played from holds the ±, not the ⊕.
	is.Equal(m.FullRack(), "123456=±")
	is.Equal(g.History().Events[0].Rack, "123456=±")
}

func TestOMGNumsExchangeAtMostTheBag(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	// Leave six tiles in the bag.
	tiles := g.Bag().Tiles()
	is.NoErr(g.Bag().RemoveTiles(append([]tilemapping.MachineLetter(nil), tiles[:len(tiles)-6]...)))
	rack := g.RackFor(0).TilesOn()
	_, err := g.ValidateMove(move.NewExchangeMove(rack[:7], rack[7:], g.Alphabet()))
	is.True(err != nil)
	_, err = g.ValidateMove(move.NewExchangeMove(rack[:6], rack[6:], g.Alphabet()))
	is.NoErr(err)
}

func TestOMGNumsGoingOut(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	is.NoErr(g.SetRacksForBoth([]*tilemapping.Rack{
		tilemapping.RackFromString("1+2=3", g.Alphabet()),
		tilemapping.RackFromString("[19]5", g.Alphabet()),
	}))
	// Empty the bag: the play goes out.
	is.NoErr(g.Bag().RemoveTiles(append([]tilemapping.MachineLetter(nil), g.Bag().Tiles()...)))
	m, err := g.CreateAndScorePlacementMove("8D", "1+2=3", g.RackFor(0).String(), false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
	// [19] and 5 are worth 7 and 2: to the player going out, and from the
	// other.
	is.Equal(g.PointsFor(0), m.Score()+9)
	is.Equal(g.PointsFor(1), -9)
	n := len(g.history.Events)
	is.Equal(g.history.Events[n-2].Type, pb.GameEvent_END_RACK_PTS)
	is.Equal(g.history.Events[n-2].EndRackPoints, int32(9))
	is.Equal(g.history.Events[n-1].Type, pb.GameEvent_END_RACK_PENALTY)
	is.Equal(g.history.Events[n-1].LostScore, int32(9))
	is.Equal(g.history.FinalScores, []int32{int32(m.Score() + 9), -9})

	// Replayed from its history, the game ends the same.
	is.NoErr(g.PlayToTurn(len(g.history.Events)))
	is.Equal(g.PointsFor(0), m.Score()+9)
	is.Equal(g.PointsFor(1), -9)
}

// The move that led to a position, in its CGP's lm, writes a blank on a
// tile without case as SIU moves do (?8, ?[15]), not bracketed as a board
// row's: the engine refused [?8] (unknown-letter).
func TestOMGNumsLastMoveCGP(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	is.NoErr(g.SetRackFor(0, tilemapping.RackFromString("??17+÷=±", g.Alphabet())))
	m, err := g.CreateAndScorePlacementMove("H8", "7=⊖?8÷1+?[15]", g.RackFor(0).String(), false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
	is.True(strings.Contains(g.ToCGP(true), " lm H8.7=⊖?8÷1+?[15] 85;"))
}

func passTimes(t *testing.T, g *Game, n int) {
	t.Helper()
	for range n {
		m := move.NewPassMove(g.RackFor(g.PlayerOnTurn()).TilesOn(), g.Alphabet())
		if err := g.PlayMove(m, true, 0); err != nil {
			t.Fatal(err)
		}
	}
}

// Six scoreless turns end the game only once a play is on the board.
func TestOMGNumsScorelessTurnsBeforeOpening(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	passTimes(t, g, 7)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	is.Equal(g.PointsFor(0), 0)
	is.Equal(g.PointsFor(1), 0)

	// Replayed from its history, it still goes on.
	is.NoErr(g.PlayToTurn(len(g.history.Events)))
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	is.Equal(g.PlayerOnTurn(), 1)

	is.NoErr(g.SetRackFor(1, tilemapping.RackFromString("1234+==×", g.Alphabet())))
	m, err := g.CreateAndScorePlacementMove("8E", "1+2=3", g.RackFor(1).String(), false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
	// The turns before the opening play don't count.
	passTimes(t, g, 5)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	passTimes(t, g, 1)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
}

// An opening play challenged off leaves the game unopened.
func TestOMGNumsOpeningChallengedOff(t *testing.T) {
	is := is.New(t)
	g := omgnumsGame(t)
	g.SetBackupMode(InteractiveGameplayMode)
	g.SetChallengeRule(pb.ChallengeRule_DOUBLE)
	passTimes(t, g, 5)
	is.NoErr(g.SetRackFor(1, tilemapping.RackFromString("1234+==×", g.Alphabet())))
	m, err := g.CreateAndScorePlacementMove("8E", "1+2=4", g.RackFor(1).String(), false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
	legal, err := g.ChallengeEvent(0, 0)
	is.NoErr(err)
	is.True(!legal)
	is.True(g.Board().IsEmpty())
	is.Equal(g.ScorelessTurns(), 6)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	passTimes(t, g, 3)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
}

// The other games end after six, opened or not.
func TestClassicScorelessTurnsBeforeOpening(t *testing.T) {
	is := is.New(t)
	rules, err := NewBasicGameRules(DefaultConfig, "NWL20", "CrosswordGame", "english", VarClassic)
	is.NoErr(err)
	g, err := NewGame(rules, []*pb.PlayerInfo{{Nickname: "p1"}, {Nickname: "p2"}})
	is.NoErr(err)
	g.StartGame()
	passTimes(t, g, 6)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
}
