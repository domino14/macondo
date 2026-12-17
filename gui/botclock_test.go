//go:build !js

package main

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"

	aibot "github.com/domino14/macondo/ai/bot"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// fakeTimers stands in for time.AfterFunc: the test fires the last set.
type fakeTimers struct{ f func() }

func (ft *fakeTimers) after(_ time.Duration, f func()) func() bool {
	ft.f = f
	return func() bool { ft.f = nil; return true }
}

// clockGame starts a game against the computer with a clock of minutes
// each, on a time and timers of the test's.
func clockGame(t *testing.T, minutes int) (*GameService, *BotService, *fakeTime, *fakeTimers, *GameView) {
	t.Helper()
	is := is.New(t)
	s, b := botTestService(t)
	ft, timers := newFakeTime(), &fakeTimers{}
	b.now, b.after = ft.now, timers.after
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	v, err := b.Join(BotPlayer{Seat: 1, Seconds: 1, Minutes: minutes})
	is.NoErr(err)
	return s, b, ft, timers, v
}

// Each player's time runs on their turn, and each move records what its
// player had left; no clock, no times.
func TestBotClockRuns(t *testing.T) {
	is := is.New(t)
	s, b, ft, timers, v := clockGame(t, 25)
	is.Equal(*v.Clock, ClockView{Left: []int{25 * 60000, 25 * 60000}, Running: 0})
	is.True(timers.f != nil)

	ft.pass(30 * time.Second)
	v, err := humanMove(t, s, 0)
	is.NoErr(err)
	is.Equal(v.Clock.Running, 1)
	is.Equal(s.game.History().Events[0].MillisRemaining, int32(25*60000-30000))
	ft.pass(5 * time.Second)
	v, err = b.Move(1)
	is.NoErr(err)
	is.Equal(v.Clock.Running, 0)
	is.Equal(v.Clock.Left[1], 25*60000-5000)
	is.Equal(s.game.History().Events[1].MillisRemaining, int32(25*60000-5000))

	// Left, the game is the user's, and its clock stops.
	b.Leave()
	v, err = s.view()
	is.NoErr(err)
	is.True(v.Clock == nil)

	_, _, _, _, v = clockGame(t, 0)
	is.True(v.Clock == nil)
	is.True(b.Expect(BotPlayer{Seat: 1, Minutes: -1}) != nil)
}

// Past 10 minutes over, the game is lost on time there and then: the
// other player wins, whatever the scores.
func TestBotLostOnTime(t *testing.T) {
	is := is.New(t)
	s, b, ft, timers, _ := clockGame(t, 1)
	ft.pass(10 * time.Second)
	_, err := humanMove(t, s, 0)
	is.NoErr(err)
	_, err = b.Move(1)
	is.NoErr(err)

	// Early, the timer sets itself again.
	ft.pass(10 * time.Minute)
	timers.f()
	is.True(timers.f != nil)
	is.Equal(s.game.Turns(), 2)

	ft.pass(time.Minute) // 50s used, 11 minutes on: 10:10 over
	timers.f()
	p, lost := s.game.EndedOnTime()
	is.True(lost)
	is.Equal(p, 0)
	h := s.game.History()
	is.Equal(h.Winner, int32(1))
	last := h.Events[len(h.Events)-1]
	is.Equal(last.Type, pb.GameEvent_TIME_PENALTY)
	is.Equal(last.LostScore, int32(110))
	is.True(!b.State().Active) // over: the game is the user's
	v, err := s.view()
	is.NoErr(err)
	is.Equal(*v.LostOnTime, 0)
	is.Equal(v.Mode, "")
}

// A game played to its end over time: the player over loses 10 points a
// minute or part.
func TestBotClockPenalty(t *testing.T) {
	is := is.New(t)
	s, b, ft, _, v := clockGame(t, 1)
	ft.pass(90 * time.Second) // 30s over
	for i := 0; i < 80 && v.Positions[len(v.Positions)-1].Playing; i++ {
		turn := len(v.Turns)
		var err error
		if v.Positions[turn].OnTurn == 1 {
			v, err = b.Move(turn)
		} else {
			v, err = humanMove(t, s, turn)
		}
		is.NoErr(err)
	}
	is.True(!v.Positions[len(v.Positions)-1].Playing)
	h := s.game.History()
	last := h.Events[len(h.Events)-1]
	is.Equal(last.Type, pb.GameEvent_TIME_PENALTY)
	is.Equal(last.PlayerIndex, uint32(0))
	is.Equal(last.LostScore, int32(10))
	_, lost := s.game.EndedOnTime()
	is.True(!lost)
	is.True(v.LostOnTime == nil)
}

// With a clock, the computer thinks for its share of its time (the
// Lambda's rule), at least a second; without one, for its seconds.
func TestBotClockThinking(t *testing.T) {
	is := is.New(t)
	s, b, ft, _, _ := clockGame(t, 25)
	_, err := humanMove(t, s, 0)
	is.NoErr(err)
	ft.pass(time.Minute)
	clockTime := func() (time.Duration, int) {
		s.mu.Lock()
		defer s.mu.Unlock()
		g, err := s.game.At(1)
		is.NoErr(err)
		return b.cur.clockTime(g), g.Bag().TilesRemaining()
	}
	got, bag := clockTime()
	is.Equal(got, aibot.TurnShare(24*time.Minute, aibot.TurnsLeft(7, bag+7), botClockMaxTurn))
	is.True(got > time.Minute && got < botClockMaxTurn) // about 12 turns left

	best := BotPlayer{Level: levelBest, Seconds: 10}
	args, limit, err := botGoArgs(best, "CSW24", got)
	is.NoErr(err)
	is.Equal(limit, got)
	is.True(strings.HasSuffix(args, fmt.Sprint(got.Milliseconds())))
	_, limit, err = botGoArgs(best, "CSW24", 0)
	is.NoErr(err)
	is.Equal(limit, 10*time.Second)

	ft.pass(24 * time.Minute) // out of time: a second
	got, _ = clockTime()
	is.Equal(got, botClockMinTurn)
}
