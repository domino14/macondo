package main

import (
	"testing"
	"time"

	"github.com/matryer/is"
)

// fakeTime is a time tests move on themselves.
type fakeTime struct{ t time.Time }

func (f *fakeTime) now() time.Time       { return f.t }
func (f *fakeTime) pass(d time.Duration) { f.t = f.t.Add(d) }
func newFakeTime() *fakeTime             { return &fakeTime{t: time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)} }

func TestClockRuns(t *testing.T) {
	is := is.New(t)
	ft := newFakeTime()
	c := newGameClock(25*time.Minute, ft.now)
	ft.pass(time.Minute) // stopped: no one's time runs
	is.Equal(c.timeLeft(0), 25*time.Minute)
	is.Equal(c.untilExpiry(), time.Duration(-1))

	c.start(0)
	ft.pass(90 * time.Second)
	is.Equal(c.timeLeft(0), 25*time.Minute-90*time.Second)
	is.Equal(c.timeLeft(1), 25*time.Minute)

	// Player 0 moves: their time stops, player 1's runs.
	is.Equal(c.moved(), 25*time.Minute-90*time.Second)
	ft.pass(time.Minute)
	is.Equal(c.timeLeft(0), 25*time.Minute-90*time.Second)
	is.Equal(c.timeLeft(1), 24*time.Minute)
	is.Equal(c.moved(), 24*time.Minute)
	is.Equal(c.running, 0)

	c.stop()
	ft.pass(time.Hour)
	is.Equal(c.timeLeft(0), 25*time.Minute-90*time.Second)
	is.Equal(c.moved(), time.Duration(0)) // no one on the clock
}

func TestClockOvertime(t *testing.T) {
	is := is.New(t)
	for _, c := range []struct {
		left time.Duration
		want int
	}{
		{time.Minute, 0},
		{0, 0},
		{-time.Millisecond, 10}, // part of a minute
		{-time.Minute, 10},
		{-time.Minute - time.Millisecond, 20},
		{-9*time.Minute - 30*time.Second, 100},
		{-10 * time.Minute, 100},
	} {
		is.Equal(overtimePenalty(c.left), c.want)
	}
	is.True(!outOfTime(-10 * time.Minute))
	is.True(outOfTime(-10*time.Minute - time.Millisecond))

	// A player runs past the limit.
	ft := newFakeTime()
	clk := newGameClock(time.Minute, ft.now)
	clk.start(1)
	is.Equal(clk.untilExpiry(), 11*time.Minute)
	ft.pass(11 * time.Minute)
	_, out := clk.expired()
	is.True(!out) // just at the limit
	is.Equal(clk.untilExpiry(), time.Duration(0))
	ft.pass(time.Millisecond)
	p, out := clk.expired()
	is.True(out)
	is.Equal(p, 1)
	is.Equal(overtimePenalty(clk.timeLeft(1)), 110)
}
