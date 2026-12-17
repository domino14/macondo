package main

import "time"

// A game's clock (PLAY.md 2a), a chess clock: each player has their time
// for the game, and the time of the player on turn runs. Past it, a
// player is over time: they lose overtimePoints for each minute over, or
// part of one, at the game's end (a time penalty), and overtimeLimit
// over, the game. The clock does no I/O: now is given, so tests run it on
// a time of their own.

const (
	// overtimePoints are the points lost for each minute over time, or
	// part of one (Woogles' and NASPA's rule).
	overtimePoints = 10
	// overtimeLimit is how far over time a player may go: past it, they
	// lose the game.
	overtimeLimit = 10 * time.Minute
)

// gameClock is the players' times: what each has left (less than nothing
// when they're over time), and whose time runs (-1: no one's), since when.
type gameClock struct {
	now     func() time.Time
	left    [2]time.Duration
	running int
	since   time.Time
}

// newGameClock is a clock giving each player each, stopped.
func newGameClock(each time.Duration, now func() time.Time) *gameClock {
	if now == nil {
		now = time.Now
	}
	return &gameClock{now: now, left: [2]time.Duration{each, each}, running: -1}
}

// start runs player's time, stopping the other's.
func (c *gameClock) start(player int) {
	c.stop()
	c.running, c.since = player, c.now()
}

// stop stops the time running, if any.
func (c *gameClock) stop() {
	if c.running < 0 {
		return
	}
	c.left[c.running] -= c.now().Sub(c.since)
	c.running = -1
}

// moved: the player on turn has moved. Their time stops and the other's
// runs; it's what the mover has left.
func (c *gameClock) moved() time.Duration {
	mover := c.running
	if mover < 0 {
		return 0
	}
	c.start(1 - mover)
	return c.left[mover]
}

// timeLeft is what player has left now: less than nothing over time.
func (c *gameClock) timeLeft(player int) time.Duration {
	left := c.left[player]
	if c.running == player {
		left -= c.now().Sub(c.since)
	}
	return left
}

// expired is the player whose time ran past the overtime limit, if one's
// has.
func (c *gameClock) expired() (int, bool) {
	for p := range 2 {
		if outOfTime(c.timeLeft(p)) {
			return p, true
		}
	}
	return -1, false
}

// untilExpiry is how long until the running player's time runs past the
// overtime limit (0 if it has; -1 if no one's runs).
func (c *gameClock) untilExpiry() time.Duration {
	if c.running < 0 {
		return -1
	}
	return max(c.timeLeft(c.running)+overtimeLimit, 0)
}

// overtimePenalty is the points lost with left on the clock at the game's
// end: overtimePoints for each minute over, or part of one.
func overtimePenalty(left time.Duration) int {
	if left >= 0 {
		return 0
	}
	over := -left
	minutes := (over + time.Minute - 1) / time.Minute
	return int(minutes) * overtimePoints
}

// outOfTime is whether left is past the overtime limit: the game lost.
func outOfTime(left time.Duration) bool {
	return left < -overtimeLimit
}

// ClockView is a game's clock as the frontend shows it: each player's
// time left, in milliseconds (less than nothing over time), and whose
// time runs (-1: no one's), as of when the view was made: the frontend
// counts down from there.
type ClockView struct {
	Left    []int `json:"left"`
	Running int   `json:"running"`
}

// view is the clock now.
func (c *gameClock) view() *ClockView {
	return &ClockView{
		Left:    []int{int(c.timeLeft(0).Milliseconds()), int(c.timeLeft(1).Milliseconds())},
		Running: c.running,
	}
}
