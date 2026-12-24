//go:build !js

package main

// The clock of a game against the computer (PLAY.md 2b): each player's
// time runs while they're on turn at the game's end, the computer's while
// it thinks. Each move's event records its player's time left. At the
// game's end, a player over time loses overtimePoints a minute (a time
// penalty); past overtimeLimit over, the game is lost on time there and
// then (Session.EndOnTime), and the app is told (the bot-game event).

import (
	"time"

	"github.com/rs/zerolog/log"
	"github.com/wailsapp/wails/v3/pkg/application"

	aibot "github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/session"
)

// botMaxMinutes is the most time a player may have for a game.
const botMaxMinutes = 180

// The computer's time for a move, with a clock: its share of the time on
// it (ai/bot.TurnShare, the Lambda's rule), within these.
const (
	botClockMaxTurn = 180 * time.Second
	botClockMinTurn = time.Second
)

func init() {
	// A game against the computer lost on time: its view.
	application.RegisterEvent[GameView]("bot-game")
}

// botClock is a game's clock, the turns whose events have their time,
// and the timer for a loss on time.
type botClock struct {
	*gameClock
	timed     int
	stopTimer func() bool
}

// startClock starts the game's clock, if it has one, for the player on
// turn at its end (s.mu is held).
func (bg *botGame) startClock(sess *session.Session) {
	if bg.player.Minutes == 0 {
		return
	}
	bg.clock = &botClock{gameClock: newGameClock(time.Duration(bg.player.Minutes)*time.Minute, bg.b.now), timed: sess.Turns()}
	bg.tick(sess, false)
}

// tick keeps the clock with the game after a change (s.mu is held): the
// time of the player on turn at its end runs; each new move records its
// player's time left; over, the clock stops, and a player over time loses
// their penalty (a game lost on time has its penalties already).
func (bg *botGame) tick(sess *session.Session, done bool) {
	c := bg.clock
	if c == nil {
		return
	}
	if done {
		c.stop()
		bg.disarm()
		if _, onTime := sess.EndedOnTime(); !onTime {
			for p := range 2 {
				if pen := overtimePenalty(c.timeLeft(p)); pen > 0 {
					if err := sess.SetTimePenalty(p, pen); err != nil {
						log.Warn().Err(err).Int("player", p).Msg("bot-clock-penalty")
					}
				}
			}
		}
	} else if g, err := sess.At(sess.Turns()); err == nil {
		if p := g.PlayerOnTurn(); p != c.running {
			c.start(p)
		}
		bg.arm()
	}
	evts := sess.History().Events
	for i := c.timed; i < len(evts); i++ {
		if evts[i].Type == pb.GameEvent_TIME_PENALTY {
			continue
		}
		left := c.timeLeft(int(evts[i].PlayerIndex))
		if err := sess.SetTimeLeft(i, int(left.Milliseconds())); err != nil {
			log.Warn().Err(err).Int("turn", i).Msg("bot-clock-time-left")
		}
	}
	c.timed = len(sess.History().Events)
}

// arm sets the timer for the running player's loss on time.
func (bg *botGame) arm() {
	bg.disarm()
	if d := bg.clock.untilExpiry(); d >= 0 {
		bg.clock.stopTimer = bg.b.after(d+time.Millisecond, bg.expire)
	}
}

func (bg *botGame) disarm() {
	if c := bg.clock; c != nil && c.stopTimer != nil {
		c.stopTimer()
		c.stopTimer = nil
	}
}

// stopClock stops the clock, the game no longer the computer's (s.mu is
// held).
func (bg *botGame) stopClock() {
	if bg.clock != nil {
		bg.clock.stop()
		bg.disarm()
	}
}

// clockTime is the computer's time for its move at g, its turn, by its
// clock: 0 if the game has none (s.mu is held).
func (bg *botGame) clockTime(g *game.Game) time.Duration {
	c := bg.clock
	if c == nil {
		return 0
	}
	seat := bg.player.Seat
	unseen := g.Bag().TilesRemaining() + int(g.RackFor(1-seat).NumTiles())
	turns := aibot.TurnsLeft(int(g.RackFor(seat).NumTiles()), unseen)
	return max(aibot.TurnShare(c.timeLeft(seat), turns, botClockMaxTurn), botClockMinTurn)
}

// clockView is the clock for the game's view, nil if it has none.
func (bg *botGame) clockView() *ClockView {
	if bg.clock == nil {
		return nil
	}
	return bg.clock.view()
}

// expire ends the game lost on time, if a player's time has run past the
// limit (the timer's), and tells the app.
func (bg *botGame) expire() {
	gs := bg.b.games
	gs.mu.Lock()
	defer gs.mu.Unlock()
	c := bg.clock
	if gs.owner != bg || c == nil {
		return
	}
	p, out := c.expired()
	if !out {
		bg.arm() // early
		return
	}
	c.stop()
	pens := [2]int{overtimePenalty(c.timeLeft(0)), overtimePenalty(c.timeLeft(1))}
	if err := gs.game.EndOnTime(p, pens); err != nil {
		log.Error().Err(err).Msg("bot-clock-lost-on-time")
		return
	}
	gs.changed()
	v, err := gs.view()
	if err != nil {
		log.Error().Err(err).Msg("bot-clock-view")
		return
	}
	hostEmit("bot-game", v)
}
