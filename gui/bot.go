//go:build !js

package main

// Playing the computer (PLAY.md): a game against the engine's best bot
// (`go auto`: a read and a sim, the pre-endgame or the endgame, as the
// tiles left say), the shell's `aiplay`, or one of the bot server's
// levels. BotService is a service of its own beside GameService: a game
// against the computer is one its owner (botGame, owner.go) has, from
// its first view until it's over, so GameService knows nothing of the
// computer. While the game is on, its owner shows it to the computer's
// opponent (seenBy) and lets them only make their moves at its end; it
// refuses every search and look at it. Once it's over, it lets it go:
// the game is an ordinary one, its racks shown.
//
// A game is dealt as it's played. The app's sessions top up the racks the
// record doesn't know with tiles drawn at random from what the record does
// know (session.At), which a move changes: shown that way, a rack would
// change while the other player moved. Here both players' racks are set in
// the record when the computer joins (deal), and from then on the record
// keeps the tiles the game draws for each move (session.KeepDraws). So a
// rack holds until its player moves, the bot is searched from its own, and
// the record keeps the racks as they were.

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"sync"
	"time"

	aibot "github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
)

// Thinking time: the default and the most a move may take, in seconds.
const (
	botDefaultSeconds = 10
	botMaxSeconds     = 600
)

// The levels that aren't ai/bot's: the engine's best bot, a read and a sim
// (`go auto`), and HastyBot, the best move by static equity (`go gen`).
const (
	levelBest  = "best"
	levelHasty = "HASTY_BOT"
)

// BotPlayer is who the computer is in a game: its seat (0: it goes
// first), its level (Levels), and for the best bot the seconds it thinks
// for each move (0 for the default; the others answer at once). Hints
// lets its opponent generate moves and sim on their turns, at the game's
// end, from their rack; a move made after one is marked (hintMark).
// Minutes is each player's time on the game's clock (botclock.go), 0 for
// no clock.
type BotPlayer struct {
	Seat    int    `json:"seat"`
	Level   string `json:"level"`
	Seconds int    `json:"seconds"`
	Hints   bool   `json:"hints"`
	Minutes int    `json:"minutes"`
}

// check checks a player, its defaults filled in.
func (p *BotPlayer) check() error {
	if p.Seat != 0 && p.Seat != 1 {
		return fmt.Errorf("no player %d: the computer is player 0 or 1", p.Seat)
	}
	if p.Seconds < 0 || p.Seconds > botMaxSeconds {
		return fmt.Errorf("the computer thinks for 1 to %d seconds", botMaxSeconds)
	}
	if p.Minutes < 0 || p.Minutes > botMaxMinutes {
		return fmt.Errorf("a clock of 1 to %d minutes each, or none", botMaxMinutes)
	}
	if p.Seconds == 0 {
		p.Seconds = botDefaultSeconds
	}
	if p.Level == "" {
		p.Level = levelBest
	}
	if _, ok := levelCode(p.Level); !ok && p.Level != levelBest {
		return fmt.Errorf("no level %q", p.Level)
	}
	return nil
}

// BotService plays the computer's side of a game.
type BotService struct {
	games *GameService

	mu sync.Mutex
	// cur is the game the computer plays, nil if none; pending the one it
	// will (Expect). cancel stops the move it's thinking of.
	cur     *botGame
	pending *botGame
	cancel  context.CancelFunc

	// now and after are the clocks' time and timers (time.Now and
	// time.AfterFunc; tests give their own).
	now   func() time.Time
	after func(time.Duration, func()) (stop func() bool)
}

// botGame is a game against the computer, as its owner (owner.go).
// hintAt is the turn its opponent last had a hint at (-1: none yet), and
// hinted the turns of the moves they made after one there.
type botGame struct {
	b      *BotService
	player BotPlayer

	mu     sync.Mutex
	hintAt int
	hinted map[int]bool

	// The game it plays, once claimed.
	sess *session.Session

	// The game's clock, if it has one (botclock.go; s.mu guards it).
	clock *botClock
}

func newBotGame(b *BotService, p BotPlayer) *botGame {
	return &botGame{b: b, player: p, hintAt: -1, hinted: map[int]bool{}}
}

// BotState is whether the open game is against the computer, and if so
// who the computer is, and whether it's thinking.
type BotState struct {
	BotPlayer
	Active   bool `json:"active"`
	Thinking bool `json:"thinking"`
}

func newBotService(games *GameService) *BotService {
	return &BotService{games: games, now: time.Now, after: func(d time.Duration, f func()) func() bool {
		return time.AfterFunc(d, f).Stop
	}}
}

var (
	errNotBotGame  = errors.New("the game isn't against the computer")
	errBotStopped  = errors.New("the computer was stopped")
	errBotChanged  = errors.New("the game changed while the computer was thinking")
	errNotYourTurn = errors.New("it's the computer's turn")
	errPlayOnly    = errors.New("while you play the computer, the game can only go on: your move, at its end (stop playing the computer to change it)")
	errOwnRack     = errors.New("while you play the computer, you play the rack you were dealt")
	errNoLooks     = errors.New("no searches while you play the computer: they come back when the game is over")
	errHintsHere   = errors.New("hints are of your rack, on your turn, at the game's end")
)

// hintMark is the note on a move made after a hint, in a game against
// the computer.
const hintMark = "Played with a hint (the moves or a sim)."

// Join makes the computer a player of the open game, which isn't over. It
// moves when it's on turn at the end of the game (Move). The game from
// then on is shown as its opponent sees it, until it's over or the
// computer leaves it (Leave).
func (b *BotService) Join(p BotPlayer) (*GameView, error) {
	if err := p.check(); err != nil {
		return nil, err
	}
	b.Stop()
	gs := b.games
	gs.mu.Lock()
	defer gs.mu.Unlock()
	if err := gs.own(newBotGame(b, p)); err != nil {
		return nil, err
	}
	return gs.view()
}

// Expect makes the next game started (GameService.New) a game against the
// computer, as Join would make it, but before it is first shown, so that
// the computer's rack never shows. CancelStart takes it back, if the game
// isn't started after all.
func (b *BotService) Expect(p BotPlayer) error {
	if err := p.check(); err != nil {
		return err
	}
	bg := newBotGame(b, p)
	b.mu.Lock()
	b.pending = bg
	b.mu.Unlock()
	b.games.expectOwner(bg)
	return nil
}

// CancelStart takes back Expect.
func (b *BotService) CancelStart() {
	b.mu.Lock()
	bg := b.pending
	b.pending = nil
	b.mu.Unlock()
	if bg != nil {
		b.games.cancelOwner(bg)
	}
}

// State is whether the open game is against the computer.
func (b *BotService) State() BotState {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.cur == nil {
		return BotState{}
	}
	return BotState{BotPlayer: b.cur.player, Active: true, Thinking: b.cancel != nil}
}

// Leave makes the open game an ordinary one: no one plays for the
// computer any more, and its racks show.
func (b *BotService) Leave() {
	b.Stop()
	b.mu.Lock()
	cur := b.cur
	b.mu.Unlock()
	if cur != nil {
		b.games.disown(cur)
	}
}

// Stop stops the computer thinking: it makes no move (Move answers
// errBotStopped).
func (b *BotService) Stop() {
	b.mu.Lock()
	cancel := b.cancel
	b.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// Move makes the computer's move at the end of the game, turn (the
// position the frontend saw): a challenge of a phony played against it,
// if the rule allows one, else its play (after the other player went out,
// the final pass). It's the computer's turn there, or nothing is done.
func (b *BotService) Move(turn int) (*GameView, error) {
	b.mu.Lock()
	bg := b.cur
	if bg == nil {
		b.mu.Unlock()
		return nil, errNotBotGame
	}
	if b.cancel != nil {
		b.mu.Unlock()
		return nil, errors.New("the computer is thinking already")
	}
	ctx, cancel := context.WithCancel(context.Background())
	b.cancel = cancel
	b.mu.Unlock()
	defer func() {
		cancel()
		b.mu.Lock()
		b.cancel = nil
		b.mu.Unlock()
	}()

	gs := b.games
	gs.mu.Lock()
	sess := gs.game
	if gs.owner != bg {
		gs.mu.Unlock()
		return nil, errNotBotGame
	}
	if turn != sess.Turns() {
		gs.mu.Unlock()
		return nil, fmt.Errorf("turn %d isn't the end of the game (%d)", turn, sess.Turns())
	}
	// Both racks are in the record already, unless it lost one: they hold
	// from here.
	if err := deal(sess); err != nil {
		gs.mu.Unlock()
		return nil, err
	}
	g, err := sess.At(turn)
	key, line := eventsKey(sess.History()), sess.Line().ID
	var budget time.Duration
	if err == nil {
		budget = bg.clockTime(g)
	}
	gs.mu.Unlock()
	if err != nil {
		return nil, err
	}
	seat := bg.player.Seat
	if g.PlayerOnTurn() != seat || g.Playing() == pb.PlayState_GAME_OVER {
		return nil, errors.New("it isn't the computer's turn")
	}
	// The engine does one thing at a time.
	gs.StopSim()
	gs.StopEndgame()
	gs.StopInfer()
	gs.StopPeg()

	// A phony comes off, where the rule lets it be challenged.
	if phonies, err := botChallenge(sess, turn); err != nil {
		return nil, err
	} else if len(phonies) > 0 {
		return bg.commit(key, line, func(s *session.Session) error { return s.Challenge(turn, phonies, false) })
	}
	if g.Playing() == pb.PlayState_WAITING_FOR_FINAL_PASS {
		return bg.commit(key, line, func(s *session.Session) error { return s.Pass(turn, "") })
	}

	gs.usedEngine()
	e, err := gs.engine.get()
	if err != nil {
		return nil, err
	}
	rack := g.RackLettersFor(seat)
	args, limit, err := botGoArgs(bg.player, g.LexiconName(), budget)
	if err != nil {
		return nil, err
	}
	if err := ensureCommonWords(gs, args); err != nil {
		return nil, err
	}
	best, err := botSearch(ctx, e, g.ToCGP(true), args, limit)
	if ctx.Err() != nil {
		// Stopped: the engine answers with its best so far, which isn't
		// played.
		return nil, errBotStopped
	}
	if err != nil {
		return nil, err
	}
	m, err := siuengine.MoveFromSIU(g, best)
	if err != nil {
		return nil, fmt.Errorf("the computer's move %q: %w", best, err)
	}
	gm := genMove(m, g.Board(), g.Rules().LetterDistribution())
	return bg.commit(key, line, func(s *session.Session) error {
		switch gm.Kind {
		case "play":
			return s.Play(turn, rack, gm.Coords, gm.Word)
		case "exchange":
			return s.Exchange(turn, rack, gm.Exchanged)
		default:
			return s.Pass(turn, rack)
		}
	})
}

// commit makes the computer's move f in its game, if the game is as it
// was when it began (key, line).
func (bg *botGame) commit(key string, line int, f func(*session.Session) error) (*GameView, error) {
	return bg.b.games.editBy(bg, func(sess *session.Session) error {
		if sess.Line().ID != line || eventsKey(sess.History()) != key {
			return errBotChanged
		}
		return f(sess)
	})
}

// The game's owner (owner.go).

// claimed deals the racks of a game the computer takes, which isn't over,
// shown from then to its opponent (s.mu is held).
func (bg *botGame) claimed(sess *session.Session) error {
	if bg.over(sess) {
		return errors.New("the game is over")
	}
	if err := deal(sess); err != nil {
		return err
	}
	sess.KeepDraws(true)
	bg.sess = sess
	bg.startClock(sess)
	bg.b.games.viewer = nil // seenBy shows it to the opponent (show)
	b := bg.b
	b.mu.Lock()
	b.cur = bg
	if b.pending == bg {
		b.pending = nil
	}
	b.mu.Unlock()
	return nil
}

// over: the game is over, and is the computer's no longer. Until then,
// each move made after a hint keeps its mark (a note written over it
// gets it back).
func (bg *botGame) over(sess *session.Session) bool {
	bg.mark(sess)
	done := sess.History().PlayState == pb.PlayState_GAME_OVER
	bg.tick(sess, done)
	return done
}

// mark marks the moves made after a hint (hintMark).
func (bg *botGame) mark(sess *session.Session) {
	bg.mu.Lock()
	defer bg.mu.Unlock()
	evts := sess.History().Events
	for t := range bg.hinted {
		if t >= len(evts) {
			continue
		}
		note := session.NoteText(evts[t].Note)
		if strings.Contains(note, hintMark) {
			continue
		}
		if note != "" {
			note += "\n"
		}
		_ = sess.SetNote(t, note+hintMark)
	}
}

// released: the game is the computer's no longer; it stops thinking,
// its clock stops, and moves made from then on (an analysis') don't keep
// what they draw (s.mu is held).
func (bg *botGame) released() {
	bg.stopClock()
	b := bg.b
	b.mu.Lock()
	if b.cur == bg { // else the computer has joined it again, as another player
		b.cur = nil
		bg.sess.KeepDraws(false)
	}
	cancel := b.cancel
	b.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// botLimits are the limits of a game against the computer while it's on:
// moves at its end and notes only, no searches.
var botLimits = Limits{
	Edits: map[string]string{
		editRack.String():   errOwnRack.Error(),
		editRule.String():   errPlayOnly.Error(),
		editScores.String(): errPlayOnly.Error(),
		editLine.String():   errPlayOnly.Error(),
		editViewer.String(): "while you play the computer, its rack stays hidden",
	},
	Searches: []string{},
	Why:      errNoLooks.Error(),
}

// show shows the game, while it's on, to the computer's opponent, for
// playing; with hints, the moves and sims of their turn at its end.
func (bg *botGame) show(sess *session.Session, v *GameView) {
	v.Mode = "play"
	seat := bg.player.Seat
	if err := seenBy(sess, v, 1-seat); err != nil {
		// None of the computer's racks shown rather than all of them.
		for i := range v.Positions {
			if v.Positions[i].OnTurn == seat {
				v.Positions[i].Rack, v.Positions[i].Drawn = "", ""
			}
		}
		for i := range v.Turns {
			if v.Turns[i].Player == seat {
				v.Turns[i].Rack = ""
			}
		}
	}
	// The tiles a player draws here are theirs, not a guess at what the
	// record doesn't say.
	for i := range v.Positions {
		v.Positions[i].Drawn, v.Positions[i].HeldDrawn = "", ""
	}
	l := botLimits
	if bg.player.Hints {
		// None at all where it isn't their turn (no position is -1).
		end, at := sess.Turns(), -1
		if g, err := sess.At(end); err == nil && g.PlayerOnTurn() != seat && g.Playing() == pb.PlayState_PLAYING {
			at = end
		}
		l.Searches, l.At, l.Why = []string{lookMoves.String(), lookSim.String()}, &at, errHintsHere.Error()
	}
	v.Limits = &l
	v.Clock = bg.clockView()
}

// look refuses every look at the game while it's on; with hints but
// the moves and sims of its opponent's turn at its end.
func (bg *botGame) look(sess *session.Session, r gameLook, g *game.Game) error {
	if !bg.player.Hints || (r.kind != lookMoves && r.kind != lookSim) {
		return errNoLooks
	}
	if g == nil || r.turns != sess.Turns() || g.PlayerOnTurn() == bg.player.Seat || g.Playing() != pb.PlayState_PLAYING {
		return errHintsHere
	}
	bg.mu.Lock()
	bg.hintAt = r.turns
	bg.mu.Unlock()
	return nil
}

// edit lets the computer's opponent make only their moves, at the game's
// end on their turn, from the rack they were dealt (and challenge the
// computer's play there), and write notes.
func (bg *botGame) edit(sess *session.Session, e gameEdit) error {
	switch e.kind {
	case editNote:
		return nil
	case editMove, editChallenge:
		end := sess.Turns()
		if e.turn != end {
			return errPlayOnly
		}
		g, err := sess.At(end)
		if err != nil {
			return err
		}
		if g.PlayerOnTurn() == bg.player.Seat {
			return errNotYourTurn
		}
		if e.rack != "" {
			return errOwnRack
		}
		bg.mu.Lock()
		if bg.hintAt == e.turn {
			bg.hinted[e.turn] = true // marked once it's made (over)
		}
		bg.mu.Unlock()
		return nil
	case editRack:
		return errOwnRack
	}
	return errPlayOnly
}

// deal sets both players' racks at the end of a game being played to
// those it shows there, where the record doesn't have them whole: the tiles
// known on them, topped up from those unseen. That's the opening racks, or
// those of a game the computer joins; the game deals the rest as it's
// played (session.KeepDraws).
func deal(sess *session.Session) error {
	n := sess.Turns()
	g, err := sess.At(n)
	if err != nil {
		return err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil
	}
	racks := [2]string{g.RackLettersFor(0), g.RackLettersFor(1)}
	for p, r := range racks {
		if sess.RecordedRack(n, p) == r {
			continue
		}
		if err := sess.SetRack(n, p, r); err != nil {
			return fmt.Errorf("dealing player %d %s: %w", p+1, r, err)
		}
	}
	return nil
}

// botChallenge is the words to challenge of the play before turn: those
// the lexicon hasn't, where the play was the other player's and the rule
// lets it be challenged (under void a phony can't be played).
func botChallenge(sess *session.Session, turn int) ([]string, error) {
	if turn == 0 {
		return nil, nil
	}
	h := sess.History()
	if h.ChallengeRule == pb.ChallengeRule_VOID {
		return nil, nil
	}
	if h.Events[turn-1].Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
		return nil, nil
	}
	words, err := sess.Words(turn)
	if err != nil {
		return nil, err
	}
	var phonies []string
	for _, w := range words {
		if !w.Valid {
			phonies = append(phonies, w.Word)
		}
	}
	return phonies, nil
}

// botSearch is the engine's best move (`go <args>`) in a position, as SIU
// writes it, within limit; ctx stops it (it then has no move).
func botSearch(ctx context.Context, e *siuengine.Engine, cgp, args string, limit time.Duration) (string, error) {
	if _, err := e.SetPosition(cgp); err != nil {
		return "", err
	}
	// The best bot stops itself at movetime, the others at once; told to
	// stop past that and a grace, the engine answers with its best so far.
	ctx, cancel := context.WithTimeout(ctx, limit+siuengine.DefaultStopGrace)
	defer cancel()
	best := ""
	err := e.Stream(ctx, "go "+args, "bestmove", func(l string) {
		if m, ok := strings.CutPrefix(l, "bestmove "); ok {
			best = strings.TrimSpace(m)
		}
	})
	if err != nil {
		return "", err
	}
	if best == "" {
		return "", errors.New("the engine found no move")
	}
	return best, nil
}

// BotLevel is a level the computer plays at: its name (BotPlayer.Level),
// what it's called, and its group (best, the static bots, those playing
// common words only).
type BotLevel struct {
	Value string `json:"value"`
	Label string `json:"label"`
	Group string `json:"group"`
}

// botLevels are the levels, strongest first in each group: Woogles' bots
// (ai/bot) and the shell's aiplay.
var botLevels = []BotLevel{
	{levelBest, "Best: Macondo at full strength", "Full strength"},
	{levelHasty, "Hasty: the best move by equity", "Full strength"},
	{"LEVEL5_PROBABILISTIC", "Level 5", "Any word"},
	{"LEVEL4_PROBABILISTIC", "Level 4", "Any word"},
	{"LEVEL3_PROBABILISTIC", "Level 3", "Any word"},
	{"LEVEL2_PROBABILISTIC", "Level 2", "Any word"},
	{"LEVEL1_PROBABILISTIC", "Level 1", "Any word"},
	{"LEVEL0_PROBABILISTIC", "Level 0", "Any word"},
	{"COMMON_WORD_PLUS_TWOS_BOT", "Best common word, any two-letter word", "Common words"},
	{"LEVEL4_COMMON_WORD_BOT", "Level 4", "Common words"},
	{"LEVEL3_COMMON_WORD_BOT", "Level 3", "Common words"},
	{"LEVEL2_COMMON_WORD_BOT", "Level 2", "Common words"},
	{"LEVEL1_COMMON_WORD_BOT", "Level 1", "Common words"},
	{"LEVEL0_COMMON_WORD_BOT", "Level 0", "Common words"},
}

// Levels are the levels the computer can play at in a lexicon (those of
// common words only where there's a list of them for its language).
func (b *BotService) Levels(lexicon string) []BotLevel {
	var out []BotLevel
	for _, l := range botLevels {
		if code, ok := levelCode(l.Value); ok && code != pb.BotRequest_HASTY_BOT {
			if _, ok, err := aibot.EngineBotOptions(code, lexicon); !ok || err != nil {
				continue
			}
		}
		out = append(out, l)
	}
	return out
}

// levelCode is a level's ai/bot code: HastyBot's, or a level of
// ai/bot.BotConfigs.
func levelCode(level string) (pb.BotRequest_BotCode, bool) {
	v, ok := pb.BotRequest_BotCode_value[level]
	if !ok {
		return 0, false
	}
	code := pb.BotRequest_BotCode(v)
	if _, ok := aibot.BotConfigs[code]; !ok && code != pb.BotRequest_HASTY_BOT {
		return 0, false
	}
	return code, true
}

// botStaticLimit is how long a level other than the best may take: it
// answers at once.
const botStaticLimit = 30 * time.Second

// botGoArgs are the engine's `go` arguments for the computer's move, as
// the bot server's (bot/engine.go), and the time it may take: the best
// level's, its clock's share (budget, botGame.clockTime) where its game
// has a clock, else the seconds it was given.
func botGoArgs(p BotPlayer, lexicon string, budget time.Duration) (string, time.Duration, error) {
	if p.Level == levelBest {
		limit := time.Duration(p.Seconds) * time.Second
		if budget > 0 {
			limit = budget
		}
		return fmt.Sprintf("auto movetime %d", limit.Milliseconds()), limit, nil
	}
	code, ok := levelCode(p.Level)
	if !ok {
		return "", 0, fmt.Errorf("no level %q", p.Level)
	}
	if code == pb.BotRequest_HASTY_BOT {
		return "gen", botStaticLimit, nil
	}
	opts, ok, err := aibot.EngineBotOptions(code, lexicon)
	if err != nil {
		return "", 0, err
	}
	if !ok {
		return "", 0, fmt.Errorf("no level %q", p.Level)
	}
	// A roll for each move.
	return fmt.Sprintf("gen %s seed %d", opts, rand.Uint64N(1<<62)), botStaticLimit, nil
}

// ensureCommonWords fetches the common-word list a level's go arguments
// name (commonwords ECWL), which isn't the game's lexicon, so nothing else
// fetches it.
func ensureCommonWords(gs *GameService, args string) error {
	f := strings.Fields(args)
	for i := 0; i+1 < len(f); i++ {
		if f[i] == "commonwords" {
			if err := lexicon.EnsureLexiconFileOnce(f[i+1], ".kwg", gs.cfg.WGLConfig()); err != nil {
				return fmt.Errorf("the common words (%s): %w", f[i+1], err)
			}
		}
	}
	return nil
}
