package main

import (
	"errors"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/session"
)

// A game's owner is a part of the app that runs the open game for a
// purpose of its own (playing the computer, PLAY.md), and so decides what
// the user sees of it and may do with it: it sees each view of the game
// before the frontend does, and may refuse a look at the game (a search
// of a position, its record) or a change to it. A game loaded or started
// for analysis has none. An owner takes the open game (own), or the next
// game started (expectOwner); ownership ends when another game replaces
// it (Load, New, a snapshot restored), when the owner says it's done
// with it after a change (over), or when it lets it go (disown).
type gameOwner interface {
	// claimed: the game is the owner's from now on, which may set it up
	// first (s.mu is held); an error and it isn't.
	claimed(sess *session.Session) error
	// over is whether the owner is done with the game, asked after each
	// change: it then lets it go (s.mu is held).
	over(sess *session.Session) bool
	// show changes the game's view before the frontend has it (s.mu is
	// held).
	show(sess *session.Session, v *GameView)
	// look is why the user may not look at the game as r says, or nil.
	// g is the position looked at (turns moves in), nil for a look at the
	// whole game. s.mu is not held: the owner keeps its own state safe.
	look(sess *session.Session, r gameLook, g *game.Game) error
	// edit is why the user may not change the game as e says, or nil
	// (s.mu is held).
	edit(sess *session.Session, e gameEdit) error
	// released: the game is no longer the owner's (s.mu is held).
	released()
}

// lookKind is what a look at the game is for.
type lookKind int

const (
	lookMoves    lookKind = iota // the moves of a position (Moves, MoveAt)
	lookSim                      // a sim (Sim, Explain's)
	lookInfer                    // a read of the opponent's leave
	lookPeg                      // a pre-endgame
	lookEndgame                  // an endgame
	lookExplain                  // an explanation of a position
	lookNets                     // the value nets' values of moves
	lookPosition                 // the position as a CGP
	lookRecord                   // the game's record (GCG)
	lookAnalysis                 // the game's analysis
)

// gameLook is a look at the game: what for, and at which position (turns
// moves in; -1 for the whole game).
type gameLook struct {
	kind  lookKind
	turns int
}

// editKind is what a change to the game does.
type editKind int

const (
	editMove      editKind = iota // a play, exchange or pass at a turn
	editChallenge                 // a challenge of the play before a turn
	editRule                      // the challenge rule
	editRack                      // a player's rack at a turn
	editScores                    // scores fixed, noted or penalized
	editNote                      // a note, the players' names
	editLine                      // another line shown, deleted or promoted
	editViewer                    // the game shown to a player (SetViewer)
)

// gameEdit is a change to the game: what it does, and at which turn
// (-1 for none), for which player (-1 for neither) and with which rack
// (a move's, as given: "" for the record's; a rack set), where it says.
type gameEdit struct {
	kind   editKind
	turn   int
	player int
	rack   string
}

// Limits are what a game's owner doesn't let the user do (it refuses
// them in look and edit), for the app to offer only the rest: set in its
// show.
type Limits struct {
	// Edits are the kinds of edit refused (editNames), each with why.
	Edits map[string]string `json:"edits"`
	// Searches are the searches allowed (lookNames' moves, sim, infer,
	// peg, endgame, explain, nets), none if it's empty (the bindings make
	// nil an empty list too: a game with no limits has nil Limits); At the
	// only position they're allowed at (turns), nil for any. Why says why
	// the others aren't, where they're asked for.
	Searches []string `json:"searches"`
	At       *int     `json:"at"`
	Why      string   `json:"why"`
}

// editNames and lookNames name the kinds of edit and look, as Limits
// does.
var (
	editNames = map[editKind]string{
		editMove: "move", editChallenge: "challenge", editRule: "rule", editRack: "rack",
		editScores: "scores", editNote: "note", editLine: "line", editViewer: "viewer",
	}
	lookNames = map[lookKind]string{
		lookMoves: "moves", lookSim: "sim", lookInfer: "infer", lookPeg: "peg", lookEndgame: "endgame",
		lookExplain: "explain", lookNets: "nets", lookPosition: "position", lookRecord: "record",
		lookAnalysis: "analysis",
	}
)

func (k editKind) String() string { return editNames[k] }
func (k lookKind) String() string { return lookNames[k] }

// errNotOwner: the owner's change to a game it no longer owns.
var errNotOwner = errors.New("the game is no longer the one it was")

// own makes the open game o's, letting any owner before go (s.mu is
// held).
func (s *GameService) own(o gameOwner) error {
	if s.game == nil {
		return errors.New("no game loaded")
	}
	if err := o.claimed(s.game); err != nil {
		return err
	}
	s.setOwner(o)
	return nil
}

// expectOwner makes the next game started (New) o's, as own would, before
// it's first shown; another game opened first (Load, a snapshot restored)
// takes it back, as cancelOwner does.
func (s *GameService) expectOwner(o gameOwner) {
	s.mu.Lock()
	s.nextOwner = o
	s.mu.Unlock()
}

// cancelOwner takes back expectOwner(o).
func (s *GameService) cancelOwner(o gameOwner) {
	s.mu.Lock()
	if s.nextOwner == o {
		s.nextOwner = nil
	}
	s.mu.Unlock()
}

// changed lets the game go if its owner is done with it after a change
// (s.mu is held).
func (s *GameService) changed() {
	if s.owner != nil && s.owner.over(s.game) {
		s.setOwner(nil)
	}
}

// disown lets the open game go, if it is o's: it's an analysis game again.
func (s *GameService) disown(o gameOwner) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.owner == o {
		s.setOwner(nil)
	}
}

// setOwner sets the open game's owner, telling the one before (s.mu is
// held).
func (s *GameService) setOwner(o gameOwner) {
	if s.owner != nil && s.owner != o {
		s.owner.released()
	}
	s.owner = o
}

// replaceGame makes sess the open game, owned by none (s.mu is held).
func (s *GameService) replaceGame(sess *session.Session) {
	s.setOwner(nil)
	s.game, s.viewer, s.nextOwner = sess, nil, nil
}

// startGame makes sess, a game just started, the open game: the owner
// expected's (expectOwner) if there is one (s.mu is held).
func (s *GameService) startGame(sess *session.Session) error {
	o := s.nextOwner
	s.replaceGame(sess)
	if o == nil {
		return nil
	}
	return s.own(o)
}

// editBy makes the owner's own change f to its game, asking no one: the
// game must still be o's.
func (s *GameService) editBy(o gameOwner, f func(*session.Session) error) (*GameView, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil || s.owner != o {
		return nil, errNotOwner
	}
	if err := f(s.game); err != nil {
		return nil, err
	}
	s.changed()
	return s.view()
}

// mayEdit is why the owner, if the game has one, refuses e (s.mu is
// held).
func (s *GameService) mayEdit(e gameEdit) error {
	if s.owner == nil {
		return nil
	}
	return s.owner.edit(s.game, e)
}

// mayLook is why o, if the game has an owner, refuses r of sess (s.mu is
// not held).
func mayLook(o gameOwner, sess *session.Session, r gameLook, g *game.Game) error {
	if o == nil {
		return nil
	}
	return o.look(sess, r, g)
}

// lookAtGame is the open game, if its owner, where it has one, lets the
// user look at the whole of it as kind says.
func (s *GameService) lookAtGame(kind lookKind) (*session.Session, error) {
	s.mu.Lock()
	sess, o := s.game, s.owner
	s.mu.Unlock()
	if sess == nil {
		return nil, errors.New("no game loaded")
	}
	return sess, mayLook(o, sess, gameLook{kind: kind, turns: -1}, nil)
}
