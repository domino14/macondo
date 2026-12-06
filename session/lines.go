package session

import (
	"errors"
	"fmt"
	"slices"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// Lines are a game's lines of play, as records: the main line, then the
// variations, in the order they were made, and the one being looked at,
// the current line. A line is a whole record: where two part is where
// their moves first differ, so there's no tree to keep in step. A Session
// keeps its lines in one; the shell keeps its variations in one, beside
// its game.
type Lines struct {
	lines  []*Line
	cur    *Line
	nextID int
}

// Line is a line of play: the main line, whose ID is 0, or a variation.
type Line struct {
	ID      int
	history *pb.GameHistory
}

// History is the line's record.
func (l *Line) History() *pb.GameHistory { return l.history }

// NewLines are the lines of a game with one line, h: the main line and
// the current one. h is kept, not copied.
func NewLines(h *pb.GameHistory) *Lines {
	main := &Line{ID: 0, history: h}
	return &Lines{lines: []*Line{main}, cur: main, nextID: 1}
}

// All are the lines: the main line, then the variations.
func (ls *Lines) All() []*Line { return ls.lines }

// Current is the current line.
func (ls *Lines) Current() *Line { return ls.cur }

// Restore gives the current line whole, a copy of its record from before
// a move made at an earlier turn cut the record it had, there, in place
// (as a game's PlayMove does): the line keeps its moves, and Keep can then
// keep the cut record as a variation.
func (ls *Lines) Restore(whole *pb.GameHistory) { ls.cur.history = whole }

// Keep keeps h, the current line cut at a turn with a move made there,
// and returns the current line after it. A line that already has h's
// moves becomes the current line: the move made is the one it has.
// Otherwise h continues the current line if the turn is its end, and is a
// new variation, the current line, if not. h is kept, not copied.
func (ls *Lines) Keep(turn int, h *pb.GameHistory) *Line {
	for _, l := range ls.lines {
		if commonMoves(l.history.Events, h.Events) == len(h.Events) {
			ls.cur = l
			return l
		}
	}
	if turn >= len(ls.cur.history.Events) {
		ls.cur.history = h
		return ls.cur
	}
	l := &Line{ID: ls.nextID, history: h}
	ls.nextID++
	ls.lines = append(ls.lines, l)
	ls.cur = l
	return l
}

// Find is the line with an ID, nil if there's none.
func (ls *Lines) Find(id int) *Line {
	l, _ := ls.line(id)
	return l
}

// Switch makes the line with an ID the current line.
func (ls *Lines) Switch(id int) error {
	l, _ := ls.line(id)
	if l == nil {
		return fmt.Errorf("there's no variation %d", id)
	}
	ls.cur = l
	return nil
}

// Delete deletes a line. The game keeps at least one; if the main line
// goes, the next line is the main line. If the current line goes, the
// main line is the current one.
func (ls *Lines) Delete(id int) error {
	l, i := ls.line(id)
	if l == nil {
		return fmt.Errorf("there's no variation %d", id)
	}
	if len(ls.lines) == 1 {
		return errors.New("the game has no other line")
	}
	ls.lines = append(ls.lines[:i], ls.lines[i+1:]...)
	if i == 0 {
		ls.lines[0].ID = 0
	}
	if ls.cur == l {
		ls.cur = ls.lines[0]
	}
	return nil
}

// Promote makes a variation the main line; the main line takes its ID.
func (ls *Lines) Promote(id int) error {
	l, i := ls.line(id)
	if l == nil {
		return fmt.Errorf("there's no variation %d", id)
	}
	if i == 0 {
		return nil
	}
	main := ls.lines[0]
	main.ID, l.ID = l.ID, 0
	ls.lines[0], ls.lines[i] = l, main
	return nil
}

func (ls *Lines) line(id int) (*Line, int) {
	for i, l := range ls.lines {
		if l.ID == id {
			return l, i
		}
	}
	return nil, -1
}

// Branch is where another line parts from the current one: at a turn of
// the current line (its end, if the other line goes on past it), the
// other line's move.
type Branch struct {
	Turn  int
	Line  int
	Event *pb.GameEvent
}

// Branches are where the other lines part from the current line, by turn,
// then in the lines' order. A line the current one goes on past has none.
func (ls *Lines) Branches() []Branch {
	var out []Branch
	for _, l := range ls.lines {
		if l == ls.cur {
			continue
		}
		n := commonMoves(l.history.Events, ls.cur.history.Events)
		if n < len(l.history.Events) {
			out = append(out, Branch{Turn: n, Line: l.ID, Event: l.history.Events[n]})
		}
	}
	slices.SortStableFunc(out, func(a, b Branch) int { return a.Turn - b.Turn })
	return out
}

// Parts is the turn where a line parts from the main line: the number of
// moves they share.
func (ls *Lines) Parts(l *Line) int {
	return commonMoves(l.history.Events, ls.lines[0].history.Events)
}

// Common is the number of moves two lines share from the start.
func Common(a, b *Line) int { return commonMoves(a.history.Events, b.history.Events) }

// commonMoves is the number of moves two records start with in common: the
// same kind of move by the same player, at the same place with the same
// tiles, or the same challenge bonus (their racks may differ, where one
// record knows a rack the other doesn't).
func commonMoves(a, b []*pb.GameEvent) int {
	n := 0
	for n < len(a) && n < len(b) && sameMove(a[n], b[n]) {
		n++
	}
	return n
}

func sameMove(a, b *pb.GameEvent) bool {
	return a.Type == b.Type && a.PlayerIndex == b.PlayerIndex && a.Position == b.Position &&
		a.PlayedTiles == b.PlayedTiles && a.Exchanged == b.Exchanged && a.Bonus == b.Bonus
}
