package session

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// Scores written down wrong. A record keeps each play at the score it's
// worth on the board; one written down otherwise (a scoresheet's mistake)
// keeps that score in its note, as a line "scored as N", which a GCG
// carries. A record read from elsewhere may instead score a play as it
// was written: Misscored finds those, and FixScores gives them their
// worth, noting what they were scored as.

var scoredAsRe = regexp.MustCompile(`(?im)^[ \t]*scored as (-?\d+)[ \t]*$`)

// ScoredAs is the score a play's note says it was written down with;
// false if it says none.
func ScoredAs(note string) (int, bool) {
	m := scoredAsRe.FindStringSubmatch(note)
	if m == nil {
		return 0, false
	}
	n, err := strconv.Atoi(m[1])
	return n, err == nil
}

// NoteText is a note without its "scored as" line.
func NoteText(note string) string {
	return strings.TrimSpace(scoredAsRe.ReplaceAllString(note, ""))
}

// withScoredAs is a note saying a play was scored as points (none if ok).
func withScoredAs(note string, points int, ok bool) string {
	note = NoteText(note)
	if !ok {
		return note
	}
	line := fmt.Sprintf("scored as %d", points)
	if note == "" {
		return line
	}
	return note + "\n" + line
}

// Written is how far each player's total as written down is from the
// record's after some turns of the current line: the sum of what their
// plays were scored as less what they're worth, by their notes.
func (s *Session) Written(turns int) [2]int {
	var off [2]int
	for i, e := range s.lines.cur.history.Events {
		if i >= turns {
			break
		}
		if n, ok := ScoredAs(e.Note); ok && e.Type == pb.GameEvent_TILE_PLACEMENT_MOVE {
			off[e.PlayerIndex%2] += n - int(e.Score)
		}
	}
	return off
}

// Misscore is a play the record scores other than the board does: its
// turn, the score the record gives it and the score it's worth.
type Misscore struct {
	Turn     int
	Recorded int
	Worth    int
}

// Misscored are the plays of the current line the record scores other
// than the board does.
func (s *Session) Misscored() ([]Misscore, error) {
	return s.misscored(s.lines.cur.history)
}

func (s *Session) misscored(h *pb.GameHistory) ([]Misscore, error) {
	var out []Misscore
	for i, e := range h.Events {
		if e.Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
			continue
		}
		w, err := s.worth(h, i)
		if err != nil {
			return nil, err
		}
		if w != int(e.Score) {
			out = append(out, Misscore{Turn: i, Recorded: int(e.Score), Worth: w})
		}
	}
	return out, nil
}

// worth is what the play at a turn of a record is worth on the board.
func (s *Session) worth(h *pb.GameHistory, turn int) (int, error) {
	e := h.Events[turn]
	g, err := s.newGame(clone(h), turn)
	if err != nil {
		return 0, err
	}
	rack := e.Rack
	if rack == "" {
		// Exactly the tiles played, a blank's as ?.
		rack = strings.Map(func(r rune) rune {
			switch {
			case r == '.':
				return -1
			case unicode.IsLower(r):
				return '?'
			}
			return r
		}, e.PlayedTiles)
	}
	m, err := g.CreateAndScorePlacementMove(e.Position, e.PlayedTiles, rack, false)
	if err != nil {
		return 0, fmt.Errorf("move %d, %s %s: %w", turn+1, e.Position, e.PlayedTiles, err)
	}
	return m.Score(), nil
}

// FixScores gives every play of every line the score it's worth, noting
// the score the record gave it as what it was scored as.
func (s *Session) FixScores() error {
	fixed := make([]*pb.GameHistory, len(s.lines.lines))
	for i, l := range s.lines.lines {
		h := clone(l.history)
		bad, err := s.misscored(h)
		if err != nil {
			return err
		}
		for _, b := range bad {
			e := h.Events[b.Turn]
			// A note that already says what it was scored as says so still.
			was, noted := ScoredAs(e.Note)
			if !noted {
				was = b.Recorded
			}
			setScore(h, b.Turn, b.Worth)
			e.Note = withScoredAs(e.Note, was, was != b.Worth)
		}
		if err := s.recount(h); err != nil {
			return err
		}
		fixed[i] = h
	}
	for i, l := range s.lines.lines {
		l.history = fixed[i]
	}
	return nil
}

// SetScoredAs notes that the play at a turn was written down as scoring
// points; the play keeps the score it's worth (and loses the note if
// that's points). The lines that share the turn get the note too.
func (s *Session) SetScoredAs(turn, points int) error {
	if turn < 0 || turn >= s.Turns() || s.lines.cur.history.Events[turn].Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
		return errors.New("only a play's score can be written down wrong")
	}
	cur := s.lines.cur.history
	var changed []*Line
	var hs []*pb.GameHistory
	for _, l := range s.lines.lines {
		if l != s.lines.cur && commonMoves(l.history.Events, cur.Events) <= turn {
			continue
		}
		h := clone(l.history)
		w, err := s.worth(h, turn)
		if err != nil {
			return err
		}
		setScore(h, turn, w)
		h.Events[turn].Note = withScoredAs(h.Events[turn].Note, points, points != w)
		if err := s.recount(h); err != nil {
			return err
		}
		changed, hs = append(changed, l), append(hs, h)
	}
	for i, l := range changed {
		l.history = hs[i]
	}
	return nil
}

// setScore gives the play at a turn a score, and a phony's taking off
// after it the same.
func setScore(h *pb.GameHistory, turn, score int) {
	h.Events[turn].Score = int32(score)
	if turn+1 < len(h.Events) && h.Events[turn+1].Type == pb.GameEvent_PHONY_TILES_RETURNED &&
		h.Events[turn+1].PlayerIndex == h.Events[turn].PlayerIndex {
		h.Events[turn+1].LostScore = int32(score)
	}
}

// recount sets a record's running totals, and its final scores if it has
// them, by its moves' scores.
func (s *Session) recount(h *pb.GameHistory) error {
	for i, e := range h.Events {
		g, err := s.newGame(clone(h), i+1)
		if err != nil {
			return err
		}
		e.Cumulative = int32(g.PointsFor(int(e.PlayerIndex)))
		if i == len(h.Events)-1 && len(h.FinalScores) == 2 {
			h.FinalScores = []int32{int32(g.PointsFor(0)), int32(g.PointsFor(1))}
			switch {
			case h.FinalScores[0] > h.FinalScores[1]:
				h.Winner = 0
			case h.FinalScores[0] < h.FinalScores[1]:
				h.Winner = 1
			default:
				h.Winner = -1
			}
		}
	}
	return nil
}
