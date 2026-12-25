package session

import (
	"errors"
	"fmt"
	"strings"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// SetNote sets the note on the move at a turn ("" for none); a play's
// "scored as" line stays (see ScoredAs). The lines that share the move get
// the note too.
func (s *Session) SetNote(turn int, text string) error {
	if turn < 0 || turn >= s.Turns() {
		return fmt.Errorf("no move %d: the game has %d", turn+1, s.Turns())
	}
	text = strings.TrimSpace(strings.ReplaceAll(text, "\r\n", "\n"))
	if _, ok := ScoredAs(text); ok {
		return errors.New("a note can't say what a play was scored as: note that on its score")
	}
	cur := s.lines.cur.history
	for _, l := range s.lines.lines {
		if l != s.lines.cur && commonMoves(l.history.Events, cur.Events) <= turn {
			continue
		}
		e := l.history.Events[turn]
		n, ok := ScoredAs(e.Note)
		e.Note = withScoredAs(text, n, ok)
	}
	return nil
}

// SetTimeLeft sets the time the player of the move at a turn had left
// after it, in milliseconds (less than nothing when over time), as a
// game's clock says (GameEvent.millis_remaining): in every line sharing
// the move, as SetNote does.
func (s *Session) SetTimeLeft(turn, millis int) error {
	if turn < 0 || turn >= s.Turns() {
		return fmt.Errorf("no move %d: the game has %d", turn+1, s.Turns())
	}
	cur := s.lines.cur.history
	for _, l := range s.lines.lines {
		if l != s.lines.cur && commonMoves(l.history.Events, cur.Events) <= turn {
			continue
		}
		l.history.Events[turn].MillisRemaining = int32(millis)
	}
	return nil
}

// SetPlayers names the players, the one who went first first. A GCG
// writes a player by a nickname of one word, this name's words joined by
// underscores; the two must differ.
func (s *Session) SetPlayers(names [2]string) error {
	var players [2]*pb.PlayerInfo
	for i, name := range names {
		name = strings.Join(strings.Fields(name), " ")
		if name == "" {
			return fmt.Errorf("player %d has no name", i+1)
		}
		players[i] = &pb.PlayerInfo{Nickname: strings.ReplaceAll(name, " ", "_"), RealName: name}
	}
	if strings.EqualFold(players[0].Nickname, players[1].Nickname) {
		return errors.New("the players need different names")
	}
	for _, l := range s.lines.lines {
		for i, p := range l.history.Players {
			if i < 2 {
				// The rest of what the record knows of them stays.
				p.Nickname, p.RealName = players[i].Nickname, players[i].RealName
			}
		}
	}
	return nil
}
