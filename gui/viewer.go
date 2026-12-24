package main

import (
	"errors"
	"fmt"

	"github.com/domino14/word-golib/tilemapping"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"

	"github.com/domino14/macondo/session"
)

// A game can be shown to one of its players: as they saw it, knowing
// their own rack and not the other's. Where the other player is on turn,
// a position shows the viewer's rack (Held) and the tiles unseen to them,
// and none of the other's rack; the other's moves show no rack, and their
// exchanges how many tiles, not which. Once the game is over, its racks
// are no secret: its last position shows as it is.

// SetViewer shows the game to a player (0 or 1), or, given -1, to the
// player on turn at each position, as a game is shown at first.
func (s *GameService) SetViewer(player int) (*GameView, error) {
	if player < -1 || player > 1 {
		return nil, fmt.Errorf("no player %d", player)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return nil, errors.New("no game loaded")
	}
	if err := s.mayEdit(gameEdit{kind: editViewer, turn: -1, player: player}); err != nil {
		return nil, err
	}
	s.viewer = nil
	if player >= 0 {
		s.viewer = &player
	}
	return s.view()
}

// seenBy makes v the game as viewer sees it.
func seenBy(sess *session.Session, v *GameView, viewer int) error {
	tm := sess.Rules().LetterDistribution().TileMapping()
	v.Viewer = &viewer
	for i := range v.Positions {
		p := &v.Positions[i]
		if p.OnTurn == viewer || !(p.Playing || p.Waiting) {
			continue
		}
		held, heldDrawn, err := heldAt(sess, v, i, viewer)
		if err != nil {
			return fmt.Errorf("turn %d: %w", i, err)
		}
		// The other's rack is unseen to the viewer; the viewer's isn't.
		if err := countRack(p.Unseen, p.Rack, tm, 1); err != nil {
			return err
		}
		if err := countRack(p.Unseen, held, tm, -1); err != nil {
			return err
		}
		p.Rack, p.Drawn, p.Held, p.HeldDrawn = "", "", held, heldDrawn
	}
	for i := range v.Turns {
		t := &v.Turns[i]
		if t.Player == viewer || t.Kind == "end" {
			continue
		}
		t.Rack = ""
		if t.Kind == "exchange" {
			if n, err := exchanged(sess, i, tm); err == nil {
				t.Move = fmt.Sprintf("exch %d", n)
			}
		}
	}
	return nil
}

// heldAt is the rack viewer holds at the position after turns moves, the
// other player on turn, and the tiles of it drawn at random. It is the
// rack they next move from, since the other's moves leave it as it is.
// When the line ends first, or a phony of the viewer's is challenged off
// before then, it is the rack the position deals them.
func heldAt(sess *session.Session, v *GameView, turns, viewer int) (string, string, error) {
	evts := sess.History().Events
	for j := turns + 1; j < len(v.Positions); j++ {
		// A phony of the viewer's challenged off gives its tiles back:
		// their next rack is the one from before the play.
		if e := evts[j-1]; e.Type == pb.GameEvent_PHONY_TILES_RETURNED && int(e.PlayerIndex) == viewer {
			break
		}
		if q := v.Positions[j]; q.OnTurn == viewer {
			return q.Rack, q.Drawn, nil
		}
	}
	g, err := sess.At(turns)
	if err != nil {
		return "", "", err
	}
	rack := g.RackLettersFor(viewer)
	tm := sess.Rules().LetterDistribution().TileMapping()
	return rack, session.Drawn(rack, sess.Known(turns, viewer), tm), nil
}

// countRack adds each tile of rack to counts sign times, dropping the
// letters it counts down to none.
func countRack(counts map[string]int, rack string, tm *tilemapping.TileMapping, sign int) error {
	if rack == "" {
		return nil
	}
	mls, err := tilemapping.ToMachineLetters(rack, tm)
	if err != nil {
		return err
	}
	for _, ml := range mls {
		l := ml.IntrinsicTileIdx().UserVisible(tm, false)
		counts[l] += sign
		if counts[l] <= 0 {
			delete(counts, l)
		}
	}
	return nil
}

// exchanged is how many tiles the exchange at a turn of the line shown
// exchanged.
func exchanged(sess *session.Session, turn int, tm *tilemapping.TileMapping) (int, error) {
	mls, err := tilemapping.ToMachineLetters(sess.History().Events[turn].Exchanged, tm)
	return len(mls), err
}
