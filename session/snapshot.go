package session

import (
	"encoding/json"
	"errors"
	"fmt"

	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// snapshotVersion is the form Snapshot writes.
const snapshotVersion = 1

type snapshot struct {
	Version int            `json:"version"`
	Lines   []snapshotLine `json:"lines"`
	// Cur is the current line's ID.
	Cur     int  `json:"cur"`
	NextID  int  `json:"nextID"`
	Guessed bool `json:"guessed,omitempty"`
}

type snapshotLine struct {
	ID int `json:"id"`
	// History is the line's record, as the protocol buffer's bytes.
	History []byte `json:"history"`
}

// Snapshot is the session as bytes to keep and Restore: every line's whole
// record (moves, racks, notes), the line being looked at, and whether the
// challenge rule was guessed. Unlike a GCG, it holds the variations.
func (s *Session) Snapshot() ([]byte, error) {
	sn := snapshot{Version: snapshotVersion, Cur: s.lines.cur.ID, NextID: s.lines.nextID, Guessed: s.guessed}
	opts := proto.MarshalOptions{Deterministic: true}
	for _, l := range s.lines.lines {
		b, err := opts.Marshal(l.history)
		if err != nil {
			return nil, err
		}
		sn.Lines = append(sn.Lines, snapshotLine{ID: l.ID, History: b})
	}
	return json.Marshal(sn)
}

// Restore is the session a Snapshot was made of. A record that no longer
// replays (a lexicon it names is gone, say) is an error; a rack in one that
// contradicts its exchanges, as earlier versions let be set, is dropped.
func Restore(cfg *config.Config, data []byte) (*Session, error) {
	var sn snapshot
	if err := json.Unmarshal(data, &sn); err != nil {
		return nil, fmt.Errorf("the saved game: %w", err)
	}
	if sn.Version != snapshotVersion || len(sn.Lines) == 0 {
		return nil, errors.New("the saved game is in a form this version doesn't read")
	}
	ls := &Lines{nextID: sn.NextID}
	for _, l := range sn.Lines {
		h := &pb.GameHistory{}
		if err := proto.Unmarshal(l.History, h); err != nil {
			return nil, fmt.Errorf("the saved game: %w", err)
		}
		line := &Line{ID: l.ID, history: h}
		ls.lines = append(ls.lines, line)
		if l.ID == sn.Cur {
			ls.cur = line
		}
		ls.nextID = max(ls.nextID, l.ID+1)
	}
	if ls.cur == nil {
		return nil, errors.New("the saved game has no current line")
	}
	main := ls.lines[0].history
	var s *Session
	if main.StartingCgp != "" {
		// A game from a position: its moves go on from there.
		c, err := FromCGP(cfg, main.StartingCgp)
		if err != nil {
			return nil, err
		}
		s = c
	} else {
		g, err := gamesource.Game(cfg, main)
		if err != nil {
			return nil, err
		}
		s = newSession(g.Rules(), main)
	}
	s.lines = ls
	s.guessed = sn.Guessed
	for _, l := range ls.lines {
		if _, err := s.LineAt(l, len(l.history.Events)); err != nil {
			return nil, fmt.Errorf("the saved game doesn't replay: %w", err)
		}
		h, err := s.dropUnfitRacks(l.history)
		if err != nil {
			return nil, fmt.Errorf("the saved game doesn't replay: %w", err)
		}
		l.history = h
	}
	return s, nil
}
