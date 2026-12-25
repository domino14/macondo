package main

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/domino14/macondo/session"
)

// snapshot is the open game as the app keeps it to reopen (a page's
// IndexedDB: web/library.ts): the session's (session.Snapshot), and what
// the app knows of it besides.
type snapshot struct {
	Session        json.RawMessage `json:"session"`
	Source         string          `json:"source"`
	Loaded         string          `json:"loaded"`
	LexiconDefault bool            `json:"lexiconDefault"`
	// Unsaved is whether it had changes not saved as a GCG (or, in a
	// browser, kept there: saved.go); KeptAs the saved game it is, in a
	// browser, if any.
	Unsaved bool   `json:"unsaved"`
	KeptAs  string `json:"keptAs"`
	// GCGFile is the GCG file it saves to (SaveGCG), on the desktop, and
	// GCGLine the ID of the line kept there.
	GCGFile string `json:"gcgFile,omitempty"`
	GCGLine int    `json:"gcgLine,omitempty"`
}

// Snapshot is the open game, every line of it, as text to give Restore;
// "" if there is none.
func (s *GameService) Snapshot() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return "", nil
	}
	return s.snapshotLocked(savedKey(s.game) != s.saved, s.keptAs)
}

// snapshotLocked is the open game's snapshot, saying it's unsaved or not
// and kept as keptAs. s.mu is held, and there is a game.
func (s *GameService) snapshotLocked(unsaved bool, keptAs string) (string, error) {
	b, err := s.game.Snapshot()
	if err != nil {
		return "", err
	}
	sn := snapshot{Session: b, Source: s.source, Loaded: s.loaded, LexiconDefault: s.lexiconDefault, Unsaved: unsaved, KeptAs: keptAs}
	if sn.GCGFile = s.savedAsLocked(); sn.GCGFile != "" {
		sn.GCGLine = s.gcgLine.ID
	}
	out, err := json.Marshal(sn)
	return string(out), err
}

// Restore opens the game a Snapshot was made of, as it was: its lines, the
// one being looked at, whether it had unsaved changes. Reading it can take
// a while (a lexicon fetched on a first visit): a game opened meanwhile
// stays, and Restore gives nil.
func (s *GameService) Restore(snap string) (*GameView, error) {
	return s.restore(snap, false)
}

// restore is Restore; with replace, the snapshot's game replaces any open
// (a saved game reopened, saved.go).
func (s *GameService) restore(snap string, replace bool) (*GameView, error) {
	var sn snapshot
	if err := json.Unmarshal([]byte(snap), &sn); err != nil {
		return nil, fmt.Errorf("the saved game: %w", err)
	}
	if len(sn.Session) == 0 {
		return nil, errors.New("the saved game is empty")
	}
	sess, err := session.Restore(s.cfg, sn.Session)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game != nil && !replace {
		return nil, nil
	}
	s.replaceGame(sess)
	s.source, s.loaded, s.lexiconDefault = sn.Source, sn.Loaded, sn.LexiconDefault
	s.keptAs, s.gcgFile = sn.KeptAs, ""
	for _, l := range sess.Lines() {
		if l.ID == sn.GCGLine {
			s.gcgFile, s.gcgLine = sn.GCGFile, l
		}
	}
	s.saved = savedKey(sess)
	if sn.Unsaved {
		s.saved = ""
	}
	return s.view()
}
