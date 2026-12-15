package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Games saved in a browser. The analysis board has no files of its own to
// save a game to (a GCG it writes is a download), so its Save keeps the
// game in the page's IndexedDB: every line and the notes, as a snapshot
// (snapshot.go). The Library lists them, to reopen or
// delete. The desktop app saves GCG files (ExportGCG) and keeps none:
// keepsGames (host_desktop.go, host_js.go) is the one switch, and the
// frontend's saveGame the one place it chooses.

// SavedGame is a game saved in the browser: its ID, its players, lexicon,
// events (of the line saved as the game's own) and lines, when it was
// saved (unix ms), and what it was loaded from ("" for a game started
// here).
type SavedGame struct {
	ID      string    `json:"id"`
	Players [2]string `json:"players"`
	Lexicon string    `json:"lexicon"`
	Events  int       `json:"events"`
	Lines   int       `json:"lines"`
	When    int64     `json:"when"`
	Source  string    `json:"source"`
}

// savedRecord is a saved game as IndexedDB keeps it: what the Library
// shows, and the snapshot that reopens it.
type savedRecord struct {
	SavedGame
	Snapshot string `json:"snapshot"`
}

var errNoGame = errors.New("there's no game to save")

// savedPrefix names a saved game as a source to load: saved:<id> (Load).
const savedPrefix = "saved:"

// KeepGame saves the open game in the browser, over the saved game it
// was reopened from (or saved as before), else as a new one: its ID.
func (s *GameService) KeepGame() (string, error) {
	if !keepsGames {
		return "", errors.New("the desktop app saves games as GCG files")
	}
	s.mu.Lock()
	if s.game == nil {
		s.mu.Unlock()
		return "", errNoGame
	}
	sess, key := s.game, savedKey(s.game)
	id := s.keptAs
	if id == "" {
		id = "g" + strconv.FormatInt(time.Now().UnixMilli(), 36)
	}
	snap, err := s.snapshotLocked(false, id)
	if err != nil {
		s.mu.Unlock()
		return "", err
	}
	h := sess.History()
	rec := savedRecord{SavedGame{ID: id, Lexicon: h.Lexicon, Events: len(h.Events), Lines: len(sess.Lines()),
		When: time.Now().UnixMilli(), Source: s.source}, snap}
	for i, p := range h.Players {
		if i < 2 {
			rec.Players[i] = strings.TrimSpace(p.RealName)
			if rec.Players[i] == "" {
				rec.Players[i] = p.Nickname
			}
		}
	}
	s.mu.Unlock()
	b, err := json.Marshal(rec)
	if err != nil {
		return "", err
	}
	if err := hostKeepGame(id, string(b)); err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// Saved as it was: changes since are still unsaved.
	if s.game == sess {
		s.keptAs, s.saved = id, key
	}
	return id, nil
}

// SavedGames are the games saved in the browser, the last saved first.
func (s *GameService) SavedGames() ([]SavedGame, error) {
	recs, err := s.savedRecords()
	if err != nil {
		return nil, err
	}
	out := make([]SavedGame, len(recs))
	for i, r := range recs {
		out[i] = r.SavedGame
	}
	return out, nil
}

// savedRecords are the saved games with their snapshots, the last saved
// first; none where nothing is kept.
func (s *GameService) savedRecords() ([]savedRecord, error) {
	if !keepsGames {
		return []savedRecord{}, nil
	}
	raws, err := hostSavedGames()
	if err != nil {
		return nil, err
	}
	recs := []savedRecord{}
	for _, raw := range raws {
		var r savedRecord
		if json.Unmarshal([]byte(raw), &r) == nil && r.ID != "" {
			recs = append(recs, r)
		}
	}
	slices.SortFunc(recs, func(a, b savedRecord) int { return cmp.Compare(b.When, a.When) })
	return recs, nil
}

// OpenSavedGame opens a game saved in the browser, in place of the open
// one (the frontend asks first if that one has changes not saved).
func (s *GameService) OpenSavedGame(id string) (*GameView, error) {
	recs, err := s.savedRecords()
	if err != nil {
		return nil, err
	}
	i := slices.IndexFunc(recs, func(r savedRecord) bool { return r.ID == id })
	if i < 0 {
		return nil, errors.New("that game isn't saved in this browser any more")
	}
	s.StopSim()
	s.StopEndgame()
	s.StopPeg()
	s.StopExplain()
	s.StopAnalysis()
	return s.restore(recs[i].Snapshot, true)
}

// DeleteSavedGame deletes a game saved in the browser. The open game, if
// it was that one, is no longer saved.
func (s *GameService) DeleteSavedGame(id string) error {
	if err := hostForgetGame(id); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.keptAs == id {
		s.keptAs, s.saved = "", ""
	}
	return nil
}
