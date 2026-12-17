package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/rs/zerolog/log"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/session"
)

// Quitting with changes not saved: the app asks first (the "confirm-quit" event),
// and the frontend saves the game, quits without saving (Quit), or stays.
//
// A page that can't ask quits without asking, the game kept to reopen at
// the next start (keepToReopen, Reopen): one that doesn't say it's asking
// (QuitAsked) within quitAnswerWait is gone, as WebKit's processes are
// after a Ctrl+C in the terminal that started the app (they're in its
// process group). So does a Ctrl+C or a kill of the app itself (main.go).

// quitAnswerWait is how long the page has to say it's asking whether to
// quit (a variable for tests).
var quitAnswerWait = 5 * time.Second

// ReopenFileName is the game kept to reopen, beside the settings file.
const ReopenFileName = "reopen-game.json"

// savedKey is a key of a game's lines' records, which any edit changes:
// moves, racks, notes, names.
func savedKey(sess *session.Session) string {
	sum := sha256.New()
	opts := proto.MarshalOptions{Deterministic: true}
	for _, l := range sess.Lines() {
		b, _ := opts.Marshal(l.History())
		fmt.Fprintf(sum, "%d:%d:", l.ID, len(b))
		sum.Write(b)
	}
	return fmt.Sprintf("%x", sum.Sum(nil))
}

// Unsaved is whether the game has changes not saved since it was loaded,
// started or last saved as a GCG.
func (s *GameService) Unsaved() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.game != nil && savedKey(s.game) != s.saved
}

// holdQuit is whether the app should stay open as it's asked to quit or
// close its window: the game has changes not saved, and the user hasn't
// said to quit without them. Then the frontend is asked what to do.
func (s *GameService) holdQuit() bool {
	if s.quitting.Load() || !s.Unsaved() {
		return false
	}
	if s.onQuit != nil {
		s.onQuit()
		return true
	}
	n := s.quitAsks.Add(1)
	hostEmit("confirm-quit")
	go func() {
		time.Sleep(quitAnswerWait)
		if s.quitAnswers.Load() >= n || s.quitting.Load() {
			return
		}
		log.Warn().Msg("the page didn't ask whether to quit: quitting, the game kept to reopen")
		s.quitKeeping()
	}()
	return true
}

// QuitAsked is the page saying it's asking whether to quit (it had the
// "confirm-quit" event): it's there to.
func (s *GameService) QuitAsked() {
	s.quitAnswers.Store(s.quitAsks.Load())
}

// quitKeeping quits without asking, a game with changes not saved kept to
// reopen at the next start.
func (s *GameService) quitKeeping() {
	if s.Unsaved() {
		if err := s.keepToReopen(); err != nil {
			log.Err(err).Msg("could not keep the game to reopen")
		}
	}
	s.Quit()
}

// reopenPath is the game kept to reopen's file; "" without a settings
// file (tests, which keep none).
func (s *GameService) reopenPath() string {
	if s.settingsPath == "" {
		return ""
	}
	return filepath.Join(filepath.Dir(s.settingsPath), ReopenFileName)
}

// keepToReopen writes the open game, every line of it, to reopen at the
// next start.
func (s *GameService) keepToReopen() error {
	path := s.reopenPath()
	if path == "" {
		return errors.New("no settings folder to keep it in")
	}
	snap, err := s.Snapshot()
	if err != nil || snap == "" {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".part"
	if err := os.WriteFile(tmp, []byte(snap), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// Reopen opens the game kept when the app last quit without asking, as
// it was, its changes still not saved, and its file goes; nil if there is
// none, or a game is open (it's kept for the next start then).
func (s *GameService) Reopen() (*GameView, error) {
	path := s.reopenPath()
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	v, err := s.restore(string(b), false)
	if err != nil {
		// Not a game this app can open: set aside, not asked about again.
		_ = os.Rename(path, path+".bad")
		return nil, fmt.Errorf("the game kept when Macondo quit: %w", err)
	}
	if v == nil {
		return nil, nil
	}
	if err := os.Remove(path); err != nil {
		log.Err(err).Msg("could not remove the game kept to reopen")
	}
	v.Copy = "Macondo quit before this game was saved, and kept it: here it is as it was. Save it as a GCG to keep it."
	return v, nil
}

// Quit quits the app, changes not saved or not.
func (s *GameService) Quit() {
	s.quitting.Store(true)
	hostQuit()
}
