package main

import (
	"crypto/sha256"
	"fmt"

	"github.com/wailsapp/wails/v3/pkg/application"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/session"
)

// Quitting with changes not saved: the app asks first (the "confirm-quit" event),
// and the frontend saves the game, quits without saving (Quit), or stays.

func init() {
	application.RegisterEvent[application.Void]("confirm-quit")
}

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
	} else if app := application.Get(); app != nil {
		app.Event.Emit("confirm-quit")
	}
	return true
}

// Quit quits the app, changes not saved or not.
func (s *GameService) Quit() {
	s.quitting.Store(true)
	if app := application.Get(); app != nil {
		app.Quit()
	}
}
