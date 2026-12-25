package main

import (
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/gcgio"
	"github.com/domino14/macondo/session"
)

// Notes on moves, the players' names, and the game written as a GCG.

// SetNote sets the note on the move at a turn ("" for none). A game as
// loaded stays so.
func (s *GameService) SetNote(turn int, text string) (*GameView, error) {
	return s.annotate(gameEdit{kind: editNote, turn: turn, player: -1}, func(g *session.Session) error { return g.SetNote(turn, text) })
}

// SetPlayers names the players, the one who went first first. A game as
// loaded stays so.
func (s *GameService) SetPlayers(names []string) (*GameView, error) {
	if len(names) != 2 {
		return nil, errors.New("name both players")
	}
	return s.annotate(gameEdit{kind: editNote, turn: -1, player: -1}, func(g *session.Session) error { return g.SetPlayers([2]string{names[0], names[1]}) })
}

// GCG is the line shown written as a GCG: the lexicon, the players, the
// moves with their notes, and the racks known at its end. A line that
// ends just after a player went out, the other yet to let the play stand
// or challenge it, is written with the play let stand: its rack points.
func (s *GameService) GCG() (string, error) {
	if _, err := s.lookAtGame(lookRecord); err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return "", errors.New("no game loaded")
	}
	return gcgOf(s.game)
}

// gcgOf is a game's line shown, written as a GCG (GCG).
func gcgOf(sess *session.Session) (string, error) {
	h, err := sess.Record()
	if err != nil {
		return "", err
	}
	if h.StartingCgp != "" {
		return "", errors.New("a game that starts from a position (a CGP) can't be written as a GCG, which starts from the empty board")
	}
	return gcgio.GameHistoryToGCG(h, true)
}

// lineGCG is a game's line id written as a GCG; the line shown stays the
// one shown.
func lineGCG(sess *session.Session, id int) (string, error) {
	shown := sess.Line().ID
	if err := sess.Switch(id); err != nil {
		return "", err
	}
	defer func() { _ = sess.Switch(shown) }()
	return gcgOf(sess)
}

// CGP is the position after turns written as a CGP, as the engine is
// given it: the rack on turn when the record says it, the opponent's
// tiles as far as they are known, the scores (as written down, when the
// searches use them), and the move that led to it.
func (s *GameService) CGP(turns int) (string, error) {
	g, sess, err := s.at(lookPosition, turns)
	if err != nil {
		return "", err
	}
	return readPosition(g, sess, turns), nil
}

// CopyCGP puts the position after turns, written as a CGP, on the
// clipboard, and returns it.
func (s *GameService) CopyCGP(turns int) (string, error) {
	cgp, err := s.CGP(turns)
	if err != nil {
		return "", err
	}
	if !hostClipboard(cgp) {
		return "", errors.New("couldn't put the CGP on the clipboard")
	}
	return cgp, nil
}

var unsafeName = regexp.MustCompile(`[^\pL\pN_-]+`)

// gcgName is the file a game is suggested to be saved as: the GCG it was
// loaded from, or its players' names.
func gcgName(source string, players []string) (dir, name string) {
	if source != "" && strings.EqualFold(filepath.Ext(source), ".gcg") {
		if _, err := os.Stat(source); err == nil {
			return filepath.Dir(source), filepath.Base(source)
		}
	}
	var parts []string
	for _, p := range players {
		parts = append(parts, strings.Trim(unsafeName.ReplaceAllString(p, "_"), "_"))
	}
	return "", strings.Join(parts, "-vs-") + ".gcg"
}

// ExportGCG writes the line shown as a GCG, to a file the user picks; the
// file's path, "" if they cancelled. On the desktop the game then saves
// there again (SaveGCG): the game's Save as GCG, where SaveGCG is its
// Save.
func (s *GameService) ExportGCG() (string, error) {
	if _, err := s.lookAtGame(lookRecord); err != nil {
		return "", err
	}
	s.mu.Lock()
	if s.game == nil {
		s.mu.Unlock()
		return "", errors.New("no game loaded")
	}
	sess, source, line := s.game, s.source, s.game.Line()
	gcg, err := gcgOf(sess)
	var v *GameView
	if err == nil {
		v, err = s.view()
	}
	s.mu.Unlock()
	if err != nil {
		return "", err
	}
	dir, name := gcgName(source, v.Players)
	path, err := hostSaveFile(name, dir, [2]string{"Games (*.gcg)", "*.gcg"})
	if err != nil || path == "" {
		return "", err
	}
	if filepath.Ext(path) == "" {
		path += ".gcg"
	}
	if err := writeGCG(path, gcg); err != nil {
		return "", err
	}
	s.mu.Lock()
	if s.game == sess {
		s.saved = savedKey(sess)
		// A browser's GCG is a download, not a file to save to again.
		if !keepsGames {
			s.gcgFile, s.gcgLine = path, line
		}
	}
	s.mu.Unlock()
	return path, nil
}

// SaveGCG saves the game to its GCG file, the one it was opened from
// (openedGCG) or last saved as (ExportGCG), the line kept there: the
// file's path. "" if it has none, or that line is gone: then ExportGCG
// asks where.
func (s *GameService) SaveGCG() (string, error) {
	if _, err := s.lookAtGame(lookRecord); err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	path := s.savedAsLocked()
	if path == "" {
		return "", nil
	}
	gcg, err := lineGCG(s.game, s.gcgLine.ID)
	if err != nil {
		return "", err
	}
	if err := writeGCG(path, gcg); err != nil {
		return "", err
	}
	s.saved = savedKey(s.game)
	return path, nil
}

// openedGCG is the GCG file a game loaded from source saves to (SaveGCG):
// source, if it's a file on the desktop; "" for a web address, a Woogles
// or cross-tables game, or any other source, and in a browser, whose files
// are uploads.
func openedGCG(source string) string {
	if keepsGames || !strings.EqualFold(filepath.Ext(source), ".gcg") {
		return ""
	}
	if p := gamesource.Name(source); filepath.IsAbs(p) {
		return p
	}
	return ""
}

// savedAsLocked is the GCG file the open game saves to (SaveGCG), "" if
// none: the game wasn't opened from one or saved as one, or the line kept
// there is gone. s.mu is held.
func (s *GameService) savedAsLocked() string {
	if s.game == nil || s.gcgFile == "" {
		return ""
	}
	if !slices.Contains(s.game.Lines(), s.gcgLine) {
		return ""
	}
	return s.gcgFile
}

// writeGCG writes a GCG to path, over the file there if any.
func writeGCG(path, gcg string) error {
	return replaceFile(path, []byte(gcg), 0o644)
}

// SaveImage writes a picture of the board (a PNG as a data URL, as a
// canvas gives it) to a file the user picks, suggested as name; the file's
// path, "" if they cancelled.
func (s *GameService) SaveImage(dataURL, name string) (string, error) {
	b64, ok := strings.CutPrefix(dataURL, "data:image/png;base64,")
	if !ok {
		return "", errors.New("not a PNG")
	}
	png, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return "", err
	}
	path, err := hostSaveFile(name, "", [2]string{"Images (*.png)", "*.png"})
	if err != nil || path == "" {
		return "", err
	}
	if filepath.Ext(path) == "" {
		path += ".png"
	}
	if err := replaceFile(path, png, 0o644); err != nil {
		return "", err
	}
	return path, nil
}

// ImageName is the file a picture of the board at a turn is suggested to
// be saved as: the game's (as gcgName names it) and the turn.
func (s *GameService) ImageName(turn int) string {
	s.mu.Lock()
	source := s.source
	v, err := s.view()
	s.mu.Unlock()
	var players []string
	if err == nil {
		players = v.Players
	}
	_, name := gcgName(source, players)
	return fmt.Sprintf("%s-move-%d.png", strings.TrimSuffix(name, filepath.Ext(name)), turn+1)
}
