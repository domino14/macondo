package main

import (
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/wailsapp/wails/v3/pkg/application"

	"github.com/domino14/macondo/gcgio"
	"github.com/domino14/macondo/session"
)

// Notes on moves, the players' names, and the game written as a GCG.

// SetNote sets the note on the move at a turn ("" for none). A game as
// loaded stays so.
func (s *GameService) SetNote(turn int, text string) (*GameView, error) {
	return s.annotate(func(g *session.Session) error { return g.SetNote(turn, text) })
}

// SetPlayers names the players, the one who went first first. A game as
// loaded stays so.
func (s *GameService) SetPlayers(names []string) (*GameView, error) {
	if len(names) != 2 {
		return nil, errors.New("name both players")
	}
	return s.annotate(func(g *session.Session) error { return g.SetPlayers([2]string{names[0], names[1]}) })
}

// GCG is the line shown written as a GCG: the lexicon, the players, the
// moves with their notes, and the racks known at its end. A line that
// ends just after a player went out, the other yet to let the play stand
// or challenge it, is written with the play let stand: its rack points.
func (s *GameService) GCG() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return "", errors.New("no game loaded")
	}
	h, err := s.game.Record()
	if err != nil {
		return "", err
	}
	if h.StartingCgp != "" {
		return "", errors.New("a game that starts from a position (a CGP) can't be written as a GCG, which starts from the empty board")
	}
	return gcgio.GameHistoryToGCG(h, true)
}

// CGP is the position after turns written as a CGP, as the engine is
// given it: the rack on turn when the record says it, the opponent's
// tiles as far as they are known, the scores (as written down, when the
// searches use them), and the move that led to it.
func (s *GameService) CGP(turns int) (string, error) {
	g, sess, err := s.at(turns)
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
	if !application.Get().Clipboard.SetText(cgp) {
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
// file's path, "" if they cancelled.
func (s *GameService) ExportGCG() (string, error) {
	gcg, err := s.GCG()
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	source := s.source
	v, err := s.view()
	s.mu.Unlock()
	if err != nil {
		return "", err
	}
	dir, name := gcgName(source, v.Players)
	d := application.Get().Dialog.SaveFile().
		SetFilename(name).
		AddFilter("Games (*.gcg)", "*.gcg").
		CanCreateDirectories(true)
	if dir != "" {
		d.SetDirectory(dir)
	}
	path, err := d.PromptForSingleSelection()
	if err != nil || path == "" {
		return "", err
	}
	if filepath.Ext(path) == "" {
		path += ".gcg"
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(gcg), 0o644); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, path); err != nil {
		return "", err
	}
	s.mu.Lock()
	if s.game != nil {
		s.saved = savedKey(s.game)
	}
	s.mu.Unlock()
	return path, nil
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
	path, err := application.Get().Dialog.SaveFile().
		SetFilename(name).
		AddFilter("Images (*.png)", "*.png").
		CanCreateDirectories(true).
		PromptForSingleSelection()
	if err != nil || path == "" {
		return "", err
	}
	if filepath.Ext(path) == "" {
		path += ".png"
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, png, 0o644); err != nil {
		return "", err
	}
	return path, os.Rename(tmp, path)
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
