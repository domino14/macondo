package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/siuengine"
)

// The lexica: those Woogles plays, which Macondo downloads from woogles.io
// (the word graph, and the leave values where there are some), and any
// others on disk. A game in a lexicon not on disk downloads it when it
// loads; here they can be downloaded ahead, with their progress.

// lexiconAbout says what each lexicon Woogles plays is.
var lexiconAbout = map[string]string{
	"NWL23":    "NASPA Word List 2023: North America",
	"NWL20":    "NASPA Word List 2020",
	"CSW24":    "Collins Scrabble Words 2024: most of the world",
	"CSW21":    "Collins Scrabble Words 2021",
	"ECWL":     "Common English: everyday words",
	"FRA24":    "French",
	"RD29":     "German",
	"NSF25":    "Norwegian",
	"DISC2":    "Catalan",
	"FILE2017": "Spanish",
	"OSPS50":   "Polish",
}

// LexiconInfo is a lexicon: its name, what it is, whether Woogles
// publishes it, whether it's on this computer (and its files' size), and
// whether it's the default, which new games and positions without one use.
// Made is set for one made here from a word list (MakeLexicon).
type LexiconInfo struct {
	Name      string        `json:"name"`
	About     string        `json:"about"`
	Published bool          `json:"published"`
	OnDisk    bool          `json:"onDisk"`
	Bytes     int64         `json:"bytes"`
	Default   bool          `json:"default"`
	Made      *LexiconMaker `json:"made"`
	// Leaves names the leave values its games are played with: its own
	// (Name), a relative's (CSW24), or "" for none on this computer, where
	// plays are valued by score alone.
	Leaves string `json:"leaves"`
	// AddedLeaves is the file its own leave values were added from
	// (AddLeaves), "" if they weren't.
	AddedLeaves string `json:"addedLeaves"`
	// Tiles is the letter distribution it plays with, "" if nothing tells;
	// AskTiles is whether that is the user's to say (SetLexiconTiles): its
	// name doesn't tell, nor was it made here.
	Tiles    string `json:"tiles"`
	AskTiles bool   `json:"askTiles"`
}

// LexiconMaker is what a lexicon made here was made from: the word list's
// file name, its letter distribution, its words, and when (unix ms). It's
// kept beside the word graph (lexicon.UserMarkerSuffix).
type LexiconMaker struct {
	From         string `json:"from"`
	Distribution string `json:"distribution"`
	Words        int    `json:"words"`
	When         int64  `json:"when"`
}

// LexiconProgress is a lexicon's download: the bytes so far and in all
// (-1 unknown), and its stage: "download", "done" or "failed" (Error says
// why).
type LexiconProgress struct {
	Name  string `json:"name"`
	Done  int64  `json:"done"`
	Total int64  `json:"total"`
	Stage string `json:"stage"`
	Error string `json:"error"`
}

// lexiconDir is where the lexica's files are.
func (s *GameService) lexiconDir() string {
	return filepath.Join(s.cfg.GetString(config.ConfigDataPath), "lexica", "gaddag", s.cfg.GetString(config.ConfigKWGPathPrefix))
}

// LexiconList are the lexica: Woogles's, then any others on disk, each in
// the alphabet's order.
func (s *GameService) LexiconList() []LexiconInfo {
	def := strings.ToUpper(s.cfg.GetString(config.ConfigDefaultLexicon))
	dir := s.lexiconDir()
	info := func(name string) LexiconInfo {
		l := LexiconInfo{Name: name, About: lexiconAbout[name], Default: name == def}
		_, l.Published = lexiconAbout[name]
		if b, err := os.ReadFile(filepath.Join(dir, name+lexicon.UserMarkerSuffix)); err == nil {
			var m LexiconMaker
			if json.Unmarshal(b, &m) == nil {
				l.Made = &m
			}
		}
		for _, ext := range []string{".kwg", dataloaders.LeavesExtension} {
			if fi, err := os.Stat(filepath.Join(dir, name+ext)); err == nil {
				l.Bytes += fi.Size()
				l.OnDisk = l.OnDisk || ext == ".kwg"
			}
		}
		l.Leaves = dataloaders.GameLeavesOnDisk(s.cfg.WGLConfig(), name, false).Using
		l.AddedLeaves = lexicon.AddedLeaves(s.cfg.WGLConfig(), name)
		l.Tiles, _ = lexicon.Tiles(s.cfg.WGLConfig(), name)
		l.AskTiles = lexicon.AskTiles(s.cfg.WGLConfig(), name)
		return l
	}
	var out []LexiconInfo
	for _, n := range slices.Sorted(func(yield func(string) bool) {
		for n := range lexiconAbout {
			if !yield(n) {
				return
			}
		}
	}) {
		out = append(out, info(n))
	}
	if files, err := os.ReadDir(dir); err == nil {
		for _, f := range files {
			if name, ok := strings.CutSuffix(f.Name(), ".kwg"); ok && !f.IsDir() {
				if _, ok := lexiconAbout[name]; !ok {
					out = append(out, info(name))
				}
			}
		}
	}
	return out
}

// lexiconDownloads are the downloads under way, by lexicon.
var lexiconDownloads sync.Map

// DownloadLexicon downloads a lexicon Woogles plays, or brings the copy on
// disk up to date, saying how it goes with "lexicon" events. It returns at
// once.
func (s *GameService) DownloadLexicon(name string) error {
	name = strings.ToUpper(strings.TrimSpace(name))
	if _, ok := lexiconAbout[name]; !ok {
		return fmt.Errorf("Woogles doesn't publish a lexicon %q", name)
	}
	if _, busy := lexiconDownloads.LoadOrStore(name, true); busy {
		return errors.New("that lexicon is already downloading")
	}
	go func() {
		defer lexiconDownloads.Delete(name)
		s.emitLexicon(s.downloadLexicon(name, s.emitLexicon))
	}()
	return nil
}

// downloadLexicon downloads a lexicon's word graph, then its leave values
// if it has some, reporting each file's bytes; it says how it ended.
func (s *GameService) downloadLexicon(name string, report func(LexiconProgress)) LexiconProgress {
	cfg := s.cfg.WGLConfig()
	// Asked for, so looked for again, whatever was found earlier (a file
	// may have been deleted since).
	lexicon.Forget(name)
	var last time.Time
	progress := func(done, total int64) {
		if time.Since(last) > 200*time.Millisecond || done == total {
			last = time.Now()
			report(LexiconProgress{Name: name, Done: done, Total: total, Stage: "download"})
		}
	}
	err := lexicon.EnsureLexiconFileProgress(name, ".kwg", cfg, progress)
	if err == nil {
		err = lexicon.EnsureLexiconFileProgress(name, dataloaders.LeavesExtension, cfg, progress)
		if errors.Is(err, lexicon.ErrNotPublished) {
			err = nil
		} else if err != nil {
			err = fmt.Errorf("its leave values: %w", err)
		}
	}
	if err != nil {
		log.Err(err).Str("lexicon", name).Msg("downloading the lexicon")
		return LexiconProgress{Name: name, Stage: "failed", Error: err.Error()}
	}
	return LexiconProgress{Name: name, Stage: "done"}
}

func (s *GameService) emitLexicon(p LexiconProgress) {
	hostEmit("lexicon", p)
}

// SetDefaultLexicon makes a lexicon on disk the default, which new games
// and positions without one use, the shell's too: it's kept in
// config.yaml (default-lexicon, and its tiles, default-letter-distribution).
func (s *GameService) SetDefaultLexicon(name string) error {
	name = strings.ToUpper(strings.TrimSpace(name))
	if _, err := os.Stat(filepath.Join(s.lexiconDir(), name+".kwg")); err != nil {
		return fmt.Errorf("%s isn't on this computer: download it first", name)
	}
	ld, err := lexicon.Tiles(s.cfg.WGLConfig(), name)
	if err != nil {
		return fmt.Errorf("Macondo can't tell which tiles %s plays with", name)
	}
	// Its tiles too, as the shell's `set lexicon` keeps them.
	s.cfg.Persist(config.ConfigDefaultLexicon, name)
	s.cfg.Persist(config.ConfigDefaultLetterDistribution, ld)
	return s.cfg.Write()
}

// SetLexiconTiles keeps which tiles (a letter distribution's name) a
// lexicon plays with, where the user has to say (LexiconInfo's AskTiles).
func (s *GameService) SetLexiconTiles(name, tiles string) error {
	name = strings.ToUpper(strings.TrimSpace(name))
	if !lexiconNameRe.MatchString(name) {
		return fmt.Errorf("%q isn't a lexicon's name", name)
	}
	if !lexicon.AskTiles(s.cfg.WGLConfig(), name) {
		return nil // known
	}
	return lexicon.SetTiles(s.cfg.WGLConfig(), name, tiles)
}

// OpenLeaves asks for a leave file and returns its path, "" if none was
// chosen.
func (s *GameService) OpenLeaves() (string, error) {
	return hostOpenFile("Pick a leave file", [][2]string{{"Leave values (*.klv2)", "*.klv2"}})
}

var errChangingLeaves = errors.New("a lexicon's leave values are being changed: try again")

// AddLeaves makes the leave file at path (a .klv2) a lexicon's own leave
// values, in place of any it had: one on this computer that Woogles
// doesn't publish. The next search plays with them. tiles are those the
// lexicon is shown with where the user has to say (LexiconInfo's AskTiles)
// and may not have yet, "" otherwise: leaves of others are refused.
func (s *GameService) AddLeaves(name, path, tiles string) error {
	return s.changeLeaves(name, func() error { return lexicon.AddLeaves(s.cfg.WGLConfig(), name, path, tiles) })
}

// RemoveLeaves removes the leave values AddLeaves added to a lexicon,
// which has those it had before again, or borrows a relative's.
func (s *GameService) RemoveLeaves(name string) error {
	return s.changeLeaves(name, func() error { return lexicon.RemoveLeaves(s.cfg.WGLConfig(), name) })
}

// changeLeaves changes a lexicon's leave values, and has the engine, which
// keeps those it has read, start afresh; not while it analyzes a game.
func (s *GameService) changeLeaves(name string, change func() error) error {
	if !lexiconNameRe.MatchString(name) {
		return fmt.Errorf("%q isn't a lexicon's name", name)
	}
	if _, ok := lexiconAbout[name]; ok {
		return fmt.Errorf("Woogles publishes %s's leave values", name)
	}
	if _, err := os.Stat(filepath.Join(s.lexiconDir(), name+".kwg")); err != nil {
		return fmt.Errorf("%s isn't on this computer", name)
	}
	if err := s.engine.hold(errChangingLeaves); err != nil {
		return err
	}
	defer s.engine.release()
	if err := change(); err != nil {
		return err
	}
	s.engine.close()
	return nil
}

// TileSets are the letter distributions a lexicon can play with, in the
// alphabet's order: those in the data folder, but the 21x21 board's
// (_super), which go with a variant, and OMGNums' equations.
func (s *GameService) TileSets() []string {
	out := []string{}
	files, _ := os.ReadDir(filepath.Join(s.cfg.GetString(config.ConfigDataPath), "letterdistributions"))
	for _, f := range files {
		if n := f.Name(); !f.IsDir() && !strings.ContainsAny(n, "._") && n != game.OMGNumsDistribution {
			out = append(out, n)
		}
	}
	return out
}

// LexiconMade is what making a lexicon from a word list did: its words,
// the lines of the list that tried to be words, those that weren't, and
// the first few of them ("line 12 unknown_letter: CO-OP").
type LexiconMade struct {
	Name     string   `json:"name"`
	Words    int      `json:"words"`
	Lines    int      `json:"lines"`
	Skipped  int      `json:"skipped"`
	Examples []string `json:"examples"`
}

// A made lexicon's name: a word graph's file name, as the engine takes them.
var lexiconNameRe = regexp.MustCompile(`^[A-Z0-9_-]{1,32}$`)

// The engine's count of a word list's words.
var lexiconCountRe = regexp.MustCompile(`^info string lexicon \S+ (\d+) words from (\d+) lines, (\d+) skipped$`)

// MakeLexicon makes the lexicon name (upper case) from the word list at
// path, one word to a line (a definition after it, or marks around it,
// are left out), in English letters: the engine writes its word graph
// beside the others (lexicon make), and here a note of what it was made
// from, which keeps a published lexicon of the name from replacing it. A
// lexicon Woogles publishes is downloaded, not made.
func (s *GameService) MakeLexicon(name, path string) (*LexiconMade, error) {
	name = strings.ToUpper(strings.TrimSpace(name))
	if !lexiconNameRe.MatchString(name) {
		return nil, errors.New("a lexicon's name is letters, digits, - and _, at most 32 of them")
	}
	if _, ok := lexiconAbout[name]; ok {
		return nil, fmt.Errorf("Woogles publishes %s: download it instead", name)
	}
	if path = strings.TrimSpace(path); path == "" {
		return nil, errors.New("pick the word list")
	}
	if strings.ContainsAny(path, "\r\n") {
		return nil, errors.New("the word list's path can't have a line break")
	}
	const dist = "english"
	// In a browser, the engine's worker reads it from the page.
	if err := hostEngineFile(path); err != nil {
		return nil, fmt.Errorf("there's no file %s", path)
	}
	eng, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	made := &LexiconMade{Name: name, Examples: []string{}}
	err = eng.Stream(context.Background(), fmt.Sprintf("lexicon make %s dist %s from %s", name, dist, path), "lexiconok", func(l string) {
		if m := lexiconCountRe.FindStringSubmatch(l); m != nil {
			made.Words, _ = strconv.Atoi(m[1])
			made.Lines, _ = strconv.Atoi(m[2])
			made.Skipped, _ = strconv.Atoi(m[3])
		} else if ex, ok := strings.CutPrefix(l, "info string lexicon skipped "); ok {
			made.Examples = append(made.Examples, ex)
		}
	})
	if err != nil {
		var refused *siuengine.RefusedError
		if errors.As(err, &refused) {
			return made, lexiconRefusal(name, path, refused.Msg)
		}
		return nil, err
	}
	m := LexiconMaker{From: filepath.Base(path), Distribution: dist, Words: made.Words, When: time.Now().UnixMilli()}
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(s.lexiconDir(), name+lexicon.UserMarkerSuffix), b, 0o644); err != nil {
		return nil, fmt.Errorf("%s was made, but its note couldn't be written: %w", name, err)
	}
	// A game that found it missing finds it now.
	lexicon.Forget(name)
	return made, nil
}

// DeleteLexicon removes a lexicon made here from a word list (its word
// graph, its note, its word map); the engine starts afresh, so as not to
// play it from memory.
func (s *GameService) DeleteLexicon(name string) error {
	dir := s.lexiconDir()
	if !lexiconNameRe.MatchString(name) || !lexicon.UserMade(dir, name) {
		return fmt.Errorf("%s wasn't made here: only those can be deleted", name)
	}
	// A lexicon made later under its name starts without these.
	if lexicon.AddedLeaves(s.cfg.WGLConfig(), name) != "" {
		if err := lexicon.RemoveLeaves(s.cfg.WGLConfig(), name); err != nil {
			return err
		}
	}
	for _, p := range []string{
		filepath.Join(dir, name+".kwg"),
		filepath.Join(dir, name+lexicon.UserMarkerSuffix),
		filepath.Join(s.cfg.GetString(config.ConfigDataPath), "lexica", name+".wmp"),
	} {
		if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	lexicon.Forget(name)
	s.engine.close()
	return nil
}

// lexiconRefusal says why the engine didn't make a lexicon.
func lexiconRefusal(name, path, msg string) error {
	code, _, _ := strings.Cut(msg, " ")
	switch code {
	case "data-not-found":
		return fmt.Errorf("there's no file %s", path)
	case "data-read-failed":
		return fmt.Errorf("%s couldn't be read", path)
	case "no-words":
		return fmt.Errorf("%s has no words in English letters", filepath.Base(path))
	case "lexicon-in-use":
		return fmt.Errorf("%s is in use: restart Macondo to make it again", name)
	case "lexicon-too-big":
		return fmt.Errorf("%s has too many words for a word graph", filepath.Base(path))
	case "save-failed", "cannot-save":
		return fmt.Errorf("%s couldn't be written to the data folder", name)
	}
	return fmt.Errorf("%s wasn't made: %s", name, msg)
}

// OpenWordList asks for a word list (a text file) and returns its path,
// "" if none was chosen.
func (s *GameService) OpenWordList() (string, error) {
	return hostOpenFile("Pick a word list", [][2]string{
		{"Word lists (*.txt)", "*.txt"},
		{"All files", "*"},
	})
}
