package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"
	"github.com/wailsapp/wails/v3/pkg/application"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/lexicon"
)

// The lexica: those Woogles plays, which Macondo downloads from woogles.io
// (the word graph, and the leave values where there are some), and any
// others on disk. A game in a lexicon not on disk downloads it when it
// loads; here they can be downloaded ahead, with their progress.

func init() {
	application.RegisterEvent[LexiconProgress]("lexicon")
}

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
type LexiconInfo struct {
	Name      string `json:"name"`
	About     string `json:"about"`
	Published bool   `json:"published"`
	OnDisk    bool   `json:"onDisk"`
	Bytes     int64  `json:"bytes"`
	Default   bool   `json:"default"`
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
		for _, ext := range []string{".kwg", dataloaders.LeavesExtension} {
			if fi, err := os.Stat(filepath.Join(dir, name+ext)); err == nil {
				l.Bytes += fi.Size()
				l.OnDisk = l.OnDisk || ext == ".kwg"
			}
		}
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
// if it has some, reporting the word graph's bytes (the bulk); it says how
// it ended.
func (s *GameService) downloadLexicon(name string, report func(LexiconProgress)) LexiconProgress {
	cfg := s.cfg.WGLConfig()
	var last time.Time
	err := lexicon.EnsureLexiconFileProgress(name, ".kwg", cfg, func(done, total int64) {
		if time.Since(last) > 200*time.Millisecond || done == total {
			last = time.Now()
			report(LexiconProgress{Name: name, Done: done, Total: total, Stage: "download"})
		}
	})
	if err == nil {
		if err = dataloaders.EnsureKLV(name, cfg); errors.Is(err, lexicon.ErrNotPublished) {
			err = nil
		}
	}
	if err != nil {
		log.Err(err).Str("lexicon", name).Msg("downloading the lexicon")
		return LexiconProgress{Name: name, Stage: "failed", Error: err.Error()}
	}
	return LexiconProgress{Name: name, Stage: "done"}
}

func (s *GameService) emitLexicon(p LexiconProgress) {
	if app := application.Get(); app != nil {
		app.Event.Emit("lexicon", p)
	}
}

// SetDefaultLexicon makes a lexicon on disk the default, which new games
// and positions without one use, the shell's too: it's kept in
// config.yaml (default-lexicon, and its tiles, default-letter-distribution).
func (s *GameService) SetDefaultLexicon(name string) error {
	name = strings.ToUpper(strings.TrimSpace(name))
	if _, err := os.Stat(filepath.Join(s.lexiconDir(), name+".kwg")); err != nil {
		return fmt.Errorf("%s isn't on this computer: download it first", name)
	}
	ld, err := tilemapping.ProbableLetterDistributionName(name)
	if err != nil {
		return fmt.Errorf("Macondo can't tell which tiles %s plays with", name)
	}
	// Its tiles too, as the shell's `set lexicon` keeps them.
	s.cfg.Persist(config.ConfigDefaultLexicon, name)
	s.cfg.Persist(config.ConfigDefaultLetterDistribution, ld)
	return s.cfg.Write()
}
