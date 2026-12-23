package dataloaders

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	wglconfig "github.com/domino14/word-golib/config"

	"github.com/domino14/macondo/lexicon"
)

// The leaves the engine plays a lexicon's games with. The engine reads them
// from the data directory and never downloads them; where it finds none it
// values plays by their score alone, and says nothing of it. So a program
// that hands it games fetches them first (EnsureGameLeaves), and can say
// what the engine has (GameLeavesOnDisk).

// unpublishedLeaves are the leave files (by path) the site has said it
// doesn't publish, so that each game loaded doesn't ask again.
var unpublishedLeaves sync.Map

// inBrowser: the page serves the data files, those it has listed as on
// disk, and each is fetched when it's opened; there's nothing to download.
const inBrowser = runtime.GOOS == "js"

// GameLeaves are the leave values the engine has for a lexicon's games, by
// their files' names without the extension (CSW24, super-CSW24).
type GameLeaves struct {
	// Own is the name of the lexicon's own.
	Own string
	// Using are those the engine uses: Own, a relative's, "" for none
	// (plays are then valued by score alone).
	Using string
	// Missing are those it should be using instead, which a download
	// (EnsureGameLeaves) may bring; "" if there are none to get.
	Missing string
}

// gameLeavesStems are the names of a lexicon's own leaves and of those it
// borrows where it has none, "" if it has no relative.
func gameLeavesStems(lexiconName string, super bool) (own, relative string) {
	prefix := ""
	if super {
		prefix = "super-"
	}
	own = prefix + lexiconName
	if def := defaultForLexicon(lexiconName); def != "" && def != lexiconName {
		relative = prefix + def
	}
	return own, relative
}

// GameLeavesOnDisk says which leaves the engine finds for a lexicon's
// games, looking where it does (leavesFor in zigcore/src/data/data.zig);
// super is whether they're played on the 21x21 board. It downloads nothing.
func GameLeavesOnDisk(cfg *wglconfig.Config, lexiconName string, super bool) GameLeaves {
	own, relative := gameLeavesStems(lexiconName, super)
	dir := LexiconDataPath(cfg)
	exists := func(path string) bool {
		_, err := os.Stat(path)
		return err == nil
	}
	out := GameLeaves{Own: own}
	for _, stem := range []string{own, relative} {
		if stem == "" {
			continue
		}
		if exists(filepath.Join(dir, stem+LeavesExtension)) {
			out.Using = stem
			break
		}
		if out.Missing == "" && gettable(cfg, lexiconName, stem) {
			out.Missing = stem
		}
	}
	if out.Using == "" {
		legacy := legacyLeavesName
		if super {
			legacy = legacySuperLeavesName
		}
		strategy := StrategyParamsPath(cfg)
		for _, d := range []string{lexiconName, defaultForLexicon(lexiconName), "default"} {
			if exists(filepath.Join(strategy, d, legacy)) {
				out.Using = strings.TrimSuffix(filepath.Join(d, legacy), LeavesExtension)
				break
			}
		}
	}
	return out
}

// gettable is whether the leaves stem, for games in lexiconName, may be had
// from the site: not those of a lexicon made here from a word list, whose
// name isn't sent anywhere, nor those it has said it doesn't publish.
func gettable(cfg *wglconfig.Config, lexiconName, stem string) bool {
	if inBrowser {
		return false
	}
	dir := LexiconDataPath(cfg)
	if _, no := unpublishedLeaves.Load(filepath.Join(dir, stem+LeavesExtension)); no {
		return false
	}
	own := stem == lexiconName || stem == "super-"+lexiconName
	return !own || !lexicon.UserMade(dir, lexiconName)
}

// EnsureGameLeaves makes sure the leaves for a lexicon's games are on disk
// and are the published ones: its own, or, only if it has none published, a
// relative's. A failed download is tried again at the next call. The error
// wraps ErrNotPublished where there are none to get, and is any other where
// they couldn't be had.
func EnsureGameLeaves(cfg *wglconfig.Config, lexiconName string, super bool) error {
	if inBrowser {
		return nil
	}
	own, relative := gameLeavesStems(lexiconName, super)
	for _, stem := range []string{own, relative} {
		if stem == "" {
			continue
		}
		path := filepath.Join(LexiconDataPath(cfg), stem+LeavesExtension)
		if _, err := os.Stat(path); err != nil {
			if !gettable(cfg, lexiconName, stem) {
				continue
			}
			// Found current earlier, and deleted since: looked for again.
			lexicon.Forget(stem)
		}
		err := fetchLeaves(stem+LeavesExtension, cfg)
		if errors.Is(err, ErrNotPublished) {
			unpublishedLeaves.Store(path, true)
			continue
		}
		return err
	}
	return fmt.Errorf("leave values for %s: %w", lexiconName, ErrNotPublished)
}
