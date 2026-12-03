package dataloaders

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"sync"

	"github.com/rs/zerolog/log"

	"github.com/domino14/word-golib/cache"
	wglconfig "github.com/domino14/word-golib/config"

	"github.com/domino14/macondo/lexicon"
)

const (
	// LeavesExtension is the extension of a leave-values file.
	LeavesExtension = ".klv2"
	// legacyLeavesName and legacySuperLeavesName are the names leave files used
	// to have inside their per-lexicon strategy folder. They are still accepted
	// as the way a caller asks for "the normal leaves" or "the super leaves",
	// but the file itself now lives next to the word graphs, named after its
	// lexicon.
	legacyLeavesName      = "leaves.klv2"
	legacySuperLeavesName = "super-leaves.klv2"
)

// ErrNotPublished is returned by EnsureKLV when no such leave file exists to
// be fetched. Not every lexicon has leave values published, and only a handful
// have the SuperCrosswordGame set, so this is an ordinary answer.
var ErrNotPublished = lexicon.ErrNotPublished

// klvDownloadTried remembers which leave files this process has already tried
// to download, so a missing one is fetched at most once.
var klvDownloadTried sync.Map

// fetchLeaves downloads a leave file into the lexicon data directory. It is a
// variable so tests can stand in for the network.
var fetchLeaves = EnsureKLV

// LexiconDataPath is the directory holding per-lexicon binary data: word
// graphs (.kwg, .kad) and leave values (.klv2).
func LexiconDataPath(cfg *wglconfig.Config) string {
	return filepath.Join(cfg.DataPath, "lexica", "gaddag", cfg.KWGPathPrefix)
}

// leavesNameFor returns the name a lexicon's leave file has in the lexicon
// data directory. The second return value is false when leavefile names a
// specific file rather than asking for a lexicon's standard leaves -- those
// are one-off experiments and only ever live in the strategy folders.
func leavesNameFor(leavefile, lexiconName string) (string, bool) {
	switch leavefile {
	case "", legacyLeavesName:
		return lexiconName + LeavesExtension, true
	case legacySuperLeavesName:
		return "super-" + lexiconName + LeavesExtension, true
	}
	return "", false
}

// LeavesFileForLexicon opens the leave-values file for a lexicon. It looks, in
// order:
//
//  1. <data>/lexica/gaddag/<prefix>/<LEXICON>.klv2, the current layout, which
//     keeps a lexicon's leaves beside its word graphs. These are published
//     alongside the word graphs, so the file is downloaded if it is missing
//     and replaced if a different one is published
//  2. the same for the lexicon this one borrows from (CSW19 uses CSW24's)
//  3. the legacy per-lexicon strategy folders
//
// A lexicon's own published leaves always win over a relative's. Borrowing
// first would mean a machine that already has CSW24's leaves never fetches
// CSW15's, and quietly evaluates CSW15 positions with CSW24 numbers.
//
// leavefile selects which leaves are wanted: "" or "leaves.klv2" for the
// normal ones, "super-leaves.klv2" for a SuperCrosswordGame's, or an explicit
// filename to pick a specific experiment out of a strategy folder.
func LeavesFileForLexicon(cfg *wglconfig.Config, leavefile, lexiconName string) (io.ReadCloser, error) {
	name, standard := leavesNameFor(leavefile, lexiconName)
	dir := LexiconDataPath(cfg)

	if standard {
		if file, err := openOrFetchLeaves(cfg, dir, name); err == nil {
			return file, nil
		}
		// A lexicon with no leaves of its own borrows another's, the same way
		// the strategy folders do.
		if def := defaultForLexicon(lexiconName); def != "" && def != lexiconName {
			defName, _ := leavesNameFor(leavefile, def)
			if file, err := openOrFetchLeaves(cfg, dir, defName); err == nil {
				log.Warn().Str("lexicon", lexiconName).Str("leaves", defName).
					Msg("no leaves of its own; borrowing another lexicon's")
				return file, nil
			}
		}
	}

	strategyName := leavefile
	if strategyName == "" {
		strategyName = legacyLeavesName
	}
	file, err := StratFileForLexicon(StrategyParamsPath(cfg), strategyName, lexiconName)
	if err != nil {
		return nil, err
	}
	log.Info().Str("lexicon", lexiconName).Str("leaves", strategyName).
		Msg("using leaves from the legacy strategy folder")
	return file, nil
}

// openOrFetchLeaves opens a leave file from the lexicon data directory, after
// making sure it is there and is the published one: a missing file is
// downloaded, and one that differs from what is published is replaced. That
// is done once per file per process: the object cache doesn't remember
// failures, so without this a lexicon that has no published leaves (an
// experimental one, say) would ask for them every time an equity calculator
// is built.
func openOrFetchLeaves(cfg *wglconfig.Config, dir, name string) (io.ReadCloser, error) {
	path := filepath.Join(dir, name)
	if _, tried := klvDownloadTried.LoadOrStore(path, struct{}{}); !tried {
		if derr := fetchLeaves(name, cfg); derr != nil {
			if errors.Is(derr, ErrNotPublished) {
				log.Info().Str("leaves", name).Msg("no such leave values are published")
			} else {
				log.Info().Err(derr).Str("leaves", name).Msg("could not download leave values")
			}
		}
	}
	file, _, err := cache.Open(path)
	return file, err
}

// EnsureKLV makes sure a leave-values file is on disk and is the published
// one, downloading it if not.
// name is the bare file name without its extension, e.g. "NWL23" or
// "super-NWL23".
func EnsureKLV(name string, cfg *wglconfig.Config) error {
	if filepath.Ext(name) == LeavesExtension {
		name = name[:len(name)-len(LeavesExtension)]
	}
	return lexicon.EnsureLexiconFile(name, LeavesExtension, cfg)
}

// EnsureLeaves makes sure the leaves LeavesFileForLexicon would read are on
// disk (downloading a lexicon's own, or a relative's when it has none), for
// a program that hands them to the engine, which never downloads. leavefile
// is as for LeavesFileForLexicon.
func EnsureLeaves(cfg *wglconfig.Config, leavefile, lexiconName string) error {
	f, err := LeavesFileForLexicon(cfg, leavefile, lexiconName)
	if err != nil {
		return err
	}
	return f.Close()
}

// EnsureOwnLeaves makes sure a lexicon's own leave file is on disk, fetching
// it if it is published and missing, or published and not the one on disk. It returns an error wrapping
// ErrNotPublished when the lexicon has no leaves of its own to get, which
// callers may accept, and any other error when the leaves exist but could not
// be had -- in which case a caller that cares which numbers it evaluates with
// should stop rather than let LeavesFileForLexicon borrow a relative's.
//
// Unlike LeavesFileForLexicon it retries a failed download on every call, so
// one network blip doesn't leave a long-running worker unable to fetch for
// good.
func EnsureOwnLeaves(cfg *wglconfig.Config, leavefile, lexiconName string) error {
	name, standard := leavesNameFor(leavefile, lexiconName)
	if !standard {
		return nil // an explicit experiment file; nothing to borrow in its place
	}
	err := fetchLeaves(name, cfg)
	if err != nil {
		if _, serr := os.Stat(filepath.Join(LexiconDataPath(cfg), name)); serr == nil {
			return nil // a copy on disk is good enough
		}
	}
	return err
}
