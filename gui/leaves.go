package main

import (
	"errors"
	"fmt"

	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/game"
)

// The leave values of the game loaded. They're fetched as it loads; where
// that failed, the engine values plays by score alone, or with a relative's
// leaves, which the moves panel says, with a button to try again.

// LeavesInfo is what the engine values the leaves of the game's plays with.
type LeavesInfo struct {
	Lexicon string `json:"lexicon"`
	Variant string `json:"variant"`
	// Own are the game's own leave values, Using those the engine has
	// ("" for none), and Missing those it should have instead, which
	// FetchLeaves may bring ("" if there are none to get).
	Own     string `json:"own"`
	Using   string `json:"using"`
	Missing string `json:"missing"`
}

// gameLeaves are the rules of the game loaded, and whether it's played on
// the 21x21 board, which has leave values of its own.
func (s *GameService) gameLeaves() (rules *game.GameRules, super bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return nil, false, errors.New("no game is loaded")
	}
	rules = s.game.Rules()
	return rules, rules.Board().Dim() == 21, nil
}

// Leaves says which leave values the engine has for the game loaded.
func (s *GameService) Leaves() (LeavesInfo, error) {
	rules, super, err := s.gameLeaves()
	if err != nil {
		return LeavesInfo{}, err
	}
	l := dataloaders.GameLeavesOnDisk(s.cfg.WGLConfig(), rules.LexiconName(), super)
	return LeavesInfo{Lexicon: rules.LexiconName(), Variant: string(rules.Variant()), Own: l.Own, Using: l.Using, Missing: l.Missing}, nil
}

// FetchLeaves downloads the leave values of the game loaded, and says which
// the engine has then: it reads them at its next search. None published
// isn't an error: Missing is then "".
func (s *GameService) FetchLeaves() (LeavesInfo, error) {
	rules, super, err := s.gameLeaves()
	if err != nil {
		return LeavesInfo{}, err
	}
	err = dataloaders.EnsureGameLeaves(s.cfg.WGLConfig(), rules.LexiconName(), super)
	if err != nil && !errors.Is(err, dataloaders.ErrNotPublished) {
		return LeavesInfo{}, fmt.Errorf("the leave values couldn't be downloaded: %w", err)
	}
	return s.Leaves()
}
