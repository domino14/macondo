package main

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/domino14/macondo/siuengine"
)

// What a sim that reads the opponent's leave first read: the engine keeps
// the read with the sim's results, until its next search.

// SimRead is the last sim's read, as the Inference panel's reads are
// given: what it read, the likeliest leaves, each tile's chance and the
// tiles kept together. Its ID is the sim's.
func (s *GameService) SimRead() (*InferUpdate, error) {
	r, sm, err := s.engineResults()
	if err != nil {
		return nil, err
	}
	sm.mu.Lock()
	// The leaves are asked for below, as many as a read lists.
	lines := slices.DeleteFunc(slices.Clone(sm.readLines), func(l string) bool {
		return strings.HasPrefix(l, "info infer leave ")
	})
	u := InferUpdate{ID: sm.u.ID, Line: sm.u.Line, Turn: sm.u.Turn}
	read := sm.u.Read != nil
	sm.mu.Unlock()
	if !read {
		return nil, errNoSimRead
	}
	for _, q := range []string{fmt.Sprintf("leaves top %d", inferShown), "leavetiles"} {
		l, err := r.Engine.Command("result " + q)
		if err != nil {
			return nil, err
		}
		lines = append(lines, l...)
	}
	pool := siuengine.UnseenPool(sm.g)
	rd := &inferRead{u: u}
	rd.read(siuengine.ReadInfer(lines, sm.g.Alphabet(), pool))
	rd.u.Pairs = readPairs(r.Engine, sm.g.Alphabet(), pool)
	return &rd.u, nil
}

var errNoSimRead = errors.New("the sim read nothing of the opponent's rack")

// SimReadRanks is InferRanks of the last sim's read.
func (s *GameService) SimReadRanks(contains string, n int, source string) (*InferRanks, error) {
	return ranksOf(s.simReadQuery, contains, n, source)
}

// SimReadLeave is InferLeave of the last sim's read.
func (s *GameService) SimReadLeave(leaves string) ([]siuengine.InferLeave, error) {
	return leavesOf(s.simReadQuery, leaves)
}

// simReadQuery runs `result <args>` on the last sim's read.
func (s *GameService) simReadQuery(args string) ([]string, error) {
	r, sm, err := s.engineResults()
	if err != nil {
		return nil, err
	}
	sm.mu.Lock()
	read := sm.u.Read != nil
	sm.mu.Unlock()
	if !read {
		return nil, errNoSimRead
	}
	return r.Engine.Command("result " + args)
}
