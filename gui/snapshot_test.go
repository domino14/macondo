package main

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// A snapshot reopens its game, lines and all; a game opened while it was
// being read stays.
func TestRestore(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	_, err = s.Play(0, "", "8G", "WIND")
	is.NoErr(err)
	snap, err := s.Snapshot()
	is.NoErr(err)

	fresh := &GameService{cfg: config.DefaultConfig()}
	r, err := fresh.Restore(snap)
	is.NoErr(err)
	is.True(r != nil)
	is.Equal(len(r.Lines), 2)
	is.Equal(r.Line, 1)
	is.Equal(r.Players, v.Players)

	opened := &GameService{cfg: config.DefaultConfig()}
	o, err := opened.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	r, err = opened.Restore(snap)
	is.NoErr(err)
	is.True(r == nil)
	now, err := opened.Snapshot()
	is.NoErr(err)
	is.True(now != snap)
	is.Equal(len(o.Lines), 1)
}
