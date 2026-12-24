package main

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// tileCount is all the tiles a position accounts for: on the board, on
// the rack shown (the one on turn, or the viewer's) and unseen.
func tileCount(p Position) int {
	n := len(p.Tiles) + len([]rune(p.Rack)) + len([]rune(p.Held))
	for _, c := range p.Unseen {
		n += c
	}
	return n
}

func TestViewer(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.True(v.Viewer == nil)
	is.Equal(v.Positions[1].Rack, "ADEEGIL") // emely's
	is.Equal(v.Turns[1].Rack, "ADEEGIL")
	last := v.Positions[len(v.Positions)-1]

	// Shown to doug: at emely's turns, his rack, the tiles unseen to him.
	v, err = s.SetViewer(0)
	is.NoErr(err)
	is.Equal(*v.Viewer, 0)
	for i, p := range v.Positions[:len(v.Positions)-1] {
		if p.OnTurn == 0 {
			is.Equal(p.Held, "")
			continue
		}
		is.Equal(p.Rack, "")
		is.Equal(p.Drawn, "")
		is.Equal(p.Held, v.Positions[i+1].Rack) // what he moves from next
		is.Equal(tileCount(p), 100)
	}
	is.Equal(v.Positions[1].Held, "AEJNOSV")
	is.Equal(v.Positions[1].Unseen["G"], 3) // emely's G is unseen to him
	for _, tn := range v.Turns {
		if tn.Player == 1 && tn.Kind != "end" {
			is.Equal(tn.Rack, "")
		}
		if tn.Player == 0 {
			is.True(tn.Rack != "")
		}
	}
	is.Equal(v.Positions[len(v.Positions)-1], last) // the game over: no secrets

	// Kept across edits; the player on turn again with -1.
	v, err = s.SetNote(0, "hm")
	is.NoErr(err)
	is.Equal(*v.Viewer, 0)
	v, err = s.SetViewer(-1)
	is.NoErr(err)
	is.True(v.Viewer == nil)
	is.Equal(v.Positions[1].Rack, "ADEEGIL")
	_, err = s.SetViewer(2)
	is.True(err != nil)
}

func TestViewerExchange(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	v, err := s.New(NewGameOptions{Players: []string{"Amaranta", "Rebeca"}, Lexicon: "NWL23", Variant: "classic", Challenge: "void"})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	rack := []rune(v.Positions[0].Rack)
	v, err = s.Exchange(0, "", string(rack[:2]))
	is.NoErr(err)
	is.Equal(v.Turns[0].Move, "exch "+string(rack[:2]))

	// Rebeca sees that Amaranta exchanged two tiles, not which.
	v, err = s.SetViewer(1)
	is.NoErr(err)
	is.Equal(v.Turns[0].Move, "exch 2")
	is.Equal(v.Turns[0].Rack, "")
	is.Equal(v.Positions[0].Rack, "") // Amaranta's turn
	is.True(v.Positions[0].Held != "")
	is.Equal(tileCount(v.Positions[0]), 100)
	is.Equal(len([]rune(v.Positions[1].Rack)), 7) // hers
	is.Equal(v.Positions[0].Held, v.Positions[1].Rack)

	// Another game is shown to the player on turn.
	v, err = s.New(NewGameOptions{Lexicon: "NWL23", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	is.True(v.Viewer == nil)
}

// A phony challenged off gives its tiles back. The position between the
// play and the challenge shows the viewer a rack topped up after the
// play, not the one the challenge gives back.
func TestViewerPhony(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	_, err := s.New(NewGameOptions{Players: []string{"Amaranta", "Rebeca"}, Lexicon: "NWL23", Variant: "classic", Challenge: "double"})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	_, err = s.Play(0, "ADEELPT", "8D", "ADEELPT")
	is.NoErr(err)
	v, err := s.SetViewer(0)
	is.NoErr(err)
	is.Equal(len([]rune(v.Positions[1].Held)), 7) // drawn after the play
	_, err = s.Challenge(1, nil, false)
	is.NoErr(err)
	v, err = s.Pass(2, "")
	is.NoErr(err)
	is.True(v.Positions[1].Held != "ADEELPT") // those tiles are on the board
	is.Equal(len([]rune(v.Positions[1].Held)), 7)
	is.Equal(letterCounts(v.Positions[1]), letterCounts(v.Positions[0]))
	is.Equal(v.Positions[2].Held, "ADEELPT") // given back
	is.Equal(letterCounts(v.Positions[2]), letterCounts(v.Positions[0]))
	is.Equal(v.Positions[3].Rack, "ADEELPT")
}

// letterCounts is each letter a position accounts for: on the board, on
// the rack shown, held by the viewer and unseen.
func letterCounts(p Position) map[string]int {
	n := map[string]int{}
	for _, t := range p.Tiles {
		if t.Blank {
			n["?"]++
		} else {
			n[t.Letter]++
		}
	}
	for _, r := range p.Rack + p.Held {
		n[string(r)]++
	}
	for l, c := range p.Unseen {
		n[l] += c
	}
	return n
}
