package main

import (
	"testing"

	"github.com/matryer/is"
)

func TestWordMapInfos(t *testing.T) {
	// The engine's news, sorted by lexicon: on where it read or made one;
	// the detail without the "played on the word graph" its off says.
	is := is.New(t)
	got := wordMapInfos(map[string]string{
		"NWL23": "not made: it needs more than the 628 MB of free memory it may use; played on the word graph",
		"CSW24": "made from the word graph, 171 MB, in 1665 ms",
		"CSW21": "none: played on the word graph",
		"ECWL":  "read lexica/ECWL.wmp.zst 30 MB (120 MB in memory) in 60 ms",
	})
	is.Equal(got, []WordMapInfo{
		{Lexicon: "CSW21", On: false, Detail: "none: played on the word graph"},
		{Lexicon: "CSW24", On: true, Detail: "made from the word graph, 171 MB, in 1665 ms"},
		{Lexicon: "ECWL", On: true, Detail: "read lexica/ECWL.wmp.zst 30 MB (120 MB in memory) in 60 ms"},
		{Lexicon: "NWL23", On: false, Detail: "not made: it needs more than the 628 MB of free memory it may use"},
	})
}
