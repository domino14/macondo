package omgnums

import (
	"github.com/domino14/word-golib/tilemapping"
)

// LexiconName names OMGNums' "lexicon" (its equations), as the engine
// knows it: its leaves are OMGNums.klv2.
const LexiconName = "OMGNums"

// Lexicon accepts the lines that are equations, in place of a word list.
type Lexicon struct {
	Alph *tilemapping.TileMapping
}

func (l *Lexicon) Name() string {
	return LexiconName
}

func (l *Lexicon) GetAlphabet() *tilemapping.TileMapping {
	return l.Alph
}

// HasWord reports whether the tiles of a line, as played (a designated
// blank as what it was played as), make a valid equation.
func (l *Lexicon) HasWord(word tilemapping.MachineWord) bool {
	return l.Verdict(word) == Valid
}

// HasAnagram is HasWord: OMGNums has no anagram variant.
func (l *Lexicon) HasAnagram(word tilemapping.MachineWord) bool {
	return l.HasWord(word)
}

// Verdict says whether a line is an equation, and if not, why.
func (l *Lexicon) Verdict(word tilemapping.MachineWord) Verdict {
	faces := make([]Face, len(word))
	for i, ml := range word {
		f, ok := FaceOf(l.Alph.Letter(ml.Unblank()))
		if !ok {
			return Syntax
		}
		faces[i] = f
	}
	return Check(faces)
}
