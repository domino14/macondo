package playability

import (
	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"
)

// WordsOfKWG walks the DAWG portion of a KWG and returns all
// stored words (each as a tilemapping.MachineWord). Words longer than
// maxLength are skipped.
func WordsOfKWG(k *kwg.KWG, maxLength int) []tilemapping.MachineWord {
	var words []tilemapping.MachineWord
	dawgRoot := k.ArcIndex(0)
	if dawgRoot == 0 {
		return words
	}
	prefix := make([]tilemapping.MachineLetter, 0, maxLength)
	extractWordsRecursive(k, dawgRoot, prefix, maxLength, &words)
	return words
}

func extractWordsRecursive(k *kwg.KWG, nodeIdx uint32, prefix []tilemapping.MachineLetter, maxLength int, words *[]tilemapping.MachineWord) {
	for i := nodeIdx; ; i++ {
		tile := k.Tile(i)
		next := append(prefix, tilemapping.MachineLetter(tile))
		if k.Accepts(i) {
			word := make(tilemapping.MachineWord, len(next))
			copy(word, next)
			*words = append(*words, word)
		}
		if len(next) < maxLength {
			arc := k.ArcIndex(i)
			if arc != 0 {
				extractWordsRecursive(k, arc, next, maxLength, words)
			}
		}
		if k.IsEnd(i) {
			break
		}
	}
}
