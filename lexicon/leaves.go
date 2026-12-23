package lexicon

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	wglconfig "github.com/domino14/word-golib/config"
	"github.com/domino14/word-golib/tilemapping"
)

// Leave values the user adds to a lexicon (AddLeaves) are its <name>.klv2,
// with a note beside them (<name>.leaves.json) of the file they came from,
// which keeps published ones from replacing them. Leave values the lexicon
// had before are set aside (<name>.klv2.before) until those are removed.
const (
	leavesExt         = ".klv2"
	addedLeavesSuffix = ".leaves.json"
	beforeSuffix      = leavesExt + ".before"
)

// maxLeavesBytes is far over any leave file's size.
const maxLeavesBytes = 256 << 20

type addedLeaves struct {
	From string `json:"from"`
}

// AddedLeaves is the name of the file a lexicon's leave values were added
// from, "" if the user added none.
func AddedLeaves(cfg *wglconfig.Config, name string) string {
	b, err := os.ReadFile(besideGraph(cfg, name, addedLeavesSuffix))
	if err != nil {
		return ""
	}
	var a addedLeaves
	if json.Unmarshal(b, &a) != nil {
		return ""
	}
	return a.From
}

// AddLeaves checks the leave file at path and copies it in as a lexicon's
// own, in place of any it had. tiles is the letter distribution they should
// be of, "" for the one known (Tiles). Nothing changes if it's refused.
func AddLeaves(cfg *wglconfig.Config, name, path, tiles string) error {
	from := filepath.Base(path)
	fi, err := os.Stat(path)
	if err != nil || fi.IsDir() {
		return fmt.Errorf("there's no file %s", path)
	}
	if fi.Size() > maxLeavesBytes {
		return fmt.Errorf("%s isn't a leave file: it's too big", from)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("%s couldn't be read: %w", from, err)
	}
	n, err := checkLeaves(b)
	if err != nil {
		return fmt.Errorf("%s isn't a complete .klv2 leave file: %w", from, err)
	}
	if tiles == "" {
		tiles, _ = Tiles(cfg, name)
	}
	if tiles != "" {
		if other := otherTiles(cfg, tiles, n); other != "" {
			return fmt.Errorf("%s has the leaves of %s tiles, and %s plays with %s ones", from, other, name, tiles)
		}
	}
	own := besideGraph(cfg, name, leavesExt)
	tmp, err := os.CreateTemp(filepath.Dir(own), ".leaves-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(b)
	if err = errors.Join(err, tmp.Chmod(0o644), tmp.Close()); err != nil {
		return err
	}
	note, err := json.Marshal(addedLeaves{From: from})
	if err != nil {
		return err
	}
	setAside := false
	if AddedLeaves(cfg, name) == "" {
		if err := os.Rename(own, besideGraph(cfg, name, beforeSuffix)); err == nil {
			setAside = true
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	if err = os.Rename(tmp.Name(), own); err == nil {
		err = os.WriteFile(besideGraph(cfg, name, addedLeavesSuffix), note, 0o644)
	}
	if err != nil && setAside {
		err = errors.Join(err, os.Rename(besideGraph(cfg, name, beforeSuffix), own))
	}
	return err
}

// RemoveLeaves removes the leave values the user added to a lexicon, and
// puts back those it had before, if any.
func RemoveLeaves(cfg *wglconfig.Config, name string) error {
	if AddedLeaves(cfg, name) == "" {
		return fmt.Errorf("no leave values were added to %s", name)
	}
	own := besideGraph(cfg, name, leavesExt)
	if err := os.Remove(own); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.Rename(besideGraph(cfg, name, beforeSuffix), own); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	Forget(name)
	return os.Remove(besideGraph(cfg, name, addedLeavesSuffix))
}

// checkLeaves checks a .klv2's bytes, and returns how many leaves it has:
// a word graph of the leaves (its size in nodes, then the nodes), and a
// value for each (their number, then float32s), with nothing after them.
func checkLeaves(b []byte) (int, error) {
	short := errors.New("it's cut short, or something else")
	if len(b) < 8 || len(b)%4 != 0 {
		return 0, short
	}
	word := func(i int) uint32 { return binary.LittleEndian.Uint32(b[4*i:]) }
	words, nodes := len(b)/4, int(word(0))
	if nodes < 1 || nodes > words-2 {
		return 0, short
	}
	values := int(word(1 + nodes))
	if values != words-2-nodes {
		return 0, short
	}
	for i := 2 + nodes; i < words; i++ {
		if v := float64(math.Float32frombits(word(i))); math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, errors.New("a value in it isn't a number")
		}
	}
	// The leaves in the graph from each list of nodes on; a graph that
	// goes round in a circle, or out of the file, is a broken one.
	const (
		accepts, end, arc = 0x800000, 0x400000, 0x3fffff
		underWay          = -1
	)
	broken := errors.New("its word graph is broken")
	counts := map[int]int{}
	var count func(p, depth int) (int, error)
	count = func(p, depth int) (int, error) {
		if p == 0 {
			return 0, nil
		}
		if n, ok := counts[p]; ok && n != underWay {
			return n, nil
		} else if ok || depth > 64 {
			return 0, broken
		}
		counts[p] = underWay
		total := 0
		for q := p; ; q++ {
			if q >= nodes {
				return 0, broken
			}
			node := word(1 + q)
			if node&accepts != 0 {
				total++
			}
			n, err := count(int(node&arc), depth+1)
			if err != nil {
				return 0, err
			}
			if total += n; total > values {
				return 0, broken
			}
			if node&end != 0 {
				break
			}
		}
		counts[p] = total
		return total, nil
	}
	n, err := count(int(word(1)&arc), 0)
	if err != nil {
		return 0, err
	}
	if n == 0 || n != values {
		return 0, broken
	}
	return n, nil
}

// otherTiles says which tiles n leaves are all the leaves of, if not the
// distribution tiles' own: each has its own number of them. "" if they're
// tiles' own, or no distribution's (a file needn't have every leave).
func otherTiles(cfg *wglconfig.Config, tiles string, n int) string {
	if allLeaves(cfg, tiles) == n {
		return ""
	}
	files, _ := os.ReadDir(filepath.Join(cfg.DataPath, "letterdistributions"))
	for _, f := range files {
		if d := f.Name(); !f.IsDir() && !strings.Contains(d, ".") && allLeaves(cfg, d) == n {
			if base, super := strings.CutSuffix(d, "_super"); super {
				return "the 21x21 board's " + base
			}
			return d
		}
	}
	return ""
}

// allLeaves is how many leaves of 1 to 6 tiles a distribution's bag has,
// 0 if it can't be read.
func allLeaves(cfg *wglconfig.Config, dist string) int {
	ld, err := tilemapping.GetDistribution(cfg, dist)
	if err != nil {
		return 0
	}
	ways := [7]int{1} // by tiles, of the letters so far
	for _, have := range ld.Distribution() {
		var next [7]int
		for k := range next {
			for c := 0; c <= min(k, int(have)); c++ {
				next[k] += ways[k-c]
			}
		}
		ways = next
	}
	total := 0
	for _, w := range ways[1:] {
		total += w
	}
	return total
}
