package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// The guide's examples load, and are the positions its chapters say they
// are: the tiles in the bag, a rack known or not.
func TestGuideExamples(t *testing.T) {
	is := is.New(t)
	cases := []struct {
		name    string
		inBag   int
		drawn   bool // the rack on turn is drawn at random: not known
		minTurn int
		ended   bool // a whole game, to its end
	}{
		{"sim-qu", 9, false, 0, false},
		{"sim-endgames", 7, false, 0, false},
		{"peg-temp", 4, false, 0, false},
		{"peg-paha", 3, false, 0, false},
		{"infer-aceta", 77, false, 2, false},
		{"endgame-kawas", 0, false, 0, false},
		{"infer-safe", 52, true, 1, false},
		{"analyze-frentz", 0, false, 20, true},
	}
	for _, c := range cases {
		s := &GameService{cfg: config.DefaultConfig()}
		v, err := s.Load("example:" + c.name)
		if err != nil && (strings.Contains(err.Error(), "lexicon") || strings.Contains(err.Error(), "data-path")) {
			t.Skipf("no lexicon data: %v", err)
		}
		is.NoErr(err)
		p := v.Positions[len(v.Positions)-1]
		is.Equal(p.Playing, !c.ended)            // c.name
		is.Equal(p.InBag, c.inBag)               // c.name
		is.Equal(p.Drawn != "", c.drawn)         // c.name
		is.True(len(v.Positions)-1 >= c.minTurn) // c.name
	}
	_, err := (&GameService{cfg: config.DefaultConfig()}).Load("example:nothing")
	is.True(err != nil)
}

// What the guide names is in the app: each example a chapter opens is
// built in, and each control a step points at is marked with guide() in
// a component (a target no component marks would point at nothing).
func TestGuideTargets(t *testing.T) {
	is := is.New(t)
	src := "frontend/src"
	b, err := os.ReadFile(filepath.Join(src, "guide", "targets.ts"))
	is.NoErr(err)
	m := regexp.MustCompile(`(?s)export const targets = \{(.*?)\n\}`).FindSubmatch(b)
	is.True(m != nil)
	names := regexp.MustCompile(`(?m)^\s+"?([a-z-]+)"?:`).FindAllSubmatch(m[1], -1)
	is.True(len(names) > 10)

	marked := map[string]bool{}
	mark := regexp.MustCompile(`guide\("([a-z-]+)"\)`)
	var chapters []byte
	err = filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !(strings.HasSuffix(p, ".ts") || strings.HasSuffix(p, ".tsx")) {
			return err
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if strings.Contains(p, string(filepath.Separator)+"guide"+string(filepath.Separator)) {
			chapters = append(chapters, b...)
			return nil
		}
		for _, m := range mark.FindAllSubmatch(b, -1) {
			marked[string(m[1])] = true
		}
		return nil
	})
	is.NoErr(err)
	for _, n := range names {
		if !marked[string(n[1])] {
			t.Errorf("no control is marked guide(%q)", n[1])
		}
	}

	opened := regexp.MustCompile(`example: "([a-z-]+)"`).FindAllSubmatch(chapters, -1)
	is.True(len(opened) > 0)
	for _, m := range opened {
		if _, ok := exampleSource(string(m[1])); !ok {
			t.Errorf("a chapter opens example %q, which isn't built in", m[1])
		}
	}
}

// exampleSource is the example's file, and false if there's none.
func exampleSource(name string) (string, bool) {
	for _, ext := range []string{".cgp", ".gcg"} {
		if _, err := examples.ReadFile("examples/" + name + ext); err == nil {
			return name + ext, true
		}
	}
	return "", false
}
