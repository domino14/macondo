package gamesource

import (
	"cmp"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// GCGFiles is every .gcg file at or below dir, in CompareNames' order
// within each directory. Unlike filepath.WalkDir it follows symlinks, since a folder of
// games is as likely to be a link as a real directory and silently finding
// nothing there is worse than the cost of resolving them; already-visited
// directories are remembered so a link back up the tree cannot loop forever.
func GCGFiles(dir string) ([]string, error) {
	var paths []string
	seen := map[string]bool{}

	var walk func(dir string) error
	walk = func(dir string) error {
		// Loop protection keys on the resolved path, so the same directory
		// reached by two different links is only walked once.
		resolved, err := filepath.EvalSymlinks(dir)
		if err != nil {
			return err
		}
		if seen[resolved] {
			return nil
		}
		seen[resolved] = true

		entries, err := os.ReadDir(dir)
		if err != nil {
			return err
		}
		slices.SortFunc(entries, func(a, b fs.DirEntry) int { return CompareNames(a.Name(), b.Name()) })
		for _, e := range entries {
			path := filepath.Join(dir, e.Name())
			isDir := e.IsDir()
			if e.Type()&fs.ModeSymlink != 0 {
				info, err := os.Stat(path) // follows the link
				if err != nil {
					continue // dangling link; nothing to analyze
				}
				isDir = info.IsDir()
			}
			if isDir {
				if err := walk(path); err != nil {
					return err
				}
			} else if strings.EqualFold(filepath.Ext(path), ".gcg") {
				paths = append(paths, path)
			}
		}
		return nil
	}

	if err := walk(dir); err != nil {
		return nil, err
	}
	return paths, nil
}

// CompareNames orders the names (or paths) of games as a file manager
// does: numbers in them by value (G2 before G10), letters whatever their
// case, and .gcg left out (Game before Game 2).
func CompareNames(a, b string) int {
	x, y := stem(a), stem(b)
	for x != "" && y != "" {
		dx, dy := digits(x), digits(y)
		if dx != "" && dy != "" {
			// By value, however long: without leading zeros, the one with
			// more digits is larger.
			nx, ny := strings.TrimLeft(dx, "0"), strings.TrimLeft(dy, "0")
			if c := cmp.Or(cmp.Compare(len(nx), len(ny)), strings.Compare(nx, ny)); c != 0 {
				return c
			}
			x, y = x[len(dx):], y[len(dy):]
			continue
		}
		rx, sx := utf8.DecodeRuneInString(x)
		ry, sy := utf8.DecodeRuneInString(y)
		if c := cmp.Compare(unicode.ToLower(rx), unicode.ToLower(ry)); c != 0 {
			return c
		}
		x, y = x[sx:], y[sy:]
	}
	// One is the start of the other, or they differ in case, zeros or .gcg
	// alone.
	return cmp.Or(cmp.Compare(len(x), len(y)), strings.Compare(a, b))
}

// stem is a name without its .gcg.
func stem(name string) string {
	if ext := filepath.Ext(name); strings.EqualFold(ext, ".gcg") {
		return strings.TrimSuffix(name, ext)
	}
	return name
}

// digits are the digits s starts with.
func digits(s string) string {
	return s[:len(s)-len(strings.TrimLeft(s, "0123456789"))]
}
