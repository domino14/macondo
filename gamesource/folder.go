package gamesource

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// GCGFiles is every .gcg file at or below dir, lexically within each
// directory. Unlike filepath.WalkDir it follows symlinks, since a folder of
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

		entries, err := os.ReadDir(dir) // sorted by filename
		if err != nil {
			return err
		}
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
