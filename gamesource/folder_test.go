package gamesource

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestGCGFilesInDir(t *testing.T) {
	dir := t.TempDir()
	write := func(parts ...string) string {
		path := filepath.Join(append([]string{dir}, parts...)...)
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, nil, 0644); err != nil {
			t.Fatal(err)
		}
		return path
	}

	// Written out of order to check the walk sorts them.
	second := write("b.gcg")
	first := write("a.gcg")
	nested := write("round2", "c.gcg")
	upper := write("round2", "d.GCG") // extension match is case-insensitive
	write("notes.txt")
	write("game.gcg.bak")

	paths, err := GCGFiles(dir)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	expected := []string{first, second, nested, upper}
	if len(paths) != len(expected) {
		t.Fatalf("got %d files %v, expected %d %v", len(paths), paths, len(expected), expected)
	}
	for i, path := range paths {
		if path != expected[i] {
			t.Errorf("file %d = %q, expected %q", i, path, expected[i])
		}
	}

	// An empty folder is not an error; the caller reports it.
	empty, err := GCGFiles(t.TempDir())
	if err != nil {
		t.Fatalf("unexpected error on empty dir: %v", err)
	}
	if len(empty) != 0 {
		t.Errorf("expected no files in an empty dir, got %v", empty)
	}

	if _, err := GCGFiles(filepath.Join(dir, "nope")); err == nil {
		t.Error("expected an error for a missing folder")
	}
}

// Symlinked folders are ordinary folders to the user, so they have to be
// walked; filepath.WalkDir would have skipped them and reported no games.
func TestGCGFilesInDir_Symlinks(t *testing.T) {
	root := t.TempDir()
	real := filepath.Join(root, "real")
	if err := os.MkdirAll(real, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(real, "a.gcg"), nil, 0644); err != nil {
		t.Fatal(err)
	}

	link := filepath.Join(root, "link")
	if err := os.Symlink(real, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	// A link used as the folder argument.
	paths, err := GCGFiles(link)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(paths) != 1 {
		t.Errorf("symlinked folder: got %v, expected one .gcg file", paths)
	}

	// A link nested inside the folder being scanned. "real" and "link" both
	// resolve to the same directory, so the file is reported once.
	paths, err = GCGFiles(root)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(paths) != 1 {
		t.Errorf("folder containing a symlink: got %v, expected one .gcg file", paths)
	}

	// A link pointing at its own parent must not loop forever.
	if err := os.Symlink(root, filepath.Join(real, "up")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := GCGFiles(root); err != nil {
		t.Fatalf("unexpected error walking a cyclic link: %v", err)
	}

	// A dangling link is skipped rather than failing the whole scan.
	if err := os.Symlink(filepath.Join(root, "gone"), filepath.Join(root, "dead.gcg")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := GCGFiles(root); err != nil {
		t.Fatalf("unexpected error walking a dangling link: %v", err)
	}
}

// A folder's games go in their numbers' order, as a file manager lists
// them, folders too.
func TestGCGFilesNumbered(t *testing.T) {
	dir := t.TempDir()
	want := []string{"io 2026 G0.gcg", "IO 2026 G1.gcg", "IO 2026 G2.gcg", "IO 2026 G2 again.gcg", "IO 2026 G03.gcg", "IO 2026 G9.GCG",
		"IO 2026 G10.gcg", "IO 2026 G11.gcg", "IO 2026 G20.gcg", "IO 2026 G100.gcg", "Round 2/a.gcg", "Round 10/a.gcg"}
	for _, name := range want {
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, nil, 0644); err != nil {
			t.Fatal(err)
		}
	}
	paths, err := GCGFiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, p := range paths {
		rel, _ := filepath.Rel(dir, p)
		got = append(got, filepath.ToSlash(rel))
	}
	if !slices.Equal(got, want) {
		t.Errorf("got  %q\nwant %q", got, want)
	}
}

func TestCompareNames(t *testing.T) {
	// Each before the next.
	names := []string{"1", "02", "2", "10", "99999999999999999999998", "99999999999999999999999", "a", "É1", "é2"}
	for i, a := range names {
		for j, b := range names {
			if c := CompareNames(a, b); (c < 0) != (i < j) || (c > 0) != (i > j) {
				t.Errorf("CompareNames(%q, %q) = %d", a, b, c)
			}
		}
	}
}
