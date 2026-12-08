package gameanalysis

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestDecisionsDoc: zigcore/DECISIONS.md states the analyzer's endgame
// enumeration as it is.
func TestDecisionsDoc(t *testing.T) {
	doc, err := os.ReadFile(filepath.Join("..", "zigcore", "DECISIONS.md"))
	if err != nil {
		t.Fatal(err)
	}
	row := fmt.Sprintf("| `analyzerLeafEnum` | %d |", analyzerLeafEnum)
	if !strings.Contains(string(doc), row) {
		t.Errorf("DECISIONS.md has no row %q: update it with the constant", row)
	}
}
