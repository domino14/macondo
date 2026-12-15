package dataloaders

import "testing"

// The lexicon whose strategy files and leaves a lexicon without its own
// uses: its family's.
func TestDefaultForLexicon(t *testing.T) {
	for name, want := range map[string]string{
		"CSW19": "CSW24", "SOWPODS": "CSW24", "WOW24": "NWL23",
		"TWL06": "NWL23", "NSWL20": "NWL23", "OSPD4": "NWL23", "OWL2": "NWL23",
		"OSPS49": "OSPS50", "CEL": "ECWL", "America": "",
	} {
		if got := defaultForLexicon(name); got != want {
			t.Errorf("defaultForLexicon(%q) = %q, want %q", name, got, want)
		}
	}
}
