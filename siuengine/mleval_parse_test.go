package siuengine

import (
	"testing"
)

func TestParseMLEval(t *testing.T) {
	lines := []string{
		"info string something",
		"mleval 8D.QI value 3f000000 spread bf800000 oppbingoprob 3e800000 oppscore 41f00000",
		"mleval ex.ABC value be000000 spread 00000000 oppbingoprob 3f000000 oppscore 42000000",
		"mlevalok",
		"readyok",
	}
	out, err := ParseMLEval(lines, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]float32{{0.5, -0.125}, {-1, 0}, {0.25, 0.5}, {30, 32}}
	for i, got := range [][]float32{out.Value, out.Spread, out.BingoProb, out.OppScore} {
		if len(got) != 2 || got[0] != want[i][0] || got[1] != want[i][1] {
			t.Fatalf("output %d: %v, want %v", i, got, want[i])
		}
	}
	// A model without the opponent's heads.
	out, err = ParseMLEval([]string{"mleval 8D.QI value 3f800000 spread 00000000"}, 1)
	if err != nil || out.Value[0] != 1 || len(out.BingoProb) != 0 {
		t.Fatalf("%+v %v", out, err)
	}
	if _, err := ParseMLEval([]string{"mleval 8D.QI value 3f800000 spread 00000000"}, 2); err == nil {
		t.Fatal("a missing move went unnoticed")
	}
	if _, err := ParseMLEval([]string{"mleval 8D.QI value zz spread 0"}, 1); err == nil {
		t.Fatal("an unreadable line went unnoticed")
	}
}
