package siuengine

import (
	"strings"
	"testing"
)

// The engine's lane lines: a row, a column, and the totals. Each line's
// tag is "lane" too, which isn't the lane.
func TestParseLanes(t *testing.T) {
	el := parseLanes([]string{
		"info lane move 8D.QI ply 1 lane 12 count 40 meanscore 22.5 maxscore 61 bingos 3 best 12A.JOINT",
		"info lane move 8D.QI ply 1 lane K count 7 meanscore 10 maxscore 18 bingos 0 best K5.AX",
		"info lane move 8D.QI ply 1 lane Z count 1 meanscore 1 maxscore 1 bingos 0 best K5.AX",
		"info lanes move 8D.QI ply 1 total 60 placements 47 single 10 scoreless 3",
	}, 15)
	if len(el.Lanes) != 2 {
		t.Fatalf("lanes %+v, want 2 (a column past the board's is no lane)", el.Lanes)
	}
	row, col := el.Lanes[0], el.Lanes[1]
	if row.Vertical || row.Index != 11 || row.Count != 40 || row.MeanScore != 22.5 || row.MaxScore != 61 || row.Bingos != 3 {
		t.Errorf("row %+v", row)
	}
	if !col.Vertical || col.Index != 10 || col.Count != 7 || strings.TrimSpace(col.Best) != "K5 AX" {
		t.Errorf("column %+v", col)
	}
	if el.Total != 60 || el.Placements != 47 || el.SingleTile != 10 || el.Scoreless != 3 {
		t.Errorf("totals %+v", el)
	}
}
