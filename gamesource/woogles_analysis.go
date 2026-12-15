package gamesource

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// WooglesAnalysis is the analysis Woogles keeps of a game: the one its
// volunteers' Macondos made, who made it and when. Most games have none.
type WooglesAnalysis struct {
	Result *pb.GameAnalysisResult
	// The volunteer whose Macondo made it ("" if Woogles doesn't say), and
	// when it was done (zero if it doesn't).
	By   string
	When time.Time
}

// FetchWooglesAnalysis is a Woogles game's analysis, nil if it has none:
// never analyzed, not yet, or an annotated game edited since, so that the
// analysis no longer fits it. An error is only Woogles not answering, or
// answering what can't be read.
func FetchWooglesAnalysis(ctx context.Context, gameID string) (*WooglesAnalysis, error) {
	b, err := json.Marshal(map[string]string{"gameId": gameID})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", wooglesAPI+"analysis_service.AnalysisService/GetAnalysisResult", bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	body, err := fetch(req)
	if err != nil {
		return nil, fmt.Errorf("woogles analysis of %s: %w", gameID, err)
	}
	// Woogles writes the proto's own field names (game_changed); a
	// Connect server's default is their JSON names (gameChanged).
	var resp struct {
		Found       bool            `json:"found"`
		Result      json.RawMessage `json:"result"`
		GameChanged bool            `json:"game_changed"`
		RunInfo     *runInfo        `json:"run_info"`
		CamelInfo   *runInfo        `json:"runInfo"`
		CamelChange bool            `json:"gameChanged"`
	}
	if err := json.Unmarshal(body, &resp); err != nil {
		return nil, fmt.Errorf("woogles analysis of %s: %w", gameID, err)
	}
	if !resp.Found || resp.GameChanged || resp.CamelChange || len(resp.Result) == 0 || string(resp.Result) == "null" {
		return nil, nil
	}
	info := resp.RunInfo
	if info == nil {
		info = resp.CamelInfo
	}
	if info == nil {
		info = &runInfo{}
	}
	// An analysis made by another Macondo than this one may have fields
	// this one doesn't know.
	p := &pb.GameAnalysisResult{}
	if err := (protojson.UnmarshalOptions{DiscardUnknown: true}).Unmarshal(resp.Result, p); err != nil {
		return nil, fmt.Errorf("woogles analysis of %s: %w", gameID, err)
	}
	// A game with no turns to analyze has an empty result.
	if len(p.Turns) == 0 {
		return nil, nil
	}
	a := &WooglesAnalysis{Result: p, By: info.by()}
	if ms := info.completed(); ms > 0 {
		a.When = time.UnixMilli(ms)
	}
	return a, nil
}

// runInfo is who made an analysis and when, in either names.
type runInfo struct {
	By             string    `json:"analyzed_by_username"`
	CamelBy        string    `json:"analyzedByUsername"`
	Completed      jsonInt64 `json:"completed_at_ms"`
	CamelCompleted jsonInt64 `json:"completedAtMs"`
}

func (r *runInfo) by() string { return cmp.Or(r.By, r.CamelBy) }

func (r *runInfo) completed() int64 { return int64(cmp.Or(r.Completed, r.CamelCompleted)) }

// jsonInt64 reads an int64 as protojson writes it, in a string, or as a
// number.
type jsonInt64 int64

func (n *jsonInt64) UnmarshalJSON(b []byte) error {
	s := string(bytes.Trim(b, `"`))
	if s == "" || s == "null" {
		*n = 0
		return nil
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return err
	}
	*n = jsonInt64(v)
	return nil
}
