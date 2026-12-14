//go:build js

package gameanalysis

import (
	"database/sql"
	"encoding/json"
	"slices"
	"sync"
	"time"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// AnalysisStore in the browser (no SQLite there): the analyses made since
// the page loaded, kept in memory, shared by every OpenStore.
type AnalysisStore struct{}

var memStore = struct {
	sync.Mutex
	rows   []StoredAnalysis
	nextID int
}{}

// OpenStore opens the in-memory store; dataPath is unused.
func OpenStore(dataPath string) (*AnalysisStore, error) { return &AnalysisStore{}, nil }

func (s *AnalysisStore) Close() error { return nil }

func find(name string) int {
	return slices.IndexFunc(memStore.rows, func(a StoredAnalysis) bool { return a.Name == name })
}

func (s *AnalysisStore) Exists(name string) bool {
	memStore.Lock()
	defer memStore.Unlock()
	return find(name) >= 0
}

func (s *AnalysisStore) Save(name, batchName, playerInfo, lexicon string, analysisVersion int, analyzerVersion string, resultJSON []byte) error {
	memStore.Lock()
	defer memStore.Unlock()
	now := time.Now()
	a := StoredAnalysis{Name: name, BatchName: batchName, PlayerInfo: playerInfo, Lexicon: lexicon,
		AnalysisVersion: analysisVersion, AnalyzerVersion: analyzerVersion, ResultJSON: slices.Clone(resultJSON), UpdatedAt: now}
	if i := find(name); i >= 0 {
		a.ID, a.CreatedAt = memStore.rows[i].ID, memStore.rows[i].CreatedAt
		memStore.rows[i] = a
		return nil
	}
	memStore.nextID++
	a.ID, a.CreatedAt = memStore.nextID, now
	memStore.rows = append(memStore.rows, a)
	return nil
}

// Get is sql.ErrNoRows if there is none, as the SQLite store's.
func (s *AnalysisStore) Get(name string) (*StoredAnalysis, error) {
	memStore.Lock()
	defer memStore.Unlock()
	i := find(name)
	if i < 0 {
		return nil, sql.ErrNoRows
	}
	a := memStore.rows[i]
	return &a, nil
}

func (s *AnalysisStore) List(limit int) ([]StoredAnalysis, error) {
	memStore.Lock()
	defer memStore.Unlock()
	out := slices.Clone(memStore.rows)
	slices.Reverse(out)
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

func (s *AnalysisStore) ListByBatch(batchName string) ([]StoredAnalysis, error) {
	memStore.Lock()
	defer memStore.Unlock()
	var out []StoredAnalysis
	for _, a := range memStore.rows {
		if a.BatchName == batchName {
			out = append(out, a)
		}
	}
	return out, nil
}

func (s *AnalysisStore) SetBatch(name, batchName string) error {
	memStore.Lock()
	defer memStore.Unlock()
	if i := find(name); i >= 0 {
		memStore.rows[i].BatchName = batchName
	}
	return nil
}

func (s *AnalysisStore) Summaries() ([]AnalysisSummary, error) {
	memStore.Lock()
	rows := slices.Clone(memStore.rows)
	memStore.Unlock()
	var out []AnalysisSummary
	for i := len(rows) - 1; i >= 0; i-- {
		a := rows[i]
		sum := AnalysisSummary{Name: a.Name, BatchName: a.BatchName, PlayerInfo: a.PlayerInfo, Lexicon: a.Lexicon,
			AnalysisVersion: a.AnalysisVersion, AnalyzerVersion: a.AnalyzerVersion, CreatedAt: a.CreatedAt, UpdatedAt: a.UpdatedAt}
		var r struct {
			Turns   []json.RawMessage `json:"turns"`
			Players []json.RawMessage `json:"playerSummaries"`
		}
		if json.Unmarshal(a.ResultJSON, &r) == nil {
			sum.Turns = len(r.Turns)
			for _, p := range r.Players {
				ps := &pb.PlayerSummary{}
				if err := ReadJSON.Unmarshal(p, ps); err != nil {
					sum.Players = nil
					break
				}
				sum.Players = append(sum.Players, ps)
			}
		}
		out = append(out, sum)
	}
	return out, nil
}

func (s *AnalysisStore) Delete(name string) error {
	memStore.Lock()
	defer memStore.Unlock()
	if i := find(name); i >= 0 {
		memStore.rows = slices.Delete(memStore.rows, i, i+1)
	}
	return nil
}

// KeepGame: the browser has no files to lose, and keeps no copy.
func (s *AnalysisStore) KeepGame(name string, h *pb.GameHistory) error { return nil }

// GCG: no copy kept ("" for an analysis saved, sql.ErrNoRows for none).
func (s *AnalysisStore) GCG(name string) (string, error) {
	if !s.Exists(name) {
		return "", sql.ErrNoRows
	}
	return "", nil
}

// SetGCG: no copy kept.
func (s *AnalysisStore) SetGCG(name, gcg string) error { return nil }
