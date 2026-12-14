//go:build js

package gameanalysis

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"syscall/js"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/gcgio"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// AnalysisStore in the browser (no SQLite there): the analyses are kept
// in the page's IndexedDB (web/library.ts, macondoHost's library*
// functions), one record per game, and in memory, read from there when
// the first store opens and shared by every OpenStore; a change is
// written to IndexedDB before it is made here. Where the browser has no
// IndexedDB they stay in memory for the page's life. Another tab open on
// the library doesn't see this one's changes until it loads.
type AnalysisStore struct{}

// row is a stored analysis and its game's GCG, as a record of IndexedDB's.
type row struct {
	StoredAnalysis
	GCG string
}

// record is a row as IndexedDB keeps it (times in milliseconds).
type record struct {
	ID              int    `json:"id"`
	Name            string `json:"name"`
	BatchName       string `json:"batchName"`
	PlayerInfo      string `json:"playerInfo"`
	Lexicon         string `json:"lexicon"`
	AnalysisVersion int    `json:"analysisVersion"`
	AnalyzerVersion string `json:"analyzerVersion"`
	ResultJSON      string `json:"resultJSON"`
	GCG             string `json:"gcg"`
	CreatedAt       int64  `json:"createdAt"`
	UpdatedAt       int64  `json:"updatedAt"`
}

func (r row) record() record {
	return record{r.ID, r.Name, r.BatchName, r.PlayerInfo, r.Lexicon, r.AnalysisVersion, r.AnalyzerVersion,
		string(r.ResultJSON), r.GCG, r.CreatedAt.UnixMilli(), r.UpdatedAt.UnixMilli()}
}

func (c record) row() row {
	return row{StoredAnalysis{ID: c.ID, Name: c.Name, BatchName: c.BatchName, PlayerInfo: c.PlayerInfo,
		Lexicon: c.Lexicon, AnalysisVersion: c.AnalysisVersion, AnalyzerVersion: c.AnalyzerVersion,
		ResultJSON: []byte(c.ResultJSON), CreatedAt: time.UnixMilli(c.CreatedAt), UpdatedAt: time.UnixMilli(c.UpdatedAt)}, c.GCG}
}

var memStore = struct {
	sync.Mutex
	rows    []row
	nextID  int
	loaded  bool
	persist bool // IndexedDB is there to write to
}{}

// hostCall calls one of the page's library functions, which end by calling
// back done(error, result), and waits for it.
func hostCall(fn string, args ...any) (string, error) {
	type reply struct{ err, result string }
	done := make(chan reply, 1)
	var cb js.Func
	cb = js.FuncOf(func(_ js.Value, a []js.Value) any {
		defer cb.Release()
		done <- reply{a[0].String(), a[1].String()}
		return nil
	})
	js.Global().Get("macondoHost").Call(fn, append(args, cb)...)
	r := <-done
	if r.err != "" {
		return "", errors.New(r.err)
	}
	return r.result, nil
}

// load reads the records, once. Locked.
func load() {
	if memStore.loaded {
		return
	}
	memStore.loaded = true
	if !js.Global().Get("macondoHost").Get("libraryLoad").Truthy() {
		return
	}
	out, err := hostCall("libraryLoad")
	if err == nil {
		var recs []record
		if err = json.Unmarshal([]byte(out), &recs); err == nil {
			for _, c := range recs {
				memStore.rows = append(memStore.rows, c.row())
				memStore.nextID = max(memStore.nextID, c.ID)
			}
			slices.SortFunc(memStore.rows, func(a, b row) int { return a.ID - b.ID })
			memStore.persist = true
			return
		}
	}
	log.Warn().Err(err).Msg("the library can't be read: analyses are kept until the page closes")
}

// put writes row i to IndexedDB. Locked.
func put(r row) error {
	if !memStore.persist {
		return nil
	}
	b, err := json.Marshal(r.record())
	if err != nil {
		return err
	}
	_, err = hostCall("libraryPut", r.Name, string(b))
	return err
}

// OpenStore opens the store; dataPath is unused.
func OpenStore(dataPath string) (*AnalysisStore, error) {
	memStore.Lock()
	defer memStore.Unlock()
	load()
	return &AnalysisStore{}, nil
}

func (s *AnalysisStore) Close() error { return nil }

func find(name string) int {
	return slices.IndexFunc(memStore.rows, func(a row) bool { return a.Name == name })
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
	a := row{StoredAnalysis: StoredAnalysis{Name: name, BatchName: batchName, PlayerInfo: playerInfo, Lexicon: lexicon,
		AnalysisVersion: analysisVersion, AnalyzerVersion: analyzerVersion, ResultJSON: slices.Clone(resultJSON), UpdatedAt: now}}
	i := find(name)
	if i >= 0 {
		a.ID, a.CreatedAt, a.GCG = memStore.rows[i].ID, memStore.rows[i].CreatedAt, memStore.rows[i].GCG
	} else {
		a.ID, a.CreatedAt = memStore.nextID+1, now
	}
	if err := put(a); err != nil {
		return fmt.Errorf("the analysis of %s wasn't kept: %w", name, err)
	}
	if i >= 0 {
		memStore.rows[i] = a
	} else {
		memStore.nextID++
		memStore.rows = append(memStore.rows, a)
	}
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
	a := memStore.rows[i].StoredAnalysis
	return &a, nil
}

func (s *AnalysisStore) List(limit int) ([]StoredAnalysis, error) {
	memStore.Lock()
	defer memStore.Unlock()
	var out []StoredAnalysis
	for _, r := range slices.Backward(memStore.rows) {
		out = append(out, r.StoredAnalysis)
	}
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

func (s *AnalysisStore) ListByBatch(batchName string) ([]StoredAnalysis, error) {
	memStore.Lock()
	defer memStore.Unlock()
	var out []StoredAnalysis
	for _, r := range memStore.rows {
		if r.BatchName == batchName {
			out = append(out, r.StoredAnalysis)
		}
	}
	return out, nil
}

func (s *AnalysisStore) SetBatch(name, batchName string) error {
	memStore.Lock()
	defer memStore.Unlock()
	i := find(name)
	if i < 0 {
		return nil
	}
	a := memStore.rows[i]
	a.BatchName = batchName
	if err := put(a); err != nil {
		return err
	}
	memStore.rows[i] = a
	return nil
}

func (s *AnalysisStore) Summaries() ([]AnalysisSummary, error) {
	memStore.Lock()
	rows := slices.Clone(memStore.rows)
	memStore.Unlock()
	slices.SortStableFunc(rows, func(a, b row) int {
		if c := b.UpdatedAt.Compare(a.UpdatedAt); c != 0 {
			return c
		}
		return b.ID - a.ID
	})
	var out []AnalysisSummary
	for _, a := range rows {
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
	i := find(name)
	if i < 0 {
		return nil
	}
	if memStore.persist {
		if _, err := hostCall("libraryDelete", name); err != nil {
			return err
		}
	}
	memStore.rows = slices.Delete(memStore.rows, i, i+1)
	return nil
}

// SetGCG keeps the game of the analysis saved as name, as a GCG, with it.
func (s *AnalysisStore) SetGCG(name, gcg string) error {
	memStore.Lock()
	defer memStore.Unlock()
	i := find(name)
	if i < 0 {
		return nil
	}
	a := memStore.rows[i]
	a.GCG = gcg
	if err := put(a); err != nil {
		return fmt.Errorf("the game wasn't kept with its analysis: %w", err)
	}
	memStore.rows[i] = a
	return nil
}

// KeepGame keeps h, the game the analysis saved as name is of, with it,
// as a GCG.
func (s *AnalysisStore) KeepGame(name string, h *pb.GameHistory) error {
	gcg, err := gcgio.GameHistoryToGCG(h, true)
	if err != nil {
		return fmt.Errorf("the game, to keep with its analysis: %w", err)
	}
	return s.SetGCG(name, gcg)
}

// GCG is the game kept with the analysis saved as name ("" if it was
// saved without one); sql.ErrNoRows if there's no such analysis.
func (s *AnalysisStore) GCG(name string) (string, error) {
	memStore.Lock()
	defer memStore.Unlock()
	i := find(name)
	if i < 0 {
		return "", sql.ErrNoRows
	}
	return memStore.rows[i].GCG, nil
}
