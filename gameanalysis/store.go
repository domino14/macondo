//go:build !js

package gameanalysis

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"path/filepath"

	_ "modernc.org/sqlite"

	"github.com/domino14/macondo/gcgio"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

const createTableSQL = `
CREATE TABLE IF NOT EXISTS analyses (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT UNIQUE NOT NULL,
  batch_name TEXT NOT NULL DEFAULT '',
  player_info TEXT NOT NULL DEFAULT '',
  lexicon TEXT NOT NULL DEFAULT '',
  analysis_version INTEGER NOT NULL DEFAULT 0,
  analyzer_version TEXT NOT NULL DEFAULT '',
  result_json TEXT NOT NULL,
  gcg TEXT NOT NULL DEFAULT '',
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_analyses_batch ON analyses(batch_name);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at DESC);
`

// AnalysisStore is a thin wrapper around the local SQLite analysis database.
type AnalysisStore struct {
	db *sql.DB
}

// storeParams are how every handle opens the store, which several share:
// the app opens one per task (a batch keeps its own while its games are
// analyzed), and the shell may have it open beside the app. In WAL mode
// reading doesn't block a write; the busy timeout makes a write wait for
// another to finish rather than fail with SQLITE_BUSY.
const storeParams = "?_busy_timeout=10000&_journal_mode=WAL"

// OpenStore opens (or creates) the analysis database at <dataPath>/analysis.db.
func OpenStore(dataPath string) (*AnalysisStore, error) {
	dbPath := filepath.Join(dataPath, "analysis.db")
	db, err := sql.Open("sqlite", dbPath+storeParams)
	if err != nil {
		return nil, fmt.Errorf("open analysis db: %w", err)
	}
	db.SetMaxOpenConns(1) // SQLite is single-writer
	if _, err := db.Exec(createTableSQL); err != nil {
		db.Close()
		return nil, fmt.Errorf("create analyses table: %w", err)
	}
	if err := addGCGColumn(db); err != nil {
		db.Close()
		return nil, err
	}
	return &AnalysisStore{db: db}, nil
}

// addGCGColumn adds the gcg column to a store made before it: the game
// analyzed, as a GCG, kept with its analysis so that the game can be
// opened again when its source (a file moved or deleted, a site down)
// can't be read. '' for an analysis saved without it.
func addGCGColumn(db *sql.DB) error {
	rows, err := db.Query(`PRAGMA table_info(analyses)`)
	if err != nil {
		return fmt.Errorf("read analyses columns: %w", err)
	}
	has := false
	for rows.Next() {
		var cid, notNull, pk int
		var name, typ string
		var dflt sql.NullString
		if err := rows.Scan(&cid, &name, &typ, &notNull, &dflt, &pk); err != nil {
			rows.Close()
			return fmt.Errorf("read analyses columns: %w", err)
		}
		has = has || name == "gcg"
	}
	rows.Close()
	if has {
		return nil
	}
	if _, err := db.Exec(`ALTER TABLE analyses ADD COLUMN gcg TEXT NOT NULL DEFAULT ''`); err != nil {
		return fmt.Errorf("add the gcg column: %w", err)
	}
	return nil
}

// SetGCG keeps the game of the analysis saved as name, as a GCG, with it.
func (s *AnalysisStore) SetGCG(name, gcg string) error {
	_, err := s.db.Exec(`UPDATE analyses SET gcg = ? WHERE name = ?`, gcg, name)
	return err
}

// KeepGame keeps h, the game the analysis saved as name is of, with it,
// as a GCG: opened from the library when its source can't be read (a
// file moved or deleted), it's opened from this copy.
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
	var gcg string
	err := s.db.QueryRow(`SELECT gcg FROM analyses WHERE name = ?`, name).Scan(&gcg)
	return gcg, err
}

// Close closes the database connection.
func (s *AnalysisStore) Close() error {
	return s.db.Close()
}

// Exists reports whether an analysis with the given name is stored.
func (s *AnalysisStore) Exists(name string) bool {
	var n int
	_ = s.db.QueryRow(`SELECT COUNT(*) FROM analyses WHERE name = ?`, name).Scan(&n)
	return n > 0
}

// Save inserts or replaces an analysis record.
func (s *AnalysisStore) Save(name, batchName, playerInfo, lexicon string, analysisVersion int, analyzerVersion string, resultJSON []byte) error {
	_, err := s.db.Exec(`
		INSERT INTO analyses (name, batch_name, player_info, lexicon, analysis_version, analyzer_version, result_json, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
		ON CONFLICT(name) DO UPDATE SET
			batch_name       = excluded.batch_name,
			player_info      = excluded.player_info,
			lexicon          = excluded.lexicon,
			analysis_version = excluded.analysis_version,
			analyzer_version = excluded.analyzer_version,
			result_json      = excluded.result_json,
			updated_at       = CURRENT_TIMESTAMP
	`, name, batchName, playerInfo, lexicon, analysisVersion, analyzerVersion, string(resultJSON))
	return err
}

// Get retrieves a single analysis by name. Returns sql.ErrNoRows if not found.
func (s *AnalysisStore) Get(name string) (*StoredAnalysis, error) {
	row := s.db.QueryRow(`
		SELECT id, name, batch_name, player_info, lexicon, analysis_version, analyzer_version, result_json, created_at, updated_at
		FROM analyses WHERE name = ?`, name)
	return scanAnalysis(row)
}

// List returns the N most recent analyses, or all if limit <= 0.
func (s *AnalysisStore) List(limit int) ([]StoredAnalysis, error) {
	q := `SELECT id, name, batch_name, player_info, lexicon, analysis_version, analyzer_version, result_json, created_at, updated_at
	      FROM analyses ORDER BY created_at DESC`
	if limit > 0 {
		q += fmt.Sprintf(" LIMIT %d", limit)
	}
	return s.queryAnalyses(q)
}

// ListByBatch returns all analyses belonging to a batch, ordered by created_at.
func (s *AnalysisStore) ListByBatch(batchName string) ([]StoredAnalysis, error) {
	return s.queryAnalyses(`
		SELECT id, name, batch_name, player_info, lexicon, analysis_version, analyzer_version, result_json, created_at, updated_at
		FROM analyses WHERE batch_name = ? ORDER BY created_at ASC`, batchName)
}

// SetBatch puts an analysis in a batch.
func (s *AnalysisStore) SetBatch(name, batchName string) error {
	_, err := s.db.Exec(`UPDATE analyses SET batch_name = ? WHERE name = ?`, batchName, name)
	return err
}

// Summaries are the stored analyses without their turns, the latest
// first.
func (s *AnalysisStore) Summaries() ([]AnalysisSummary, error) {
	rows, err := s.db.Query(`
		SELECT name, batch_name, player_info, lexicon, analysis_version, analyzer_version, created_at, updated_at,
		       COALESCE(json_array_length(result_json, '$.turns'), 0),
		       COALESCE(json_extract(result_json, '$.playerSummaries'), '[]')
		FROM analyses ORDER BY updated_at DESC, id DESC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []AnalysisSummary
	for rows.Next() {
		var a AnalysisSummary
		var players string
		if err := rows.Scan(&a.Name, &a.BatchName, &a.PlayerInfo, &a.Lexicon, &a.AnalysisVersion,
			&a.AnalyzerVersion, &a.CreatedAt, &a.UpdatedAt, &a.Turns, &players); err != nil {
			return nil, err
		}
		// An earlier Macondo's analysis may have fields since dropped; one
		// that doesn't read at all has no players here.
		var raw []json.RawMessage
		if json.Unmarshal([]byte(players), &raw) == nil {
			for _, r := range raw {
				ps := &pb.PlayerSummary{}
				if err := ReadJSON.Unmarshal(r, ps); err != nil {
					a.Players = nil
					break
				}
				a.Players = append(a.Players, ps)
			}
		}
		out = append(out, a)
	}
	return out, rows.Err()
}

// Delete removes an analysis by name. Returns nil if it didn't exist.
func (s *AnalysisStore) Delete(name string) error {
	_, err := s.db.Exec(`DELETE FROM analyses WHERE name = ?`, name)
	return err
}

func (s *AnalysisStore) queryAnalyses(query string, args ...interface{}) ([]StoredAnalysis, error) {
	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var results []StoredAnalysis
	for rows.Next() {
		a, err := scanAnalysisRow(rows)
		if err != nil {
			return nil, err
		}
		results = append(results, *a)
	}
	return results, rows.Err()
}

func scanAnalysis(row *sql.Row) (*StoredAnalysis, error) {
	var a StoredAnalysis
	var resultJSON string
	if err := row.Scan(&a.ID, &a.Name, &a.BatchName, &a.PlayerInfo, &a.Lexicon,
		&a.AnalysisVersion, &a.AnalyzerVersion, &resultJSON, &a.CreatedAt, &a.UpdatedAt); err != nil {
		return nil, err
	}
	a.ResultJSON = []byte(resultJSON)
	return &a, nil
}

func scanAnalysisRow(rows *sql.Rows) (*StoredAnalysis, error) {
	var a StoredAnalysis
	var resultJSON string
	if err := rows.Scan(&a.ID, &a.Name, &a.BatchName, &a.PlayerInfo, &a.Lexicon,
		&a.AnalysisVersion, &a.AnalyzerVersion, &resultJSON, &a.CreatedAt, &a.UpdatedAt); err != nil {
		return nil, err
	}
	a.ResultJSON = []byte(resultJSON)
	return &a, nil
}
