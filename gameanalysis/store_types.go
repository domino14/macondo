package gameanalysis

import (
	"time"

	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// StoredAnalysis is a row from the analyses table.
type StoredAnalysis struct {
	ID              int
	Name            string
	BatchName       string
	PlayerInfo      string
	Lexicon         string
	AnalysisVersion int
	AnalyzerVersion string
	ResultJSON      []byte
	CreatedAt       time.Time
	UpdatedAt       time.Time
}

// ReadJSON reads a stored analysis, or part of one: one an earlier Macondo
// made may have fields since dropped.
var ReadJSON = protojson.UnmarshalOptions{DiscardUnknown: true}

// AnalysisSummary is a stored analysis without its turns: its row, the
// number of turns analyzed and each player's summary.
type AnalysisSummary struct {
	Name            string
	BatchName       string
	PlayerInfo      string
	Lexicon         string
	AnalysisVersion int
	AnalyzerVersion string
	CreatedAt       time.Time
	UpdatedAt       time.Time
	Turns           int
	Players         []*pb.PlayerSummary
}
