package volunteer

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	wglconfig "github.com/domino14/word-golib/config"

	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/turnplayer"
)

// The speed test: a 5-ply sim of an opening rack's 40 best plays for 5
// seconds. A computer that makes RecommendedNPS moves a second in it
// analyzes a game in good time.
const (
	speedTestLexicon  = "NWL23"
	speedTestCGP      = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ABEOQRU/BEEFGIR 0/0 0 lex " + speedTestLexicon + "; ld english;"
	SpeedTestDuration = 5 * time.Second
	RecommendedNPS    = 75000
)

// SpeedTest is how fast the engine sims on threads (0: every core), in
// moves (nodes) a second. The engine never downloads, so the speed test's
// lexicon and leaves are fetched first if they aren't on disk.
func SpeedTest(ctx context.Context, e *siuengine.Engine, cfg *wglconfig.Config, threads int) (float64, error) {
	if err := turnplayer.EnsureKWG(speedTestLexicon, cfg); err != nil {
		return 0, fmt.Errorf("getting lexicon %s: %w", speedTestLexicon, err)
	}
	if err := dataloaders.EnsureLeaves(cfg, "", speedTestLexicon); err != nil {
		return 0, fmt.Errorf("getting leaves for %s: %w", speedTestLexicon, err)
	}
	if _, err := e.SetPosition(speedTestCGP); err != nil {
		return 0, err
	}
	line := fmt.Sprintf("go sim seed 1 top 40 depth 5 movetime %d", SpeedTestDuration.Milliseconds())
	if threads > 0 {
		line += fmt.Sprintf(" threads %d", threads)
	}
	var nodes, ms int
	err := e.Stream(ctx, line, "bestmove", func(l string) {
		f := strings.Fields(l)
		if len(f) >= 2 && f[0] == "info" && f[1] == "progress" {
			nodes, _ = strconv.Atoi(field(f, "nodes"))
			ms, _ = strconv.Atoi(field(f, "time"))
		}
	})
	if err == nil && ctx.Err() != nil {
		err = ctx.Err()
	}
	if err != nil {
		return 0, err
	}
	if ms <= 0 {
		return 0, errors.New("the sim ended before its first progress report")
	}
	return float64(nodes) * 1000 / float64(ms), nil
}

// field is the value after key in an engine line's fields.
func field(f []string, key string) string {
	for i := 0; i+1 < len(f); i++ {
		if f[i] == key {
			return f[i+1]
		}
	}
	return ""
}
