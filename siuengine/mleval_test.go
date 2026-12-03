package siuengine

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
)

// TestMLEvalGolden: the engine's value net on ONNX Runtime, one thread,
// answers testdata/mleval-golden.txt: Macondo's own answers (when it ran
// nets on ONNX Runtime itself), which the engine's matched bit for bit,
// recorded on ONNX Runtime 1.30 with the engine's `mleval` lines. Exactly
// on that library and CPU, within float rounding on others (whose kernels
// may sum in another order). It needs the library (MACONDO_ONNXRUNTIME_LIB)
// and the model, downloaded if it isn't there.
func TestMLEvalGolden(t *testing.T) {
	lib := os.Getenv("MACONDO_ONNXRUNTIME_LIB")
	if lib == "" {
		t.Skip("no ONNX Runtime library; set MACONDO_ONNXRUNTIME_LIB")
	}
	path := enginePath(t)
	cfg := config.DefaultConfig()
	text, err := os.ReadFile(filepath.Join("testdata", "mleval-golden.txt"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(text)), "\n")
	var model, sum string
	for _, l := range lines {
		if f := strings.Fields(l); len(f) == 3 && f[0] == "model" {
			model, sum = f[1], f[2]
		}
	}
	dataPath := cfg.GetString(config.ConfigDataPath)
	if err := game.EnsureMLModel(cfg, model, "NWL23"); err != nil {
		t.Skipf("no %s model: %v", model, err)
	}
	if got, err := mlModelSum(dataPath, model); err != nil || got != sum {
		t.Skipf("%s is not the recorded model (sha256 %s, want %s): %v", model, got, sum, err)
	}
	e, err := Start(path, Options{DataPath: dataPath, Threads: 1, Other: [][2]string{
		{"Model", model},
		{"OnnxRuntimeLib", lib},
		{"OnnxThreads", "1"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	exact, compared := 0, 0
	worst := 0.0
	cgp := ""
	for i := 0; i < len(lines); i++ {
		l := lines[i]
		switch {
		case strings.HasPrefix(l, "position cgp "):
			cgp = strings.TrimPrefix(l, "position cgp ")
			if _, err := e.SetPosition(cgp); err != nil {
				t.Fatal(err)
			}
		case strings.HasPrefix(l, "mleval "):
			var got []string
			err := e.Stream(context.Background(), l, "mlevalok", func(s string) {
				if strings.HasPrefix(s, "mleval ") {
					got = append(got, s)
				}
			})
			if err != nil {
				t.Fatalf("%s\n%s: %v", cgp, l, err)
			}
			for k := 0; i+1 < len(lines) && strings.HasPrefix(lines[i+1], "= "); k++ {
				i++
				want := strings.TrimPrefix(lines[i], "= ")
				if k >= len(got) {
					t.Fatalf("%s\nengine: %q\nwant: %s", l, got, want)
				}
				d, err := mlevalDiff(got[k], want)
				if err != nil {
					t.Fatalf("%s\n%v", l, err)
				}
				// Values in [-1, 1] and scores in points: a few ulps of
				// either is rounding, not a different net.
				if d > 1e-4 {
					t.Fatalf("%s\nengine: %s\nwant:   %s (off by %g)", l, got[k], want, d)
				}
				if d == 0 {
					exact++
				}
				worst = max(worst, d)
				compared++
			}
		}
	}
	if compared == 0 {
		t.Fatal("no candidates in the golden file")
	}
	t.Logf("%d candidates compared, %d exactly, largest difference %g", compared, exact, worst)
}

// mlevalDiff is the largest difference between two `mleval` lines'
// outputs (relative for those beyond 1 in size), an error if they aren't
// the same move and outputs.
func mlevalDiff(got, want string) (float64, error) {
	g, w := strings.Fields(got), strings.Fields(want)
	if len(g) != len(w) || len(g) < 4 || g[1] != w[1] {
		return 0, fmt.Errorf("engine: %s\nwant:   %s", got, want)
	}
	worst := 0.0
	for i := 2; i+1 < len(g); i += 2 {
		if g[i] != w[i] {
			return 0, fmt.Errorf("engine: %s\nwant:   %s", got, want)
		}
		a, err1 := strconv.ParseUint(g[i+1], 16, 32)
		b, err2 := strconv.ParseUint(w[i+1], 16, 32)
		if err1 != nil || err2 != nil {
			return 0, fmt.Errorf("engine: %s\nwant:   %s", got, want)
		}
		x, y := float64(math.Float32frombits(uint32(a))), float64(math.Float32frombits(uint32(b)))
		worst = max(worst, math.Abs(x-y)/max(1, math.Abs(y)))
	}
	return worst, nil
}

// mlModelSum is the SHA-256 of a model's ONNX file, in hex.
func mlModelSum(dataPath, name string) (string, error) {
	b, err := os.ReadFile(filepath.Join(dataPath, "strategy", "default", "models", name, "1", "model.onnx"))
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(b)), nil
}
