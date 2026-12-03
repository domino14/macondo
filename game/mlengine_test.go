package game

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestEngineStale(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string, at time.Time) {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(p, at, at); err != nil {
			t.Fatal(err)
		}
	}
	old, recent := time.Now().Add(-time.Hour), time.Now()
	if engineStale(dir) {
		t.Fatal("no engine: nothing stale")
	}
	write("model.plan", "engine", old)
	if engineStale(dir) {
		t.Fatal("no model.onnx: nothing to compare")
	}
	// An engine with no record of its file goes by date.
	write("model.onnx", "net v2", recent)
	if !engineStale(dir) {
		t.Fatal("an engine older than its model.onnx is stale")
	}
	write("model.onnx", "net v2", old.Add(-time.Hour))
	if engineStale(dir) {
		t.Fatal("an engine newer than its model.onnx isn't")
	}
	// With a record, the file decides, whatever the dates.
	write("model.plan.onnx-sha256", fmt.Sprintf("%x\n", sha256.Sum256([]byte("net v1"))), old)
	if !engineStale(dir) {
		t.Fatal("an engine built from another model.onnx is stale")
	}
	write("model.plan.onnx-sha256", fmt.Sprintf("%x\n", sha256.Sum256([]byte("net v2"))), old)
	write("model.onnx", "net v2", recent)
	if engineStale(dir) {
		t.Fatal("an engine built from this model.onnx isn't stale, however old")
	}
}
