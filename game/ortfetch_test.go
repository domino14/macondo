package game

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/domino14/macondo/config"
)

// A wheel holding a fake library at member.
func fakeWheel(t *testing.T, member, body string) []byte {
	t.Helper()
	var b bytes.Buffer
	zw := zip.NewWriter(&b)
	for _, name := range []string{"onnxruntime/__init__.py", member} {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestEnsureOnnxRuntime(t *testing.T) {
	const member = "onnxruntime/capi/libonnxruntime.so.9.9.9"
	wheel := fakeWheel(t, member, "the library")
	sum := sha256.Sum256(wheel)
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		w.Write(wheel)
	}))
	defer srv.Close()

	oldWheels, oldPlatform := ortWheels, ortPlatform
	defer func() { ortWheels, ortPlatform = oldWheels, oldPlatform }()
	ortPlatform = "test/os"
	ortWheels = map[string]ortWheel{"test/os": {srv.URL + "/w.whl", hex.EncodeToString(sum[:]), member}}

	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDataPath, t.TempDir())
	cfg.Set(config.ConfigOnnxRuntimeLib, "")
	if lib := OnnxRuntimeLib(cfg); lib != "" {
		t.Fatalf("before the download: %q", lib)
	}
	if err := EnsureOnnxRuntime(cfg); err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(cfg.GetString(config.ConfigDataPath), "onnxruntime", OnnxRuntimeVersion, "libonnxruntime.so.9.9.9")
	if lib := OnnxRuntimeLib(cfg); lib != want {
		t.Fatalf("library %q, want %q", lib, want)
	}
	if b, err := os.ReadFile(want); err != nil || string(b) != "the library" {
		t.Fatalf("%q %v", b, err)
	}
	// Once there, not downloaded again; a library named in the config
	// wins.
	if err := EnsureOnnxRuntime(cfg); err != nil || hits != 1 {
		t.Fatalf("again: %v, %d downloads", err, hits)
	}
	cfg.Set(config.ConfigOnnxRuntimeLib, "/opt/ort/libonnxruntime.so")
	if lib := OnnxRuntimeLib(cfg); lib != "/opt/ort/libonnxruntime.so" {
		t.Fatalf("configured: %q", lib)
	}

	// A wheel that isn't the pinned one is refused, and nothing is kept.
	cfg.Set(config.ConfigOnnxRuntimeLib, "")
	cfg.Set(config.ConfigDataPath, t.TempDir())
	ortWheels["test/os"] = ortWheel{srv.URL + "/w.whl", strings.Repeat("0", 64), member}
	if err := EnsureOnnxRuntime(cfg); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("a wrong hash: %v", err)
	}
	if lib := OnnxRuntimeLib(cfg); lib != "" {
		t.Fatalf("after a refused download: %q", lib)
	}
	if left, _ := os.ReadDir(filepath.Join(cfg.GetString(config.ConfigDataPath), "onnxruntime", OnnxRuntimeVersion)); len(left) != 0 {
		t.Fatalf("left behind: %v", left)
	}

	// A system with no wheel: nothing to do.
	ortPlatform = "other/os"
	if err := EnsureOnnxRuntime(cfg); err != nil || OnnxRuntimeLib(cfg) != "" {
		t.Fatalf("no wheel: %v %q", err, OnnxRuntimeLib(cfg))
	}
}
