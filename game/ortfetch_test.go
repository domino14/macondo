package game

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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
	// PyPI: the release's listing, and the wheel. listed is the SHA-256
	// the listing gives, and whether it has the wheel at all.
	listed, has := hex.EncodeToString(sum[:]), true
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/index" {
			files := []map[string]any{{"filename": "onnxruntime-" + OnnxRuntimeVersion + "-cp3-other.whl", "url": srv.URL + "/other.whl"}}
			if has {
				files = append(files, map[string]any{"filename": "onnxruntime-" + OnnxRuntimeVersion + "-cp3-test.whl", "url": srv.URL + "/w.whl", "digests": map[string]string{"sha256": listed}})
			}
			json.NewEncoder(w).Encode(map[string]any{"urls": files})
			return
		}
		if r.URL.Path != "/w.whl" {
			http.NotFound(w, r)
			return
		}
		hits++
		w.Write(wheel)
	}))
	defer srv.Close()

	oldWheels, oldPlatform, oldIndex := ortWheels, ortPlatform, ortIndex
	defer func() { ortWheels, ortPlatform, ortIndex = oldWheels, oldPlatform, oldIndex }()
	ortPlatform = "test/os"
	ortIndex = srv.URL + "/index"
	ortWheels = map[string]ortWheel{"test/os": {"cp3-test", hex.EncodeToString(sum[:]), member}}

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

	// A wheel that isn't the pinned one is refused, and nothing is kept:
	// whether PyPI lists a different hash or serves different bytes.
	for _, c := range []struct {
		name, listed string
	}{
		{"listed", strings.Repeat("0", 64)},
		{"served", strings.Repeat("0", 64)},
	} {
		cfg.Set(config.ConfigOnnxRuntimeLib, "")
		cfg.Set(config.ConfigDataPath, t.TempDir())
		pinned := hex.EncodeToString(sum[:])
		if c.name == "listed" {
			listed = c.listed
		} else {
			// Listed and pinned alike, but not what's downloaded.
			listed, pinned = c.listed, c.listed
		}
		ortWheels["test/os"] = ortWheel{"cp3-test", pinned, member}
		if err := EnsureOnnxRuntime(cfg); err == nil || !strings.Contains(err.Error(), "SHA-256") {
			t.Fatalf("%s: a wrong hash: %v", c.name, err)
		}
		if lib := OnnxRuntimeLib(cfg); lib != "" {
			t.Fatalf("%s: after a refused download: %q", c.name, lib)
		}
		if left, _ := os.ReadDir(filepath.Join(cfg.GetString(config.ConfigDataPath), "onnxruntime", OnnxRuntimeVersion)); len(left) != 0 {
			t.Fatalf("%s: left behind: %v", c.name, left)
		}
	}

	// A release that doesn't list the wheel.
	listed, has = hex.EncodeToString(sum[:]), false
	ortWheels["test/os"] = ortWheel{"cp3-test", listed, member}
	if err := EnsureOnnxRuntime(cfg); err == nil || !strings.Contains(err.Error(), "not in PyPI's listing") {
		t.Fatalf("not listed: %v", err)
	}

	// A system with no wheel: nothing to do.
	ortPlatform = "other/os"
	if err := EnsureOnnxRuntime(cfg); err != nil || OnnxRuntimeLib(cfg) != "" {
		t.Fatalf("no wheel: %v %q", err, OnnxRuntimeLib(cfg))
	}
}
