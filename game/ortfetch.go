package game

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"sync"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
)

// Without Triton the engine runs the value nets on ONNX Runtime, a shared
// library it loads when a net first runs. Unless onnxruntime-lib names one,
// Macondo downloads it the first time: Microsoft's release of it on PyPI
// (a wheel is a zip, the library one of its files), checked against the
// SHA-256 pinned here, kept in the data directory under
// onnxruntime/<version>/.

// OnnxRuntimeVersion is the ONNX Runtime Macondo downloads.
const OnnxRuntimeVersion = "1.30.0"

type ortWheel struct {
	url    string
	sha256 string
	// The library's path in the wheel.
	member string
}

// ortWheels are the wheels with the library for each system Macondo
// downloads it for (GOOS/GOARCH). Not for Intel Macs, which PyPI's
// releases no longer cover: install ONNX Runtime and set onnxruntime-lib.
var ortWheels = map[string]ortWheel{
	"linux/amd64": {
		"https://files.pythonhosted.org/packages/34/35/e7f862dbacbc99fadd9b14a614e49c99bf0f35fd9927a82f096e3de33531/onnxruntime-1.30.0-cp312-cp312-manylinux_2_28_x86_64.whl",
		"fa688e7891a6aa206636fe7372e27ee75fd17713289f6b4fc7b190e0a7de9328",
		"onnxruntime/capi/libonnxruntime.so.1.30.0",
	},
	"linux/arm64": {
		"https://files.pythonhosted.org/packages/16/bd/cbc5b8f91963689fdd622f463508c01d0aa95d3f944747b1e0b1eb2160b8/onnxruntime-1.30.0-cp312-cp312-manylinux_2_28_aarch64.whl",
		"6c32a000d5139a38ba9349030b0032e3331acb559d596b22738d9d2b343a2b83",
		"onnxruntime/capi/libonnxruntime.so.1.30.0",
	},
	"darwin/arm64": {
		"https://files.pythonhosted.org/packages/31/6f/48169f2e62b405bff5053cbd1d73fb5ce41ef7ecd13bb3bfcc191e689b8a/onnxruntime-1.30.0-cp312-cp312-macosx_14_0_arm64.whl",
		"001ed726c9bd5e2bc92faade7d37d889e9606a350b7d5529f0227df2e3bb57fd",
		"onnxruntime/capi/libonnxruntime.1.30.0.dylib",
	},
	"windows/amd64": {
		"https://files.pythonhosted.org/packages/a6/13/0f1699f6de549c9324bc9112a2a85b14c517904cd11b562a654643b755a1/onnxruntime-1.30.0-cp312-cp312-win_amd64.whl",
		"f3501472571f1b1eee50e017851e7929f5ea37312d2d8c2494a19e8fc58b4a38",
		"onnxruntime/capi/onnxruntime.dll",
	},
	"windows/arm64": {
		"https://files.pythonhosted.org/packages/a2/17/02b13e5f51461f0453b18ab854e2d0bc1b6ec353241b05a2ee6b79e35d87/onnxruntime-1.30.0-cp312-cp312-win_arm64.whl",
		"dc4c706f1935ebb62356e6a095b047859badd854482c40560888e95c328ed262",
		"onnxruntime/capi/onnxruntime.dll",
	},
}

var ortFetchMu sync.Mutex

// ortPlatform is the system the wheels are chosen for (a variable for
// tests).
var ortPlatform = runtime.GOOS + "/" + runtime.GOARCH

// downloadedOnnxRuntime is where the downloaded library is kept, "" for a
// system Macondo doesn't download it for.
func downloadedOnnxRuntime(cfg *config.Config) string {
	w, ok := ortWheels[ortPlatform]
	if !ok {
		return ""
	}
	return filepath.Join(cfg.GetString(config.ConfigDataPath), "onnxruntime", OnnxRuntimeVersion, path.Base(w.member))
}

// OnnxRuntimeLib is the ONNX Runtime library the engine is told to load:
// onnxruntime-lib if set, else the one Macondo downloaded if it's there,
// else "" (the engine looks on the system's library path).
func OnnxRuntimeLib(cfg *config.Config) string {
	if lib := cfg.GetString(config.ConfigOnnxRuntimeLib); lib != "" {
		return lib
	}
	if p := downloadedOnnxRuntime(cfg); p != "" {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// EnsureOnnxRuntime downloads ONNX Runtime into the data directory unless
// onnxruntime-lib names one or it's there already. On a system Macondo
// doesn't download it for it does nothing: the engine looks for the library
// on the system's path.
func EnsureOnnxRuntime(cfg *config.Config) error {
	if cfg.GetString(config.ConfigOnnxRuntimeLib) != "" {
		return nil
	}
	dst := downloadedOnnxRuntime(cfg)
	if dst == "" {
		return nil
	}
	ortFetchMu.Lock()
	defer ortFetchMu.Unlock()
	if _, err := os.Stat(dst); err == nil {
		return nil
	}
	return fetchOnnxRuntime(ortWheels[ortPlatform], dst)
}

func fetchOnnxRuntime(w ortWheel, dst string) error {
	log.Info().Str("version", OnnxRuntimeVersion).Str("url", w.url).Msg("downloading ONNX Runtime")
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	wheel, err := os.CreateTemp(filepath.Dir(dst), "wheel-*.zip")
	if err != nil {
		return err
	}
	defer os.Remove(wheel.Name())
	defer wheel.Close()
	resp, err := http.Get(w.url)
	if err != nil {
		return fmt.Errorf("downloading ONNX Runtime: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("downloading ONNX Runtime from %s: status %d", w.url, resp.StatusCode)
	}
	h := sha256.New()
	size, err := io.Copy(io.MultiWriter(wheel, h), resp.Body)
	if err != nil {
		return fmt.Errorf("downloading ONNX Runtime: %w", err)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != w.sha256 {
		return fmt.Errorf("ONNX Runtime from %s: SHA-256 %s, want %s", w.url, got, w.sha256)
	}
	zr, err := zip.NewReader(wheel, size)
	if err != nil {
		return fmt.Errorf("ONNX Runtime wheel: %w", err)
	}
	for _, f := range zr.File {
		if f.Name != w.member {
			continue
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		defer in.Close()
		out, err := os.CreateTemp(filepath.Dir(dst), "lib-*")
		if err != nil {
			return err
		}
		defer os.Remove(out.Name())
		if _, err := io.Copy(out, in); err != nil {
			out.Close()
			return err
		}
		if err := out.Close(); err != nil {
			return err
		}
		if err := os.Chmod(out.Name(), 0o755); err != nil {
			return err
		}
		if err := os.Rename(out.Name(), dst); err != nil {
			return err
		}
		log.Info().Str("path", dst).Msg("ONNX Runtime downloaded")
		return nil
	}
	return fmt.Errorf("ONNX Runtime wheel %s has no %s", w.url, w.member)
}
