package game

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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
// Macondo downloads it the first time: Microsoft's release of it on PyPI (a
// wheel is a zip, the library one of its files), found in PyPI's listing of
// the release and checked against the SHA-256 pinned here, kept in the data
// directory under onnxruntime/<version>/. Moving to another version takes
// the version and each wheel's SHA-256 (PyPI's listing has them).

// OnnxRuntimeVersion is the ONNX Runtime Macondo downloads.
const OnnxRuntimeVersion = "1.30.0"

// ortIndex is PyPI's listing of the release's files (a variable for tests).
var ortIndex = "https://pypi.org/pypi/onnxruntime/" + OnnxRuntimeVersion + "/json"

type ortWheel struct {
	// tags is the wheel's Python and platform tags: its file is
	// onnxruntime-<version>-<tags>.whl.
	tags   string
	sha256 string
	// The library's path in the wheel.
	member string
}

func (w ortWheel) filename() string {
	return "onnxruntime-" + OnnxRuntimeVersion + "-" + w.tags + ".whl"
}

// ortWheels are the wheels with the library for each system Macondo
// downloads it for (GOOS/GOARCH). Not for Intel Macs, which PyPI's
// releases no longer cover: install ONNX Runtime and set onnxruntime-lib.
var ortWheels = map[string]ortWheel{
	"linux/amd64": {
		"cp312-cp312-manylinux_2_28_x86_64",
		"fa688e7891a6aa206636fe7372e27ee75fd17713289f6b4fc7b190e0a7de9328",
		"onnxruntime/capi/libonnxruntime.so." + OnnxRuntimeVersion,
	},
	"linux/arm64": {
		"cp312-cp312-manylinux_2_28_aarch64",
		"6c32a000d5139a38ba9349030b0032e3331acb559d596b22738d9d2b343a2b83",
		"onnxruntime/capi/libonnxruntime.so." + OnnxRuntimeVersion,
	},
	"darwin/arm64": {
		"cp312-cp312-macosx_14_0_arm64",
		"001ed726c9bd5e2bc92faade7d37d889e9606a350b7d5529f0227df2e3bb57fd",
		"onnxruntime/capi/libonnxruntime." + OnnxRuntimeVersion + ".dylib",
	},
	"windows/amd64": {
		"cp312-cp312-win_amd64",
		"f3501472571f1b1eee50e017851e7929f5ea37312d2d8c2494a19e8fc58b4a38",
		"onnxruntime/capi/onnxruntime.dll",
	},
	"windows/arm64": {
		"cp312-cp312-win_arm64",
		"dc4c706f1935ebb62356e6a095b047859badd854482c40560888e95c328ed262",
		"onnxruntime/capi/onnxruntime.dll",
	},
}

// wheelURL is where PyPI keeps w, from its listing of the release, which
// must give w's SHA-256 too.
func wheelURL(w ortWheel) (string, error) {
	resp, err := http.Get(ortIndex)
	if err != nil {
		return "", fmt.Errorf("listing ONNX Runtime %s: %w", OnnxRuntimeVersion, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("listing ONNX Runtime %s: %s: status %d", OnnxRuntimeVersion, ortIndex, resp.StatusCode)
	}
	var release struct {
		URLs []struct {
			Filename string `json:"filename"`
			URL      string `json:"url"`
			Digests  struct {
				SHA256 string `json:"sha256"`
			} `json:"digests"`
		} `json:"urls"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&release); err != nil {
		return "", fmt.Errorf("listing ONNX Runtime %s: %w", OnnxRuntimeVersion, err)
	}
	for _, f := range release.URLs {
		if f.Filename != w.filename() {
			continue
		}
		if f.Digests.SHA256 != w.sha256 {
			return "", fmt.Errorf("ONNX Runtime %s: PyPI lists SHA-256 %s, want %s", w.filename(), f.Digests.SHA256, w.sha256)
		}
		return f.URL, nil
	}
	return "", fmt.Errorf("ONNX Runtime %s: not in PyPI's listing (%s)", w.filename(), ortIndex)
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
	url, err := wheelURL(w)
	if err != nil {
		return err
	}
	log.Info().Str("version", OnnxRuntimeVersion).Str("url", url).Msg("downloading ONNX Runtime")
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	wheel, err := os.CreateTemp(filepath.Dir(dst), "wheel-*.zip")
	if err != nil {
		return err
	}
	defer os.Remove(wheel.Name())
	defer wheel.Close()
	resp, err := http.Get(url)
	if err != nil {
		return fmt.Errorf("downloading ONNX Runtime: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("downloading ONNX Runtime from %s: status %d", url, resp.StatusCode)
	}
	h := sha256.New()
	size, err := io.Copy(io.MultiWriter(wheel, h), resp.Body)
	if err != nil {
		return fmt.Errorf("downloading ONNX Runtime: %w", err)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != w.sha256 {
		return fmt.Errorf("ONNX Runtime from %s: SHA-256 %s, want %s", url, got, w.sha256)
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
	return fmt.Errorf("ONNX Runtime wheel %s has no %s", url, w.member)
}
