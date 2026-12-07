package game

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/dataloaders"
)

// The value nets run in the engine (macondo-zig): on a Triton server it
// reaches over HTTP (triton-use-triton), else on ONNX Runtime in the
// engine, from model files Macondo makes available first.

// EngineMLModel is the net a game in this lexicon plays with, given a base
// name (see ResolveMLModel): one the Triton server has, else a model file,
// downloaded if it isn't there yet (the engine never downloads one), with
// ONNX Runtime to run it on (EnsureOnnxRuntime).
func EngineMLModel(cfg *config.Config, base, lexicon string, ld *tilemapping.LetterDistribution) (string, error) {
	return EngineMLModelOn(cfg, base, lexicon, ld, configuredTriton(cfg))
}

// configuredTriton is the Triton server's address the configuration names
// (triton-http-url) if it runs the nets there (triton-use-triton), else "".
func configuredTriton(cfg *config.Config) string {
	if cfg.GetBool(config.ConfigTritonUseTriton) {
		return cfg.GetString(config.ConfigTritonHTTPURL)
	}
	return ""
}

// EngineMLModelOn is EngineMLModel with the nets on the Triton server at
// triton ("host:port" or a URL), or on this computer for "", whatever the
// configuration says.
func EngineMLModelOn(cfg *config.Config, base, lexicon string, ld *tilemapping.LetterDistribution, triton string) (string, error) {
	server := ""
	if triton != "" {
		server = tritonHTTPBase(triton)
	}
	name, err := ResolveMLModelOn(cfg, base, lexicon, ld, server)
	if err != nil {
		return "", err
	}
	if server != "" {
		warnStaleEngine(cfg, name)
		return name, nil
	}
	return name, EnsureEngineMLModel(cfg, name, lexicon)
}

// EnsureEngineMLModel makes the net of this name (not resolved for the
// lexicon) available to the engine on this computer: its model file,
// downloaded if it isn't there, and ONNX Runtime to run it on.
func EnsureEngineMLModel(cfg *config.Config, name, lexicon string) error {
	if err := EnsureMLModel(cfg, name, lexicon); err != nil {
		return fmt.Errorf("model %s: %w", name, err)
	}
	// The engine will run it on ONNX Runtime: download that too if it
	// isn't there (the engine says so if it can't load it).
	if err := EnsureOnnxRuntime(cfg); err != nil {
		log.Warn().Err(err).Msg("could not download ONNX Runtime")
	}
	return nil
}

// EngineMLOptions are the engine's settings for running a value net: on
// Triton, its HTTP address, compression and the models' version (empty:
// the server's latest); else ONNX Runtime's library and threads and the
// models' version. Each is given, so that they can be sent again when the
// configuration changes.
func EngineMLOptions(cfg *config.Config) [][2]string {
	return EngineMLOptionsOn(cfg, configuredTriton(cfg))
}

// EngineMLOptionsOn is EngineMLOptions with the nets on the Triton server
// at triton, or on this computer for "", whatever the configuration says.
func EngineMLOptionsOn(cfg *config.Config, triton string) [][2]string {
	if triton != "" {
		compression := cfg.GetString(config.ConfigTritonGRPCCompression)
		if compression != "gzip" {
			compression = "none"
		}
		return [][2]string{
			{"TritonUrl", tritonHTTPBase(triton)},
			{"TritonCompression", compression},
			{"ModelVersion", emptyOption(cfg.GetString(config.ConfigTritonModelVersion))},
		}
	}
	return [][2]string{
		{"TritonUrl", "<empty>"},
		{"OnnxRuntimeLib", emptyOption(OnnxRuntimeLib(cfg))},
		{"OnnxThreads", strconv.Itoa(max(cfg.GetInt(config.ConfigOnnxThreads), 0))},
		{"ModelVersion", MLModelVersion(cfg)},
	}
}

// emptyOption is a string option's value as SIU writes it: <empty> for "".
func emptyOption(s string) string {
	if s == "" {
		return "<empty>"
	}
	return s
}

var staleEngineChecked sync.Map // model name -> struct{}

// warnStaleEngine warns, once per model, when the TensorRT engine in the
// local model repository (which Triton serves, when it's this machine's)
// wasn't built from the model.onnx beside it: built from another file
// (pytorch/build-engines.sh records the file's SHA-256), or older than it.
func warnStaleEngine(cfg *config.Config, name string) {
	if _, done := staleEngineChecked.LoadOrStore(name, struct{}{}); done {
		return
	}
	dir := filepath.Join(dataloaders.StrategyParamsPath(cfg.WGLConfig()), "default", "models", name, MLModelVersion(cfg))
	stale := engineStale(dir)
	if stale {
		log.Warn().Str("model", name).Str("dir", dir).
			Msg("Triton's engine for this model was not built from its model.onnx: run pytorch/build-engines.sh and reload the model")
	}
}

// engineStale says whether the model.plan in dir wasn't built from the
// model.onnx beside it (false when either is missing).
func engineStale(dir string) bool {
	plan, err := os.Stat(filepath.Join(dir, "model.plan"))
	if err != nil {
		return false
	}
	onnxPath := filepath.Join(dir, "model.onnx")
	onnx, err := os.Stat(onnxPath)
	if err != nil {
		return false
	}
	stamp, err := os.ReadFile(filepath.Join(dir, "model.plan.onnx-sha256"))
	if err != nil {
		return onnx.ModTime().After(plan.ModTime())
	}
	b, err := os.ReadFile(onnxPath)
	if err != nil {
		return false
	}
	return strings.TrimSpace(string(stamp)) != fmt.Sprintf("%x", sha256.Sum256(b))
}

// tritonHTTPBase is Triton's HTTP address as a URL: "host:port" gets
// http://.
func tritonHTTPBase(addr string) string {
	addr = strings.TrimRight(strings.TrimSpace(addr), "/")
	if strings.Contains(addr, "://") {
		return addr
	}
	return "http://" + addr
}

// tritonRepos are the models in each Triton server's repository (loaded or
// not), by URL, read once per server.
var tritonRepos sync.Map // string -> map[string]bool

// tritonHasModel reports whether the Triton server at base (an http://
// URL) has a model of this name in its repository, loaded or not.
func tritonHasModel(base, name string) (bool, error) {
	if repo, ok := tritonRepos.Load(base); ok {
		return repo.(map[string]bool)[name], nil
	}
	client := http.Client{Timeout: 5 * time.Second}
	resp, err := client.Post(base+"/v2/repository/index", "application/json", strings.NewReader("{}"))
	if err != nil {
		return false, fmt.Errorf("listing Triton's models at %s: %w", base, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("listing Triton's models at %s: %s", base, resp.Status)
	}
	var models []struct {
		Name string `json:"name"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&models); err != nil {
		return false, fmt.Errorf("listing Triton's models at %s: %w", base, err)
	}
	repo := map[string]bool{}
	for _, m := range models {
		repo[m.Name] = true
	}
	tritonRepos.Store(base, repo)
	return repo[name], nil
}
