package game

import (
	"fmt"
	"strconv"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/triton"
)

// The value nets run in the engine (macondo-zig): on a Triton server it
// reaches over HTTP (triton-use-triton), else on ONNX Runtime in the
// engine, from model files Macondo makes available first.

// EngineMLModel is the net a game in this lexicon plays with, given a base
// name (see ResolveMLModel): one the Triton server has, else a model file,
// downloaded if it isn't there yet (the engine never downloads one).
func EngineMLModel(cfg *config.Config, base, lexicon string, ld *tilemapping.LetterDistribution) (string, error) {
	server := ""
	if cfg.GetBool(config.ConfigTritonUseTriton) {
		server = triton.HTTPBase(cfg.GetString(config.ConfigTritonHTTPURL))
	}
	name, err := ResolveMLModelOn(cfg, base, lexicon, ld, server)
	if err != nil {
		return "", err
	}
	if server == "" {
		if err := EnsureMLModel(cfg, name, lexicon); err != nil {
			return "", fmt.Errorf("model %s: %w", name, err)
		}
	}
	return name, nil
}

// EngineMLOptions are the engine's settings for running a value net: on
// Triton, its HTTP address, compression and the models' version (empty:
// the server's latest); else ONNX Runtime's library and threads and the
// models' version. Each is given, so that they can be sent again when the
// configuration changes.
func EngineMLOptions(cfg *config.Config) [][2]string {
	if cfg.GetBool(config.ConfigTritonUseTriton) {
		compression := cfg.GetString(config.ConfigTritonGRPCCompression)
		if compression != "gzip" {
			compression = "none"
		}
		return [][2]string{
			{"TritonUrl", triton.HTTPBase(cfg.GetString(config.ConfigTritonHTTPURL))},
			{"TritonCompression", compression},
			{"ModelVersion", emptyOption(cfg.GetString(config.ConfigTritonModelVersion))},
		}
	}
	return [][2]string{
		{"TritonUrl", "<empty>"},
		{"OnnxRuntimeLib", emptyOption(cfg.GetString(config.ConfigOnnxRuntimeLib))},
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
