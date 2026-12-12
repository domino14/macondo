package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// The engine's and the nets' settings are read from the file once and
// kept as saved; unsaved nets are the configuration's.
func TestAppSettings(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigTritonUseTriton, true)
	cfg.Set(config.ConfigTritonHTTPURL, "gpu:8000")
	s := &GameService{cfg: cfg, settingsPath: filepath.Join(t.TempDir(), SettingsFileName)}
	is.Equal(s.engineSettings(), EngineSettings{})
	is.Equal(s.nets(), NetSettings{Triton: true, TritonURL: "gpu:8000"})

	is.NoErr(s.SaveSettings(Settings{
		Engine: &EngineSettings{Threads: 3, EndgameTableMB: 512},
		Nets:   &NetSettings{Models: map[string]string{"collins": "macondo-tf"}},
	}))
	is.Equal(s.engineSettings().Threads, 3)
	is.Equal(s.nets(), NetSettings{Models: map[string]string{"collins": "macondo-tf"}})

	// Read back from the file by a new run.
	s2 := &GameService{cfg: cfg, settingsPath: s.settingsPath}
	is.Equal(s2.engineSettings(), EngineSettings{Threads: 3, EndgameTableMB: 512})
	is.Equal(s2.nets().Models["collins"], "macondo-tf")

	// A search's own (a test's) wins over the app's.
	is.Equal(own(1, 3), 1)
	is.Equal(own(0, 3), 3)
}

// The value net judges listed moves: its chance to win after each, and
// the net named for the lexicon's family.
func TestNetValues(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	lib := os.Getenv("MACONDO_ONNXRUNTIME_LIB")
	if lib == "" {
		t.Skip("no ONNX Runtime library; set MACONDO_ONNXRUNTIME_LIB")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigOnnxRuntimeLib, lib)
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}
	s.keepAppSettings(&Settings{Nets: &NetSettings{Models: map[string]string{"english": "macondo-tf-selfplay", "collins": "macondo-tf"}}})
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	list, err := s.Moves(1, 5, false)
	moves := list.Moves
	is.NoErr(err)
	var sius []string
	for _, m := range moves {
		sius = append(sius, m.Siu)
	}
	vals, net, err := s.NetValues(1, sius)
	is.NoErr(err)
	is.True(net == "macondo-tf-selfplay" || net == "macondo-tf") // by the game's lexicon
	is.Equal(len(vals), len(sius))
	for i, v := range vals {
		is.Equal(v.Siu, sius[i])
		is.True(v.Win > 0 && v.Win < 100)
	}
}
