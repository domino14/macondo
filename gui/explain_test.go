package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// An explanation without a model (MACONDO_NO_LLM: the explanation is the
// prompt): its own sim, compared with the move played; the finished sim
// explained again; a sim that reads the opponent's rack, after one without.
func TestExplain(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDeepseekApiKey, "")
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan ExplainUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onSim: func(SimUpdate) {},
		onExplain: func(u ExplainUpdate) { updates <- u }}
	_, err := s.Load("../gcgio/testdata/doug_v_emely.gcg")
	is.NoErr(err)
	wait := func() ExplainUpdate {
		var u ExplainUpdate
		for u = range updates {
			if !u.Running {
				break
			}
		}
		return u
	}
	sim := simWith(func(st *SimSettings) { st.Plies, st.Candidates, st.MaxTime, st.EndgameLeavesBag = 2, 5, 3, 0 })

	// No key, no explanation.
	_, err = s.Explain(7, ExplainSettings{Provider: "deepseek"}, sim, nil)
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "DeepSeek API key"))

	t.Setenv("MACONDO_NO_LLM", "1")
	// doug's AAEINRU at turn 7: he played 9G EAU.
	u, err := s.Explain(7, ExplainSettings{Provider: "deepseek"}, sim, nil)
	is.NoErr(err)
	is.True(u.Running)
	is.Equal(u.Stage, "sim")
	is.Equal(u.Model, "deepseek-flash") // the provider's default
	is.True(!u.Reused)
	u2 := wait()
	is.Equal(u2.Error, "")
	is.Equal(u2.Stage, "done")
	is.Equal(u2.Compared, "9G EAU")
	is.True(u2.Best != "")
	is.True(strings.Contains(u2.Text, "9G EAU")) // the prompt, compared with it
	is.True(strings.Contains(u2.Prompt, u2.Best))
	is.Equal(s.ExplainState().Text, u2.Text)

	// Again: the sim shown, finished, is explained; and not compared.
	u, err = s.Explain(7, ExplainSettings{Provider: "deepseek", Vs: explainVsNone}, sim, nil)
	is.NoErr(err)
	is.True(u.Reused)
	is.Equal(u.Stage, "asking")
	u2 = wait()
	is.Equal(u2.Stage, "done")
	is.Equal(u2.Compared, "")

	// Compared with a play of the sim's.
	other := s.SimState().Plays[2].Move
	u, err = s.Explain(7, ExplainSettings{Provider: "deepseek", Vs: other.Siu}, sim, nil)
	is.NoErr(err)
	is.True(u.Reused)
	u2 = wait()
	is.Equal(u2.Stage, "done")
	is.Equal(u2.Compared, other.Move)

	// With the sim's runner-up, and with nothing.
	u, err = s.Explain(7, ExplainSettings{Provider: "deepseek", Vs: explainVsRunnerUp}, sim, nil)
	is.NoErr(err)
	is.True(u.Reused)
	u2 = wait()
	is.Equal(u2.Stage, "done")
	is.Equal(u2.Compared, s.SimState().Plays[1].Move.Move)
	u, err = s.Explain(7, ExplainSettings{Provider: "deepseek", Vs: explainVsNone}, sim, nil)
	is.NoErr(err)
	is.True(u.Reused)
	u2 = wait()
	is.Equal(u2.Stage, "done")
	is.Equal(u2.Compared, "")

	// Reading the opponent's rack, at the next turn of doug's (no sim of
	// it yet): a sim without the read first.
	read := sim
	read.Infer, read.InferBudget, read.InferTime = true, 0, 2
	_, err = s.Explain(9, ExplainSettings{Provider: "deepseek"}, read, nil)
	is.NoErr(err)
	stages := map[string]bool{}
	for u2 = range updates {
		stages[u2.Stage] = true
		if !u2.Running {
			break
		}
	}
	is.Equal(u2.Error, "")
	is.True(stages["sim-baseline"])
	is.True(u2.Read)
	is.True(u2.Baseline)

	// Stopped while simming.
	long := sim
	long.MaxTime = 60
	_, err = s.Explain(11, ExplainSettings{Provider: "deepseek"}, long, nil)
	is.NoErr(err)
	s.StopExplain()
	is.Equal(wait().Stage, "stopped")
	is.True(!s.simming())
}

// A provider's key is kept in config.yaml.
func TestSetExplainKey(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	cfg := config.DefaultConfig()
	is.NoErr(cfg.Load())
	s := &GameService{cfg: cfg}
	for _, p := range s.ExplainProviders() {
		is.Equal(p.HasKey, p.Local)
	}
	is.NoErr(s.SetExplainKey("deepseek", " sk-test "))
	b, err := os.ReadFile(filepath.Join(dir, "macondo", "config.yaml"))
	is.NoErr(err)
	is.True(strings.Contains(string(b), "deepseek-api-key: sk-test"))
	for _, p := range s.ExplainProviders() {
		is.Equal(p.HasKey, p.Local || p.Name == "deepseek")
	}
	is.True(s.SetExplainKey("nobody", "x") != nil)
}
