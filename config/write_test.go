package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/viper"
)

// The config file keeps what the user chose and nothing else: not the
// defaults, not the environment. Old defaults an older Macondo saved in it
// give way to today's, and the file drops them and anything equal to a
// default the next time it is written.
func TestWriteKeepsOnlyChoices(t *testing.T) {
	// Only this test's environment: none of the caller's MACONDO_ settings.
	for _, kv := range os.Environ() {
		if k, _, _ := strings.Cut(kv, "="); strings.HasPrefix(k, "MACONDO_") {
			t.Setenv(k, "")
			os.Unsetenv(k)
		}
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	t.Setenv("APPDATA", filepath.Join(home, "AppData"))
	t.Setenv("MACONDO_GEMINI_API_KEY", "from-the-environment")
	dir, err := os.UserConfigDir()
	if err != nil {
		t.Fatal(err)
	}
	dir = filepath.Join(dir, "macondo")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	data := t.TempDir()
	// As an older Macondo wrote it: every setting, defaults included.
	old := strings.Join([]string{
		"data-path: " + data,
		"default-lexicon: NWL23",
		"default-board-layout: SuperCrosswordGame",
		"ttable-mem-fraction: 0.25",
		"triton-model-name: macondo-nn",
		"ml-models-url: https://huggingface.co/domino14/macondo-value-nets/resolve/b8ccb8a8d36de043963657059f4095f0b720ad67",
		"gemini-api-key: \"\"",
		"aliases:",
		"  ss: sim -plies 5 -stop 99",
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(dir, "config.yaml"), []byte(old), 0o600); err != nil {
		t.Fatal(err)
	}

	c := &Config{}
	if err := c.Load(); err != nil {
		t.Fatal(err)
	}
	// The retired defaults give way to today's; the choices stand.
	for key, want := range map[string]string{
		ConfigTritonModelName:    "macondo-tf",
		ConfigMLModelsURL:        DefaultMLModelsURL,
		ConfigDefaultBoardLayout: "SuperCrosswordGame",
		ConfigDataPath:           data,
		ConfigGeminiApiKey:       "from-the-environment",
	} {
		if got := c.GetString(key); got != want {
			t.Errorf("%s: %q, want %q", key, got, want)
		}
	}

	c.Persist(ConfigDefaultLexicon, "CSW24")
	c.Set(ConfigOpenaiModel, "for-this-run-only")
	if err := c.Write(); err != nil {
		t.Fatal(err)
	}
	file := viper.New()
	file.SetConfigFile(filepath.Join(dir, "config.yaml"))
	if err := file.ReadInConfig(); err != nil {
		t.Fatal(err)
	}
	got := file.AllSettings()
	want := map[string]bool{
		ConfigDataPath: true, ConfigDefaultBoardLayout: true, ConfigDefaultLexicon: true, ConfigAliases: true,
	}
	for k := range got {
		if !want[k] {
			t.Errorf("the file keeps %s: %v", k, got[k])
		}
	}
	for k := range want {
		if _, ok := got[k]; !ok {
			t.Errorf("the file lost %s", k)
		}
	}
	if got[ConfigDefaultLexicon] != "CSW24" {
		t.Errorf("default-lexicon %v", got[ConfigDefaultLexicon])
	}
}
