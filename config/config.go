package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"github.com/pbnjay/memory"
	"github.com/rs/zerolog/log"
	"github.com/spf13/viper"

	wglconfig "github.com/domino14/word-golib/config"
)

// Known config names
const (
	ConfigDebug                     string = "debug"
	ConfigKWGPathPrefix                    = "kwg-path-prefix"
	ConfigDataPath                         = "data-path"
	ConfigDefaultLexicon                   = "default-lexicon"
	ConfigDefaultLetterDistribution        = "default-letter-distribution"
	ConfigDefaultBoardLayout               = "default-board-layout"
	ConfigTtableMemFraction                = "ttable-mem-fraction"
	ConfigLambdaFunctionName               = "lambda-function-name"
	ConfigNatsURL                          = "nats-url"
	ConfigCPUProfile                       = "cpu-profile"
	ConfigMEMProfile                       = "mem-profile"
	ConfigTritonUseTriton                  = "triton-use-triton"
	// ConfigTritonHTTPURL: Triton's HTTP address, where the Zig engine
	// reaches it.
	ConfigTritonHTTPURL      = "triton-http-url"
	ConfigTritonModelName    = "triton-model-name"
	ConfigTritonModelVersion = "triton-model-version"
	// ConfigTritonGRPCCompression: "none" (default) or "gzip" (for a Triton
	// across a network), for the engine's requests.
	ConfigTritonGRPCCompression = "triton-grpc-compression"
	ConfigOnnxRuntimeLib        = "onnxruntime-lib"
	ConfigOnnxThreads           = "onnx-threads"
	ConfigMLModelsURL           = "ml-models-url"
	ConfigGenaiProvider         = "genai-provider"
	ConfigGeminiModel           = "gemini-model"
	ConfigOpenaiModel           = "openai-model"
	ConfigDeepseekModel         = "deepseek-model"
	ConfigGeminiApiKey          = "gemini-api-key"
	ConfigOpenaiApiKey          = "openai-api-key"
	ConfigOpenaiBaseURL         = "openai-base-url"
	ConfigOpenrouterApiKey      = "openrouter-api-key"
	ConfigOpenrouterModel       = "openrouter-model"
	ConfigOpenrouterBaseURL     = "openrouter-base-url"
	ConfigDeepseekApiKey        = "deepseek-api-key"
	ConfigAnthropicApiKey       = "anthropic-api-key"
	ConfigAnthropicModel        = "anthropic-model"
	ConfigLlamaCppApiKey        = "llamacpp-api-key"
	ConfigLlamaCppModel         = "llamacpp-model"
	ConfigLlamaCppBaseURL       = "llamacpp-base-url"
	ConfigWooglesApiKey         = "woogles-api-key"
	ConfigWooglesURL            = "woogles-url"
	ConfigAliases               = "aliases"

	// ConfigZigEngine is the Zig engine's binary; by default macondo-zig
	// beside the running program.
	ConfigZigEngine = "zig-engine"
	// ConfigEndgameHash is the endgame searches' table in MB, a power of
	// two (EndgameHashMB); unset, a quarter of the machine's memory.
	ConfigEndgameHash = "endgame-hash"
	// ConfigLabs turns on features still being built (the desktop app's
	// labs, gui/labs.go): their names, separated by commas or spaces.
	ConfigLabs = "labs"
)

// Keys are the config keys `setconfig` sets.
var Keys = []string{
	ConfigDebug, ConfigKWGPathPrefix, ConfigDataPath, ConfigDefaultLexicon,
	ConfigDefaultLetterDistribution, ConfigDefaultBoardLayout, ConfigEndgameHash,
	ConfigLambdaFunctionName, ConfigNatsURL,
	ConfigCPUProfile, ConfigMEMProfile, ConfigTritonUseTriton, ConfigTritonHTTPURL,
	ConfigTritonModelName, ConfigTritonModelVersion, ConfigTritonGRPCCompression,
	ConfigOnnxRuntimeLib, ConfigOnnxThreads, ConfigMLModelsURL,
	ConfigGenaiProvider, ConfigGeminiModel, ConfigOpenaiModel, ConfigDeepseekModel,
	ConfigGeminiApiKey, ConfigOpenaiApiKey, ConfigOpenaiBaseURL,
	ConfigOpenrouterApiKey, ConfigOpenrouterModel, ConfigOpenrouterBaseURL,
	ConfigDeepseekApiKey, ConfigAnthropicApiKey, ConfigAnthropicModel,
	ConfigLlamaCppApiKey, ConfigLlamaCppModel,
	ConfigLlamaCppBaseURL, ConfigWooglesApiKey, ConfigWooglesURL, ConfigZigEngine,
	ConfigLabs,
}

// DefaultMLModelsURL is where the CPU path downloads a value net it does not
// have: <url>/<name>/<version>/model.onnx. It names a fixed revision of the
// Hugging Face repository, so a release keeps playing with the nets it was
// tested with; shipping new nets means uploading them and changing this.
const DefaultMLModelsURL = "https://huggingface.co/domino14/macondo-value-nets/resolve/f3748d3c1289b7fa9ab6090c7bddb4063a90c3df"

type Config struct {
	sync.Mutex

	viper.Viper

	configPath    string
	wglconfig     *wglconfig.Config
	wglconfigOnce sync.Once
	// saved is what the config file holds: what was in it when it was
	// loaded, less defaults (stale ones too, see dropDefaults), and what
	// Persist has set since. Write saves this and nothing else, so neither
	// a default nor the environment ends up in the file, and a release's
	// new defaults reach everyone who hasn't chosen otherwise.
	saved map[string]any
	// defaults are the settings' defaults (Load).
	defaults map[string]any
}

// Persist sets key and saves it in the config file at the next Write: a
// setting the user chose. Set alone changes this run only.
func (c *Config) Persist(key string, value any) {
	c.Set(key, value)
	if c.saved == nil {
		c.saved = map[string]any{}
	}
	c.saved[strings.ToLower(key)] = value
}

// retiredDefault reports whether value is a default of key that an older
// Macondo wrote into config files (it saved every setting): a fixed
// revision of the value nets' repository, and the old CNN's name. Such a
// value would hold a user to old nets that may no longer be served.
func retiredDefault(key string, value any) bool {
	v, ok := value.(string)
	if !ok {
		return false
	}
	switch key {
	case ConfigMLModelsURL:
		return strings.HasPrefix(v, "https://huggingface.co/domino14/macondo-value-nets/resolve/") && v != DefaultMLModelsURL
	case ConfigTritonModelName:
		return v == "macondo-nn"
	}
	return false
}

// dropDefaults takes out of the file's settings those it needn't hold: a
// value equal to today's default, and a retired default, which gives way
// to today's.
func (c *Config) dropDefaults() {
	for k, v := range c.saved {
		if retiredDefault(k, v) {
			log.Info().Str("key", k).Interface("old", v).Interface("now", c.defaults[k]).Msg("ignoring an old default saved in the config file")
			c.Set(k, c.defaults[k])
			delete(c.saved, k)
			continue
		}
		if d, ok := c.defaults[k]; ok && fmt.Sprint(d) == fmt.Sprint(v) {
			delete(c.saved, k)
		}
	}
}

func DefaultConfig() *Config {
	c := &Config{}
	c.Viper = *viper.New()

	replacer := strings.NewReplacer("-", "_")
	c.SetEnvKeyReplacer(replacer)

	c.AutomaticEnv()
	c.SetEnvPrefix("macondo")

	c.SetDefault(ConfigDefaultLexicon, "NWL23")
	c.SetDefault(ConfigDefaultLetterDistribution, "English")
	c.SetDefault(ConfigTtableMemFraction, 0.25)
	c.SetDefault(ConfigDefaultBoardLayout, "CrosswordGame")
	c.SetDefault(ConfigTritonUseTriton, false)
	c.SetDefault(ConfigTritonHTTPURL, "localhost:8000")
	c.SetDefault(ConfigTritonModelName, "macondo-tf")
	c.SetDefault(ConfigTritonModelVersion, "")
	c.SetDefault(ConfigTritonGRPCCompression, "none")
	c.SetDefault(ConfigMLModelsURL, DefaultMLModelsURL)
	// Read from an env var MACONDO_DATA_PATH. This might not be a good way to do it:
	c.SetDefault(ConfigDataPath, c.GetString(ConfigDataPath))

	return c
}

// Load reads the config file (config.yaml in Macondo's config folder) and
// the MACONDO_ environment variables.
func (c *Config) Load() error {
	c.Viper = *viper.New()
	c.SetConfigName("config")
	c.SetConfigType("yaml")
	// If no config file is found:
	c.SetEnvPrefix("macondo")
	// allow env vars to be specified with `_` instead of `-`
	replacer := strings.NewReplacer("-", "_")
	c.SetEnvKeyReplacer(replacer)

	// Explicitly bind env vars.
	c.BindEnv(ConfigDataPath)
	c.BindEnv(ConfigDefaultLexicon)
	c.BindEnv(ConfigDefaultLetterDistribution)
	c.BindEnv(ConfigTtableMemFraction)
	c.BindEnv(ConfigLambdaFunctionName)
	c.BindEnv(ConfigNatsURL)
	c.BindEnv(ConfigDebug)
	c.BindEnv(ConfigKWGPathPrefix)
	c.BindEnv(ConfigZigEngine)
	c.BindEnv(ConfigEndgameHash)
	c.BindEnv(ConfigLabs)
	c.BindEnv(ConfigCPUProfile)
	c.BindEnv(ConfigMEMProfile)
	c.BindEnv(ConfigDefaultBoardLayout)
	c.BindEnv(ConfigTritonUseTriton)
	c.BindEnv(ConfigTritonHTTPURL)
	c.BindEnv(ConfigTritonModelName)
	c.BindEnv(ConfigTritonModelVersion)
	c.BindEnv(ConfigTritonGRPCCompression)
	c.BindEnv(ConfigOnnxRuntimeLib)
	c.BindEnv(ConfigOnnxThreads)
	c.BindEnv(ConfigMLModelsURL)
	c.BindEnv(ConfigGenaiProvider)
	c.BindEnv(ConfigGeminiModel)
	c.BindEnv(ConfigOpenaiModel)
	c.BindEnv(ConfigDeepseekModel)
	c.BindEnv(ConfigGeminiApiKey)
	c.BindEnv(ConfigOpenaiApiKey)
	c.BindEnv(ConfigOpenaiBaseURL)
	c.BindEnv(ConfigOpenrouterApiKey)
	c.BindEnv(ConfigOpenrouterModel)
	c.BindEnv(ConfigOpenrouterBaseURL)
	c.BindEnv(ConfigDeepseekApiKey)
	c.BindEnv(ConfigAnthropicApiKey)
	c.BindEnv(ConfigAnthropicModel)
	c.BindEnv(ConfigLlamaCppApiKey)
	c.BindEnv(ConfigLlamaCppModel)
	c.BindEnv(ConfigLlamaCppBaseURL)
	c.BindEnv(ConfigWooglesApiKey)
	c.BindEnv(ConfigWooglesURL)

	cfgdir, err := os.UserConfigDir()
	if err != nil {
		log.Err(err).Msg("could not get cfgdir; falling back to environment variables")
	} else {
		cfgdir = filepath.Join(cfgdir, "macondo")

		c.AddConfigPath(cfgdir)
		c.configPath = cfgdir
		err = c.ReadInConfig()
		if err != nil {
			if _, ok := err.(viper.ConfigFileNotFoundError); ok {
				// No config file yet (a new user): the environment and the
				// defaults.
				log.Info().Str("config-dir", cfgdir).Msg("no config file; using the environment and defaults")
			} else {
				panic(fmt.Errorf("fatal error config file: %w", err))
			}
		} else {
			log.Info().Str("config-file", c.ConfigFileUsed()).Msg("loaded config file")
			private(cfgdir, c.ConfigFileUsed())
			file := viper.New()
			file.SetConfigFile(c.ConfigFileUsed())
			if err := file.ReadInConfig(); err == nil {
				c.saved = file.AllSettings()
			}
		}
		// Handle upgrades of macondo by checking to see if data path still exists,
		// if we are reading from a file.
		// An unset one is no news; a set one that's gone is said.
		if dp := c.GetString(ConfigDataPath); dp != "" {
			if _, err := os.Stat(dp); err != nil {
				log.Warn().Err(err).Str("old-data-path", dp).Msg("the data path is gone; using ./data")
				c.Set(ConfigDataPath, "./data")
				delete(c.saved, ConfigDataPath)
			}
		}
	}

	c.SetDefault(ConfigDataPath, "./data") // will be fixed by toAbsPath below if unspecified.
	c.defaults = map[string]any{
		ConfigDefaultLexicon:            "NWL23",
		ConfigDefaultLetterDistribution: "English",
		ConfigTtableMemFraction:         0.25,
		ConfigDefaultBoardLayout:        "CrosswordGame",
		ConfigTritonHTTPURL:             "localhost:8000",
		ConfigTritonModelName:           "macondo-tf",
		ConfigTritonModelVersion:        "",
		ConfigTritonGRPCCompression:     "none",
		ConfigMLModelsURL:               DefaultMLModelsURL,
		ConfigGenaiProvider:             "gemini",
		ConfigGeminiModel:               "gemini-3.1-flash-lite",
		ConfigOpenaiModel:               "gpt-6-luna",
		ConfigDeepseekModel:             "deepseek-flash",
		ConfigGeminiApiKey:              "",
		ConfigOpenaiApiKey:              "",
		ConfigOpenrouterApiKey:          "",
		ConfigOpenrouterBaseURL:         "https://openrouter.ai/api/v1",
		ConfigDeepseekApiKey:            "",
		ConfigAnthropicApiKey:           "",
		ConfigAnthropicModel:            "claude-haiku-5-5",
		ConfigLlamaCppApiKey:            "",
		ConfigLlamaCppModel:             "llamacpp",
		ConfigLlamaCppBaseURL:           "http://127.0.0.1:8080/v1",
		ConfigWooglesApiKey:             "",
		ConfigWooglesURL:                "https://woogles.io",
	}
	for k, v := range c.defaults {
		c.SetDefault(k, v)
	}
	c.dropDefaults()

	return nil
}

// the WGLConfig is a config used for the word-golib library. It is a
// reduced version of this overall config. We calculate it here to avoid
// passing this entire config to that library (and causing a circular import as well).
// This sub-config is not meant to change after we first start this program.
func (c *Config) WGLConfig() *wglconfig.Config {
	c.wglconfigOnce.Do(func() {
		c.wglconfig = &wglconfig.Config{
			DataPath:      c.GetString(ConfigDataPath),
			KWGPathPrefix: c.GetString(ConfigKWGPathPrefix),
		}
	})
	return c.wglconfig
}

func (c *Config) AdjustRelativePaths(basepath string) {
	basepath = FindBasePath(basepath)
	absPath := toAbsPath(basepath, c.GetString(ConfigDataPath), "datapath")
	log.Info().Str("absPath", absPath).Msg("setting absolute data path")
	c.Set(ConfigDataPath, absPath)
}

// SanitizedSettings returns all settings with API keys elided for safe logging
func (c *Config) SanitizedSettings() map[string]interface{} {
	settings := c.AllSettings()
	sanitized := make(map[string]interface{})

	// Copy all settings
	for k, v := range settings {
		sanitized[k] = v
	}

	// Elide API keys
	apiKeyFields := []string{
		ConfigGeminiApiKey,
		ConfigOpenaiApiKey,
		ConfigOpenrouterApiKey,
		ConfigDeepseekApiKey,
		ConfigAnthropicApiKey,
		ConfigLlamaCppApiKey,
		ConfigWooglesApiKey,
	}

	for _, field := range apiKeyFields {
		if val, ok := sanitized[field]; ok {
			if strVal, ok := val.(string); ok && strVal != "" {
				// Show first 4 chars and elide the rest
				if len(strVal) > 4 {
					sanitized[field] = strVal[:4] + "..." + strVal[len(strVal)-4:]
				} else {
					sanitized[field] = "***"
				}
			}
		}
	}

	return sanitized
}

// Dir is Macondo's config folder ("" if there is none).
func (c *Config) Dir() string {
	return c.configPath
}

// Write saves the config file: the settings it held and those Persist set
// (see saved), never defaults or the environment.
func (c *Config) Write() error {
	if c.configPath == "" {
		return errors.New("no config folder")
	}
	if err := os.MkdirAll(c.configPath, 0o700); err != nil {
		return err
	}
	path := c.ConfigFileUsed()
	if path == "" {
		path = filepath.Join(c.configPath, "config.yaml")
	}
	file := viper.New()
	for k, v := range c.saved {
		file.Set(k, v)
	}
	if err := file.WriteConfigAs(path); err != nil {
		return err
	}
	private(c.configPath, path)
	return nil
}

// private makes the config folder (0700) and file (0600) the user's alone:
// the file holds API keys. One an older Macondo made may be readable by
// all, and MkdirAll leaves a folder that's there as it is.
func private(dir, file string) {
	for path, mode := range map[string]os.FileMode{dir: 0o700, file: 0o600} {
		if err := os.Chmod(path, mode); err != nil {
			log.Debug().Err(err).Str("path", path).Msg("config-not-private")
		}
	}
}

func FindBasePath(path string) string {
	// Search up a path until we find the toplevel dir with data/ under it.
	// This will likely do bad things if there is no such dir but right now we
	// are running stuff from within the macondo directory and ultimately we want
	// to use something like $HOME/.macondo anyway rather than the exe path.
	oldpath := ""
	for oldpath != path {
		data := filepath.Join(path, "data")
		_, err := os.Stat(data)
		if !(os.IsNotExist(err)) {
			log.Debug().Str("data", data).Msg("found data dir")
			break
		}
		oldpath = path
		path = filepath.Dir(path)
	}
	// Prevent the function from infinite-looping. If we make it all the way to
	// the top then exit anyway.
	log.Debug().Str("basepath", path).Msg("returning base-path")
	return path
}

func toAbsPath(basepath string, path string, logname string) string {
	if strings.HasPrefix(path, "./") {
		path = filepath.Join(basepath, path)
		log.Info().Str(logname, path).Msgf("adjusted relative path")
	}
	return path
}

// The engine's largest table, in MB (its EndgameHash option's maximum).
const maxEndgameHashMB = 65536

// EndgameHashMB is the table endgames, pre-endgames and sims' endgame
// leaves search with, in MB, a power of two: endgame-hash, else an old
// ttable-mem-fraction in the config file as that share of the machine's
// memory, else a quarter of it. A size over half the machine's memory (a
// config from a bigger machine) is cut to a quarter, note saying so; the
// config is left as it is.
func (c *Config) EndgameHashMB() (mb int, note string) {
	total := int(memory.TotalMemory() >> 20)
	quarter := 256
	if total > 0 {
		quarter = total / 4
	}
	switch {
	case c.GetInt(ConfigEndgameHash) > 0:
		mb = c.GetInt(ConfigEndgameHash)
		if total > 0 && mb > total/2 {
			cut := FloorPowerOfTwo(quarter)
			note = fmt.Sprintf("endgame-hash %d MB is more than half this machine's memory (%d MB): %d MB, a quarter of it, for this session", mb, total, cut)
			mb = quarter
		}
	case c.InConfig(ConfigTtableMemFraction) && total > 0:
		mb = int(c.GetFloat64(ConfigTtableMemFraction) * float64(total))
	default:
		mb = quarter
	}
	return min(FloorPowerOfTwo(mb), maxEndgameHashMB), note
}

// SimTableMB is the table a sim's endgame searches share when the sim
// doesn't name one, in MB: an eighth of the machine's memory as a power of
// two, from 64 MB to 1 GB. Those searches keep the table from one to the
// next, so a bigger one is faster up to about 1 GB (a sim from five tiles
// in the bag on 16 threads took 30.7 s at 64 MB, 15.9 s at 256 MB and 12.2
// s at 1 GB and at 2 GB); a small machine keeps its memory instead.
func SimTableMB() int {
	return simTableFor(int(memory.TotalMemory() >> 20))
}

// simTableFor is SimTableMB for a machine with total MB of memory (0:
// unknown).
func simTableFor(total int) int {
	if total <= 0 {
		return 256
	}
	return min(max(FloorPowerOfTwo(total/8), 64), 1024)
}

// FloorPowerOfTwo is the largest power of two no more than n (1 for n < 2).
func FloorPowerOfTwo(n int) int {
	p := 1
	for p*2 <= n {
		p *= 2
	}
	return p
}

// engineFile is the engine's file name on the system goos.
func engineFile(goos string) string {
	if goos == "windows" {
		return "macondo-zig.exe"
	}
	return "macondo-zig"
}

// ZigEnginePath is the Zig engine's binary: the zig-engine setting
// (MACONDO_ZIG_ENGINE), or macondo-zig (macondo-zig.exe on Windows) beside
// the running program (in the app bundle on macOS). Empty when there is
// none.
func (c *Config) ZigEnginePath() string {
	if p := c.GetString(ConfigZigEngine); p != "" {
		return p
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	dir := filepath.Dir(exe)
	p := filepath.Join(dir, engineFile(runtime.GOOS))
	if _, err := os.Stat(p); err == nil {
		return p
	}
	return ""
}
