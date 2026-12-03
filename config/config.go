package config

import (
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
	ConfigTritonURL                        = "triton-url"
	// ConfigTritonHTTPURL: Triton's HTTP address, where the Zig engine
	// reaches it (triton-url is its gRPC address, for Macondo's own nets).
	ConfigTritonHTTPURL      = "triton-http-url"
	ConfigTritonModelName    = "triton-model-name"
	ConfigTritonModelVersion = "triton-model-version"
	// ConfigTritonGRPCCompression: "none" (default) or "gzip" (for a Triton
	// across a network), for Macondo's gRPC requests and the engine's HTTP ones.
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
)

// Keys are the config keys `setconfig` sets.
var Keys = []string{
	ConfigDebug, ConfigKWGPathPrefix, ConfigDataPath, ConfigDefaultLexicon,
	ConfigDefaultLetterDistribution, ConfigDefaultBoardLayout, ConfigEndgameHash,
	ConfigLambdaFunctionName, ConfigNatsURL,
	ConfigCPUProfile, ConfigMEMProfile, ConfigTritonUseTriton, ConfigTritonURL, ConfigTritonHTTPURL,
	ConfigTritonModelName, ConfigTritonModelVersion, ConfigTritonGRPCCompression,
	ConfigOnnxRuntimeLib, ConfigOnnxThreads, ConfigMLModelsURL,
	ConfigGenaiProvider, ConfigGeminiModel, ConfigOpenaiModel, ConfigDeepseekModel,
	ConfigGeminiApiKey, ConfigOpenaiApiKey, ConfigOpenaiBaseURL,
	ConfigOpenrouterApiKey, ConfigOpenrouterModel, ConfigOpenrouterBaseURL,
	ConfigDeepseekApiKey, ConfigLlamaCppApiKey, ConfigLlamaCppModel,
	ConfigLlamaCppBaseURL, ConfigWooglesApiKey, ConfigWooglesURL, ConfigZigEngine,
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
	c.SetDefault(ConfigTritonURL, "localhost:8001")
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
	c.BindEnv(ConfigCPUProfile)
	c.BindEnv(ConfigMEMProfile)
	c.BindEnv(ConfigDefaultBoardLayout)
	c.BindEnv(ConfigTritonUseTriton)
	c.BindEnv(ConfigTritonURL)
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
			if verr, ok := err.(viper.ConfigFileNotFoundError); ok {
				// it's ok if config file is not found. fall back to environment.
				log.Err(verr).Msg("no config file found; falling back to environment variables")
			} else {
				panic(fmt.Errorf("fatal error config file: %w", err))
			}
		} else {
			log.Info().Str("config-file", c.ConfigFileUsed()).Msg("loaded config file")
		}
		// Handle upgrades of macondo by checking to see if data path still exists,
		// if we are reading from a file.
		recreateDataPath := false
		dp := c.GetString(ConfigDataPath)
		_, err := os.Stat(dp)
		if err != nil {
			log.Err(err).Msg("error-checking-for-datapath")
			recreateDataPath = true
		}
		if os.IsNotExist(err) {
			recreateDataPath = true
		}
		if recreateDataPath {
			log.Info().Str("old-data-path", dp).Msg("Did not find old data path. Recreating.")
			c.Set(ConfigDataPath, "./data")
		}
	}

	c.SetDefault(ConfigDataPath, "./data") // will be fixed by toAbsPath below if unspecified.
	c.SetDefault(ConfigDefaultLexicon, "NWL23")
	c.SetDefault(ConfigDefaultLetterDistribution, "English")
	c.SetDefault(ConfigTtableMemFraction, 0.25)
	c.SetDefault(ConfigDefaultBoardLayout, "CrosswordGame")
	c.SetDefault(ConfigTritonURL, "localhost:8001")
	c.SetDefault(ConfigTritonHTTPURL, "localhost:8000")
	c.SetDefault(ConfigTritonModelName, "macondo-tf")
	c.SetDefault(ConfigTritonModelVersion, "")
	c.SetDefault(ConfigTritonGRPCCompression, "none")
	c.SetDefault(ConfigMLModelsURL, DefaultMLModelsURL)
	c.SetDefault(ConfigGenaiProvider, "gemini")
	c.SetDefault(ConfigGeminiModel, "gemini-2.5-flash")
	c.SetDefault(ConfigOpenaiModel, "gpt-4.1")
	c.SetDefault(ConfigDeepseekModel, "deepseek-chat")
	c.SetDefault(ConfigGeminiApiKey, "")
	c.SetDefault(ConfigOpenaiApiKey, "")
	c.SetDefault(ConfigOpenrouterApiKey, "")
	c.SetDefault(ConfigOpenrouterBaseURL, "https://openrouter.ai/api/v1")
	c.SetDefault(ConfigDeepseekApiKey, "")
	c.SetDefault(ConfigLlamaCppApiKey, "")
	c.SetDefault(ConfigLlamaCppModel, "llamacpp") // llama-server answers with whatever it loaded
	c.SetDefault(ConfigLlamaCppBaseURL, "http://127.0.0.1:8080/v1")
	c.SetDefault(ConfigWooglesApiKey, "")
	c.SetDefault(ConfigWooglesURL, "https://woogles.io")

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

func (c *Config) Write() error {
	werr := c.WriteConfig()
	if _, ok := werr.(viper.ConfigFileNotFoundError); ok {

		if _, err := os.Stat(c.configPath); os.IsNotExist(err) {
			// Directory does not exist, create it
			err = os.Mkdir(c.configPath, 0700)
			if err != nil {
				return err
			}
			log.Info().Msgf("Directory created: %s", c.configPath)
		} else if err != nil {
			return err
		}
		return c.WriteConfigAs(filepath.Join(c.configPath, "config.yaml"))
	}
	return werr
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
// the running program. Empty when there is none.
func (c *Config) ZigEnginePath() string {
	if p := c.GetString(ConfigZigEngine); p != "" {
		return p
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	p := filepath.Join(filepath.Dir(exe), engineFile(runtime.GOOS))
	if _, err := os.Stat(p); err != nil {
		return ""
	}
	return p
}
