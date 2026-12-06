package explainer

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// Each provider's default is one of its models, and the cheapest it
// lists, and the config's default model for it is the same (the config's
// own default: a config file may choose another).
func TestProvidersDefaultToTheirCheapestModel(t *testing.T) {
	is := is.New(t)
	// The config's defaults, not the user's config file.
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	cfg := config.DefaultConfig()
	is.NoErr(cfg.Load())
	configured := map[string]string{
		"deepseek":  cfg.GetString(config.ConfigDeepseekModel),
		"gemini":    cfg.GetString(config.ConfigGeminiModel),
		"openai":    cfg.GetString(config.ConfigOpenaiModel),
		"anthropic": cfg.GetString(config.ConfigAnthropicModel),
	}
	for _, p := range Providers {
		is.True(len(p.Models) > 0)
		is.Equal(p.Models[0].ID, p.Default) // the default first
		for _, m := range p.Models[1:] {
			if m.Price == nil || p.Models[0].Price == nil {
				continue
			}
			is.True(m.Price.In+m.Price.Out >= p.Models[0].Price.In+p.Models[0].Price.Out) // cheapest first
		}
		if c, ok := configured[p.Name]; ok {
			is.Equal(c, p.Default)
		}
	}
}

func TestCost(t *testing.T) {
	is := is.New(t)
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-12 }

	// DeepSeek at a weekday's peak (Thursday 07:00 UTC), and off it.
	peak := time.Date(2026, time.December, 3, 7, 0, 0, 0, time.UTC)
	usd, ok := Cost("deepseek", "deepseek-flash", 1_000_000, 100_000, peak)
	is.True(ok)
	is.True(near(usd, 0.30+0.12))
	usd, _ = Cost("deepseek", "deepseek-flash", 1_000_000, 100_000, peak.Add(4*time.Hour))
	is.True(near(usd, (0.30+0.12)/2))
	usd, _ = Cost("deepseek", "deepseek-flash", 1_000_000, 100_000, time.Date(2026, time.December, 5, 7, 0, 0, 0, time.UTC))
	is.True(near(usd, (0.30+0.12)/2)) // a Saturday

	// An introductory price, then the later one.
	usd, _ = Cost("gemini", "gemini-3.8-flash", 1_000_000, 0, time.Date(2026, time.December, 31, 23, 0, 0, 0, time.UTC))
	is.True(near(usd, 0.75))
	usd, _ = Cost("gemini", "gemini-3.8-flash", 1_000_000, 0, time.Date(2027, time.January, 1, 0, 0, 0, 0, time.UTC))
	is.True(near(usd, 1.50))

	// Local models are free; a model not listed has no known cost.
	usd, ok = Cost("llamacpp", "whatever", 5000, 5000, peak)
	is.True(ok)
	is.Equal(usd, 0.0)
	_, ok = Cost("openai", "gpt-unlisted", 5000, 5000, peak)
	is.True(!ok)
}

// OpenRouter's prices come from its list of models: per token, and only
// the models that can call tools.
func TestOpenRouterModels(t *testing.T) {
	is := is.New(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"data":[
			{"id":"vendor/tools","name":"Tools","pricing":{"prompt":"0.000001","completion":"0.000004"},"supported_parameters":["tools","temperature"]},
			{"id":"vendor/notools","name":"No tools","pricing":{"prompt":"0","completion":"0"},"supported_parameters":["temperature"]}]}`)
	}))
	defer srv.Close()
	old := openRouterModelsURL
	openRouterModelsURL = srv.URL
	openRouter.models = nil
	defer func() { openRouterModelsURL = old; openRouter.models = nil }()

	ms, err := OpenRouterModels(context.Background())
	is.NoErr(err)
	is.Equal(len(ms), 1)
	is.Equal(ms[0].ID, "vendor/tools")
	usd, ok := Cost("openrouter", "vendor/tools", 1_000_000, 1_000_000, time.Now())
	is.True(ok)
	is.True(math.Abs(usd-5) < 1e-9)
}
