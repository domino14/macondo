package explainer

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"sync"
	"time"
)

// The providers an explanation can come from, a few of each one's models,
// and what they cost, so that an app can offer a choice and say what an
// explanation cost. Prices are the providers' own list prices in US
// dollars per million tokens (standard tier, short prompts, no cache hits)
// and change over time: a model not listed here can still be asked for by
// name, its cost then unknown, and OpenRouter's prices come from its live
// list of models (OpenRouterModels).

// Price is what a million tokens cost, in and out. A price that changes
// on a date (an introductory one) gives the later price as Then, from
// Until on.
type Price struct {
	In    float64    `json:"in"`
	Out   float64    `json:"out"`
	Until *time.Time `json:"until,omitempty"`
	Then  *Price     `json:"then,omitempty"`
}

// At is the price at t.
func (p Price) At(t time.Time) Price {
	if p.Until != nil && p.Then != nil && !t.Before(*p.Until) {
		return p.Then.At(t)
	}
	return p
}

// Model is a model a provider offers: its name in the provider's API, a
// label, and its price (nil: not known).
type Model struct {
	ID    string `json:"id"`
	Label string `json:"label"`
	Price *Price `json:"price"`
	Note  string `json:"note,omitempty"`
}

// Provider is a provider of models: its name (as the config's
// genai-provider names it), a label, the config keys of its API key and
// model, its default model (a cheap one), and the models to offer, the
// cheapest first.
type Provider struct {
	Name      string  `json:"name"`
	Label     string  `json:"label"`
	KeyConfig string  `json:"keyConfig"`
	Default   string  `json:"default"`
	Models    []Model `json:"models"`
	// Local providers run on the user's own machine: free, and with no
	// key needed.
	Local bool `json:"local"`
	// Note says anything about the provider's prices worth knowing.
	Note string `json:"note,omitempty"`
}

func day(y int, m time.Month, d int) *time.Time {
	t := time.Date(y, m, d, 0, 0, 0, 0, time.UTC)
	return &t
}

// Providers are the providers, each with its models.
var Providers = []Provider{
	{
		Name: "deepseek", Label: "DeepSeek", KeyConfig: "deepseek-api-key",
		Default: "deepseek-flash",
		Models: []Model{
			{ID: "deepseek-flash", Label: "DeepSeek V4.1 Flash", Price: &Price{In: 0.30, Out: 1.20}},
			{ID: "deepseek-v4-pro", Label: "DeepSeek V4 Pro", Price: &Price{In: 1.32, Out: 3.96}},
		},
		Note: "half price off-peak (outside 01:00–04:00 and 06:00–10:00 UTC on weekdays), and less for a prompt it has seen",
	},
	{
		Name: "gemini", Label: "Google Gemini", KeyConfig: "gemini-api-key",
		Default: "gemini-3.1-flash-lite",
		Models: []Model{
			{ID: "gemini-3.1-flash-lite", Label: "Gemini 3.1 Flash-Lite", Price: &Price{In: 0.25, Out: 1.50}},
			{ID: "gemini-3.5-flash-lite", Label: "Gemini 3.5 Flash-Lite", Price: &Price{In: 0.30, Out: 2.50}},
			{ID: "gemini-3.8-flash", Label: "Gemini 3.8 Flash", Price: &Price{In: 0.75, Out: 3.75,
				Until: day(2027, time.January, 1), Then: &Price{In: 1.50, Out: 7.50}}},
			{ID: "gemini-4-hydrogen", Label: "Gemini 4 Hydrogen", Price: &Price{In: 1.50, Out: 7.50}},
			{ID: "gemini-3.1-pro-preview", Label: "Gemini 3.1 Pro (preview)", Price: &Price{In: 2, Out: 12}},
			{ID: "gemini-4-neon", Label: "Gemini 4 Neon", Price: &Price{In: 3, Out: 15}},
			{ID: "gemini-4-carbon", Label: "Gemini 4 Carbon", Price: &Price{In: 4, Out: 20}},
		},
	},
	{
		Name: "openai", Label: "OpenAI", KeyConfig: "openai-api-key",
		Default: "gpt-6-luna",
		Models: []Model{
			{ID: "gpt-6-luna", Label: "GPT-6 Luna", Price: &Price{In: 0.10, Out: 0.50}},
			{ID: "gpt-5.6-luna", Label: "GPT-5.6 Luna", Price: &Price{In: 0.20, Out: 1.20}},
			{ID: "gpt-6.1-terra", Label: "GPT-6.1 Terra", Price: &Price{In: 1, Out: 5}},
			{ID: "gpt-6.2-sol", Label: "GPT-6.2 Sol", Price: &Price{In: 2, Out: 10}},
			{ID: "gpt-6.2-astra", Label: "GPT-6.2 Astra", Price: &Price{In: 8, Out: 40}},
		},
	},
	{
		Name: "anthropic", Label: "Anthropic (Claude)", KeyConfig: "anthropic-api-key",
		Default: "claude-haiku-5-5",
		Models: []Model{
			{ID: "claude-haiku-5-5", Label: "Claude Haiku 5.5", Price: &Price{In: 0.10, Out: 0.50},
				Note: "for prompts up to 100K tokens; $0.50 in and $2.50 out past that"},
			{ID: "claude-sonnet-5-5", Label: "Claude Sonnet 5.5", Price: &Price{In: 2, Out: 10}},
			{ID: "claude-opus-5-5", Label: "Claude Opus 5.5", Price: &Price{In: 4, Out: 20}},
			{ID: "claude-fable-5-2", Label: "Claude Fable 5.2", Price: &Price{In: 8, Out: 40}},
		},
		Note: "less for a prompt it has seen: the cost shown counts every input token at the full price",
	},
	{
		Name: "openrouter", Label: "OpenRouter", KeyConfig: "openrouter-api-key",
		Default: openRouterDefaultModel,
		Models: []Model{
			{ID: openRouterDefaultModel, Label: "Nemotron 3 Ultra (free)", Price: &Price{}},
			{ID: "google/gemma-4-31b-it:free", Label: "Gemma 4 31B (free; often rate-limited)", Price: &Price{}},
			{ID: "deepseek/deepseek-v4.1-flash", Label: "DeepSeek V4.1 Flash"},
			{ID: "openai/gpt-6-luna", Label: "GPT-6 Luna"},
			{ID: "anthropic/claude-haiku-5.5", Label: "Claude Haiku 5.5"},
			{ID: "google/gemini-3.8-flash", Label: "Gemini 3.8 Flash"},
			{ID: "anthropic/claude-sonnet-5.5", Label: "Claude Sonnet 5.5"},
		},
		Note: "every model OpenRouter serves can be named; prices are OpenRouter's",
	},
	{
		Name: "llamacpp", Label: "llama.cpp (local)", KeyConfig: "llamacpp-api-key",
		Default: "llamacpp", Local: true,
		Models: []Model{{ID: "llamacpp", Label: "the model llama-server has loaded", Price: &Price{}}},
	},
}

// ProviderNamed is the provider of that name, nil if there's none.
func ProviderNamed(name string) *Provider {
	for i := range Providers {
		if Providers[i].Name == name {
			return &Providers[i]
		}
	}
	return nil
}

// PriceOf is a model's price, nil if not known: a local model's is zero,
// OpenRouter's from its live list (when it has been fetched).
func PriceOf(provider, model string) *Price {
	p := ProviderNamed(provider)
	if p == nil {
		return nil
	}
	if p.Local {
		return &Price{}
	}
	for _, m := range p.Models {
		if m.ID == model && m.Price != nil {
			return m.Price
		}
	}
	if provider == "openrouter" {
		openRouter.mu.Lock()
		defer openRouter.mu.Unlock()
		for _, m := range openRouter.models {
			if m.ID == model {
				return m.Price
			}
		}
	}
	return nil
}

// Cost is what an explanation by a model cost, in US dollars, from its
// tokens in and out, at the price when it was made; known is false when
// the model's price isn't.
func Cost(provider, model string, in, out int, at time.Time) (usd float64, known bool) {
	p := PriceOf(provider, model)
	if p == nil {
		return 0, false
	}
	pr := p.At(at)
	if provider == "deepseek" && DeepSeekOffPeak(at) {
		pr.In, pr.Out = pr.In/2, pr.Out/2
	}
	return (float64(in)*pr.In + float64(out)*pr.Out) / 1e6, true
}

// FormatUSD writes a cost: to a tenth of a cent, or less when it's that
// small.
func FormatUSD(usd float64) string {
	switch {
	case usd == 0:
		return "$0"
	case usd < 0.001:
		return fmt.Sprintf("$%.5f", usd)
	case usd < 0.1:
		return fmt.Sprintf("$%.4f", usd)
	}
	return fmt.Sprintf("$%.3f", usd)
}

// DeepSeekOffPeak is whether DeepSeek charges half at t: outside 01:00 to
// 04:00 and 06:00 to 10:00 UTC on weekdays.
func DeepSeekOffPeak(t time.Time) bool {
	t = t.UTC()
	if t.Weekday() == time.Saturday || t.Weekday() == time.Sunday {
		return true
	}
	h := t.Hour()
	return !(h >= 1 && h < 4 || h >= 6 && h < 10)
}

// OpenRouter's live list of models, fetched once (it needs no key).
var openRouter struct {
	mu      sync.Mutex
	models  []Model
	fetched time.Time
}

// openRouterModelsURL is the list's address (a var for tests).
var openRouterModelsURL = openRouterBaseURL + "/models"

// OpenRouterModels are the models OpenRouter serves, with their prices,
// fetched from its list (once an hour at most).
func OpenRouterModels(ctx context.Context) ([]Model, error) {
	openRouter.mu.Lock()
	if openRouter.models != nil && time.Since(openRouter.fetched) < time.Hour {
		ms := openRouter.models
		openRouter.mu.Unlock()
		return ms, nil
	}
	openRouter.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, openRouterModelsURL, nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("OpenRouter's list of models: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("OpenRouter's list of models: %s", resp.Status)
	}
	var list struct {
		Data []struct {
			ID      string `json:"id"`
			Name    string `json:"name"`
			Pricing struct {
				Prompt     string `json:"prompt"`
				Completion string `json:"completion"`
			} `json:"pricing"`
			Params []string `json:"supported_parameters"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		return nil, fmt.Errorf("OpenRouter's list of models: %w", err)
	}
	var ms []Model
	for _, d := range list.Data {
		// An explanation needs the model to call the explainer's tools.
		tools := false
		for _, p := range d.Params {
			tools = tools || p == "tools"
		}
		if !tools {
			continue
		}
		m := Model{ID: d.ID, Label: d.Name}
		in, err1 := strconv.ParseFloat(d.Pricing.Prompt, 64)
		out, err2 := strconv.ParseFloat(d.Pricing.Completion, 64)
		if err1 == nil && err2 == nil && in >= 0 && out >= 0 {
			// Its prices are per token.
			m.Price = &Price{In: in * 1e6, Out: out * 1e6}
		}
		ms = append(ms, m)
	}
	openRouter.mu.Lock()
	openRouter.models, openRouter.fetched = ms, time.Now()
	openRouter.mu.Unlock()
	return ms, nil
}
