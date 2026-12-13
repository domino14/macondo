//go:build !js

package explainer

import (
	"context"
	"fmt"
	"strings"

	"github.com/Ingenimax/agent-sdk-go/pkg/interfaces"
	"github.com/Ingenimax/agent-sdk-go/pkg/llm/deepseek"
	"github.com/Ingenimax/agent-sdk-go/pkg/llm/gemini"
	"github.com/Ingenimax/agent-sdk-go/pkg/llm/openai"
	"github.com/Ingenimax/agent-sdk-go/pkg/logging"
	"github.com/rs/zerolog/log"
	"google.golang.org/genai"
)

// The providers' clients (clients_js.go: none in the browser, where the
// SDKs would be most of the app's size).

func (s *Service) createClient(ctx context.Context) (interfaces.LLM, error) {
	switch s.config.Provider {
	case "gemini":
		return s.createGeminiClient(ctx)
	case "openai":
		log.Info().Msg("Using OpenAI client")
		return s.createOpenAIClient()
	case "openrouter":
		log.Info().Msg("Using OpenRouter client")
		return s.createOpenRouterClient()
	case "deepseek":
		log.Info().Msg("Using DeepSeek client")
		return s.createDeepSeekClient()
	case "llamacpp":
		log.Info().Msg("Using llama.cpp client")
		return s.createLlamaCppClient()
	case "anthropic":
		log.Info().Msg("Using Anthropic client")
		return s.createAnthropicClient()
	default:
		return nil, fmt.Errorf("unsupported provider: %s", s.config.Provider)
	}
}

func (s *Service) createGeminiClient(ctx context.Context) (interfaces.LLM, error) {
	authOption := gemini.WithAPIKey(s.config.APIKey)
	backendOption := gemini.WithBackend(genai.BackendGeminiAPI)

	model := s.config.Model
	if model == "" {
		model = ProviderNamed("gemini").Default
	}
	log.Info().Str("model", model).Msg("Using Gemini model")
	return gemini.NewClient(ctx, authOption, backendOption, gemini.WithModel(model))
}

func (s *Service) createOpenAIClient() (interfaces.LLM, error) {
	model := s.config.Model
	logger := logging.New()

	if model == "" {
		model = ProviderNamed("openai").Default
	}
	opts := []openai.Option{
		openai.WithModel(model),
		openai.WithLogger(logger),
	}
	if s.config.BaseURL != "" {
		log.Info().Str("base_url", s.config.BaseURL).Msg("Using custom OpenAI base URL")
		opts = append(opts, openai.WithBaseURL(s.config.BaseURL))
	}
	log.Info().Str("model", model).Msg("Using OpenAI model")
	return openai.NewClient(s.config.APIKey, opts...), nil
}

func (s *Service) createOpenRouterClient() (interfaces.LLM, error) {
	model := s.config.Model
	if model == "" {
		model = openRouterDefaultModel
	}
	baseURL := s.config.BaseURL
	if baseURL == "" {
		baseURL = openRouterBaseURL
	}
	// OpenRouter names a model "vendor/model", with an optional ":free" or
	// other variant on the end. A bare "gpt-4.1" is an OpenAI name, and what
	// comes back for one is a 400 that doesn't say which part was wrong.
	if !strings.Contains(model, "/") {
		log.Warn().Str("model", model).Msg(
			"openrouter model names look like vendor/model (nvidia/nemotron-3-ultra-550b-a55b:free); " +
				"this one is likely to be rejected")
	}
	log.Info().Str("model", model).Str("base_url", baseURL).Msg("Using OpenRouter model")
	return openai.NewClient(
		s.config.APIKey,
		openai.WithModel(model),
		openai.WithBaseURL(baseURL),
		openai.WithLogger(logging.New()),
	), nil
}

func (s *Service) createDeepSeekClient() (interfaces.LLM, error) {
	model := s.config.Model
	logger := logging.New()

	if model == "" {
		model = ProviderNamed("deepseek").Default
	}
	modelOption := deepseek.WithModel(model)
	log.Info().Str("model", model).Msg("Using DeepSeek model")
	return deepseek.NewClient(
		s.config.APIKey,
		modelOption,
		deepseek.WithLogger(logger),
	), nil
}

