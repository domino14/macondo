//go:build !js

package explainer

import (
	"context"
	"fmt"
	"strings"

	"github.com/Ingenimax/agent-sdk-go/pkg/interfaces"
	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
	"github.com/rs/zerolog/log"
)

// Claude, through Anthropic's own Go SDK. The agent SDK's Anthropic client
// sends a temperature on every request, which the current Claude models
// refuse, so this is a client of our own behind the same interface: the
// explainer's tools, its system prompt and its limit on tool rounds, run as
// the Messages API's tool loop.

// anthropicMaxTokens caps each reply. An explanation is a few paragraphs;
// the rest is room for the model's thinking.
const anthropicMaxTokens = 16000

// anthropicFallbackModels are the models a refused request can be answered
// by another model for, inside the same call (the API's server-side
// fallbacks): Claude Haiku has none.
var anthropicFallbackModels = map[string]bool{
	"claude-opus-5-5":   true,
	"claude-sonnet-5-5": true,
	"claude-fable-5-2":  true,
}

func (s *Service) createAnthropicClient() (interfaces.LLM, error) {
	model := s.config.Model
	if model == "" {
		model = ProviderNamed("anthropic").Default
	}
	var opts []option.RequestOption
	if s.config.APIKey != "" {
		opts = append(opts, option.WithAPIKey(s.config.APIKey))
	}
	if s.config.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(s.config.BaseURL))
	}
	log.Info().Str("model", model).Msg("Using Anthropic model")
	return &anthropicLLM{client: anthropic.NewClient(opts...), model: model}, nil
}

// anthropicLLM is Claude as the agent SDK's interfaces.LLM.
type anthropicLLM struct {
	client anthropic.Client
	model  string
}

func (c *anthropicLLM) Name() string            { return "anthropic" }
func (c *anthropicLLM) SupportsStreaming() bool { return false }

func (c *anthropicLLM) Generate(ctx context.Context, prompt string, options ...interfaces.GenerateOption) (string, error) {
	r, err := c.GenerateWithToolsDetailed(ctx, prompt, nil, options...)
	if err != nil {
		return "", err
	}
	return r.Content, nil
}

func (c *anthropicLLM) GenerateDetailed(ctx context.Context, prompt string, options ...interfaces.GenerateOption) (*interfaces.LLMResponse, error) {
	return c.GenerateWithToolsDetailed(ctx, prompt, nil, options...)
}

func (c *anthropicLLM) GenerateWithTools(ctx context.Context, prompt string, tools []interfaces.Tool, options ...interfaces.GenerateOption) (string, error) {
	r, err := c.GenerateWithToolsDetailed(ctx, prompt, tools, options...)
	if err != nil {
		return "", err
	}
	return r.Content, nil
}

// GenerateWithToolsDetailed runs the tool loop: the model answers or asks
// for tools, which run and go back to it, at most MaxIterations rounds (as
// the agent SDK counts them); past that it is asked for its answer with
// the tools set aside. The usage is every request's together.
func (c *anthropicLLM) GenerateWithToolsDetailed(ctx context.Context, prompt string, tools []interfaces.Tool, options ...interfaces.GenerateOption) (*interfaces.LLMResponse, error) {
	opts := &interfaces.GenerateOptions{}
	for _, o := range options {
		o(opts)
	}
	maxRounds := opts.MaxIterations
	if maxRounds <= 0 {
		maxRounds = 2
	}
	byName := map[string]interfaces.Tool{}
	var params []anthropic.BetaToolUnionParam
	for _, t := range tools {
		byName[t.Name()] = t
		tp := anthropicTool(t)
		params = append(params, anthropic.BetaToolUnionParam{OfTool: &tp})
	}
	req := anthropic.BetaMessageNewParams{
		Model:     c.model,
		MaxTokens: anthropicMaxTokens,
		Tools:     params,
		// Explaining a position well takes care: thinking (adaptive, the
		// default) at high effort.
		OutputConfig: anthropic.BetaOutputConfigParam{Effort: anthropic.BetaOutputConfigEffortHigh},
		// The conversation so far is cached as it grows, round to round.
		CacheControl: anthropic.NewBetaCacheControlEphemeralParam(),
	}
	if opts.SystemMessage != "" {
		req.System = []anthropic.BetaTextBlockParam{{Text: opts.SystemMessage, CacheControl: anthropic.NewBetaCacheControlEphemeralParam()}}
	}
	if anthropicFallbackModels[c.model] {
		// A request a safety classifier declines is answered by another
		// model, in the same call.
		req.Betas = []anthropic.AnthropicBeta{anthropic.AnthropicBetaServerSideFallback2026_07_01}
		req.Fallbacks = anthropic.BetaFallbacksParamOfDefault()
	}
	req.Messages = []anthropic.BetaMessageParam{anthropic.NewBetaUserMessage(anthropic.NewBetaTextBlock(prompt))}

	out := &interfaces.LLMResponse{Model: c.model, Usage: &interfaces.TokenUsage{}}
	for round := 0; ; round++ {
		last := round >= maxRounds
		if last && len(tools) > 0 {
			req.ToolChoice = anthropic.BetaToolChoiceUnionParam{OfNone: &anthropic.BetaToolChoiceNoneParam{}}
		}
		resp, err := c.client.Beta.Messages.New(ctx, req)
		if err != nil {
			return nil, err
		}
		addUsage(out.Usage, resp.Usage)
		out.Model = string(resp.Model)
		out.StopReason = string(resp.StopReason)
		if resp.StopReason == anthropic.BetaStopReasonRefusal {
			return nil, fmt.Errorf("Claude declined to explain this position (%s)", refusalCategory(resp.StopDetails))
		}
		req.Messages = append(req.Messages, resp.ToParam())

		var text []string
		var results []anthropic.BetaContentBlockParamUnion
		for _, block := range resp.Content {
			switch b := block.AsAny().(type) {
			case anthropic.BetaTextBlock:
				text = append(text, b.Text)
			case anthropic.BetaToolUseBlock:
				results = append(results, runTool(ctx, byName, b))
			}
		}
		if resp.StopReason != anthropic.BetaStopReasonToolUse || len(results) == 0 || last {
			out.Content = strings.TrimSpace(strings.Join(text, "\n\n"))
			if out.Content == "" {
				return nil, fmt.Errorf("Claude gave no explanation (it stopped: %s)", resp.StopReason)
			}
			return out, nil
		}
		if round+1 >= maxRounds {
			// The next request is the last: no more tools.
			results = append(results, anthropic.NewBetaTextBlock("That was the last of the tool calls: write your explanation now from what you have."))
		}
		req.Messages = append(req.Messages, anthropic.NewBetaUserMessage(results...))
	}
}

// runTool runs one of the model's tool calls, its result (or why it
// failed) going back to the model.
func runTool(ctx context.Context, byName map[string]interfaces.Tool, b anthropic.BetaToolUseBlock) anthropic.BetaContentBlockParamUnion {
	t, ok := byName[b.Name]
	if !ok {
		return anthropic.NewBetaToolResultBlock(b.ID, "There is no tool named "+b.Name, true)
	}
	res, err := t.Execute(ctx, b.JSON.Input.Raw())
	if err != nil {
		return anthropic.NewBetaToolResultBlock(b.ID, err.Error(), true)
	}
	return anthropic.NewBetaToolResultBlock(b.ID, res, false)
}

// anthropicTool is an agent SDK tool as the Messages API declares one: its
// parameters as a JSON schema.
func anthropicTool(t interfaces.Tool) anthropic.BetaToolParam {
	props := map[string]any{}
	var required []string
	for name, p := range t.Parameters() {
		props[name] = parameterSchema(p)
		if p.Required {
			required = append(required, name)
		}
	}
	return anthropic.BetaToolParam{
		Name:        t.Name(),
		Description: anthropic.String(t.Description()),
		InputSchema: anthropic.BetaToolInputSchemaParam{Properties: props, Required: required},
	}
}

func parameterSchema(p interfaces.ParameterSpec) map[string]any {
	s := map[string]any{"type": p.Type}
	if p.Description != "" {
		s["description"] = p.Description
	}
	if len(p.Enum) > 0 {
		s["enum"] = p.Enum
	}
	if p.Items != nil {
		s["items"] = parameterSchema(*p.Items)
	}
	if p.Default != nil {
		s["default"] = p.Default
	}
	return s
}

// addUsage adds a request's tokens to the total. Every input token counts,
// those read from or written to the cache too, so the cost reckoned from
// them at the list price is an upper bound.
func addUsage(u *interfaces.TokenUsage, r anthropic.BetaUsage) {
	in := int(r.InputTokens + r.CacheCreationInputTokens + r.CacheReadInputTokens)
	u.InputTokens += in
	u.OutputTokens += int(r.OutputTokens)
	u.TotalTokens += in + int(r.OutputTokens)
	u.CacheCreationInputTokens += int(r.CacheCreationInputTokens)
	u.CacheReadInputTokens += int(r.CacheReadInputTokens)
}

func refusalCategory(d anthropic.BetaRefusalStopDetails) string {
	if d.Category == "" {
		return "no reason given"
	}
	return string(d.Category)
}
