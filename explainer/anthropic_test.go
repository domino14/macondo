package explainer

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/Ingenimax/agent-sdk-go/pkg/interfaces"
	"github.com/matryer/is"
)

// echoTool answers with the play it was asked about.
type echoTool struct{ got string }

func (t *echoTool) Name() string        { return "get_play" }
func (t *echoTool) Description() string { return "a play's facts" }
func (t *echoTool) Parameters() map[string]interfaces.ParameterSpec {
	return map[string]interfaces.ParameterSpec{"play_string": {Type: "string", Description: "the play", Required: true}}
}
func (t *echoTool) Run(ctx context.Context, in string) (string, error) { return t.Execute(ctx, in) }
func (t *echoTool) Execute(_ context.Context, args string) (string, error) {
	t.got = args
	return "8H QI scores 33", nil
}

// fakeMessages answers the Messages API with replies in turn, and keeps
// the requests.
func fakeMessages(t *testing.T, replies ...string) (*httptest.Server, *[]map[string]any) {
	var mu sync.Mutex
	var reqs []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var m map[string]any
		if err := json.Unmarshal(body, &m); err != nil {
			t.Errorf("request body: %v", err)
		}
		m["_beta"] = r.Header.Get("anthropic-beta")
		mu.Lock()
		reqs = append(reqs, m)
		n := len(reqs)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, replies[min(n, len(replies))-1])
	}))
	t.Cleanup(srv.Close)
	return srv, &reqs
}

const toolUseReply = `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5",
 "content":[{"type":"thinking","thinking":"","signature":"sig"},
  {"type":"tool_use","id":"toolu_1","name":"get_play","input":{"play_string":"8H QI"}}],
 "stop_reason":"tool_use","usage":{"input_tokens":100,"output_tokens":20,"cache_creation_input_tokens":1000,"cache_read_input_tokens":0}}`

const textReply = `{"id":"msg_2","type":"message","role":"assistant","model":"claude-opus-5-5",
 "content":[{"type":"text","text":"QI is best: it scores 33."}],
 "stop_reason":"end_turn","usage":{"input_tokens":50,"output_tokens":30,"cache_creation_input_tokens":0,"cache_read_input_tokens":1100}}`

// A tool round, then the explanation: the requests Claude takes (no
// temperature, effort high, the system prompt cached, server-side
// fallbacks for Opus), the tool run with the model's input, its result
// sent back after the model's own turn, and the tokens of both requests.
func TestAnthropicToolLoop(t *testing.T) {
	is := is.New(t)
	srv, reqs := fakeMessages(t, toolUseReply, textReply)
	s := &Service{config: &Config{Provider: "anthropic", APIKey: "test-key", Model: "claude-opus-5-5", BaseURL: srv.URL}}
	llm, err := s.createAnthropicClient()
	is.NoErr(err)
	tool := &echoTool{}
	resp, err := llm.GenerateWithToolsDetailed(context.Background(), "Explain 8H QI.", []interfaces.Tool{tool},
		interfaces.WithSystemMessage("You explain crossword game positions."), interfaces.WithMaxIterations(7))
	is.NoErr(err)
	is.Equal(resp.Content, "QI is best: it scores 33.")
	is.Equal(tool.got, `{"play_string":"8H QI"}`)
	is.Equal(resp.Usage.InputTokens, 100+1000+50+1100)
	is.Equal(resp.Usage.OutputTokens, 50)
	is.Equal(resp.Usage.CacheReadInputTokens, 1100)

	is.Equal(len(*reqs), 2)
	first := (*reqs)[0]
	_, hasTemp := first["temperature"]
	is.True(!hasTemp)
	is.Equal(first["model"], "claude-opus-5-5")
	is.Equal(first["output_config"].(map[string]any)["effort"], "high")
	is.Equal(first["fallbacks"], "default")
	is.True(strings.Contains(first["_beta"].(string), "server-side-fallback-2026-07-01"))
	sys := first["system"].([]any)[0].(map[string]any)
	is.Equal(sys["text"], "You explain crossword game positions.")
	is.True(sys["cache_control"] != nil)
	tl := first["tools"].([]any)[0].(map[string]any)
	is.Equal(tl["name"], "get_play")
	schema := tl["input_schema"].(map[string]any)
	is.Equal(schema["required"], []any{"play_string"})

	// The second request: the prompt, the model's turn (thinking kept),
	// and the tool's result.
	msgs := (*reqs)[1]["messages"].([]any)
	is.Equal(len(msgs), 3)
	asst := msgs[1].(map[string]any)["content"].([]any)
	is.Equal(asst[0].(map[string]any)["type"], "thinking")
	res := msgs[2].(map[string]any)["content"].([]any)[0].(map[string]any)
	is.Equal(res["type"], "tool_result")
	is.Equal(res["tool_use_id"], "toolu_1")
}

// Claude Haiku has no server-side fallbacks: none are asked for. A
// refusal is an error that says so.
func TestAnthropicHaikuAndRefusal(t *testing.T) {
	is := is.New(t)
	refusal := `{"id":"msg_3","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[],
	 "stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber","explanation":""},
	 "usage":{"input_tokens":10,"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0}}`
	srv, reqs := fakeMessages(t, refusal)
	s := &Service{config: &Config{Provider: "anthropic", APIKey: "test-key", Model: "claude-haiku-5-5", BaseURL: srv.URL}}
	llm, err := s.createAnthropicClient()
	is.NoErr(err)
	_, err = llm.GenerateWithToolsDetailed(context.Background(), "Explain.", nil)
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "declined"))
	_, hasFallbacks := (*reqs)[0]["fallbacks"]
	is.True(!hasFallbacks)
	is.Equal((*reqs)[0]["_beta"], "")
}

// Past the rounds allowed, the model is asked for its answer with the
// tools set aside.
func TestAnthropicRoundLimit(t *testing.T) {
	is := is.New(t)
	srv, reqs := fakeMessages(t, toolUseReply, textReply)
	s := &Service{config: &Config{Provider: "anthropic", APIKey: "k", Model: "claude-sonnet-5-5", BaseURL: srv.URL}}
	llm, _ := s.createAnthropicClient()
	resp, err := llm.GenerateWithToolsDetailed(context.Background(), "Explain.", []interfaces.Tool{&echoTool{}}, interfaces.WithMaxIterations(1))
	is.NoErr(err)
	is.Equal(resp.Content, "QI is best: it scores 33.")
	second := (*reqs)[1]
	is.Equal(second["tool_choice"].(map[string]any)["type"], "none")
	msgs := second["messages"].([]any)
	last := msgs[len(msgs)-1].(map[string]any)["content"].([]any)
	is.Equal(last[len(last)-1].(map[string]any)["type"], "text")
}
