package explainer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/rs/zerolog/log"
)

// ExportedPrompt is the prompt for an explanation that some other program
// will ask a model for (`explain -prompt-out`): the scoresheet skill runs it
// through `claude -p`. That model has no tools to call, so the answers the
// tools would give are computed here and appended to the user message.
type ExportedPrompt struct {
	System string `json:"system"`
	User   string `json:"user"`
	// BestPlay and Comparison say what the explanation is about.
	BestPlay   string   `json:"best_play"`
	Comparison string   `json:"comparison,omitempty"`
	Concepts   []string `json:"concepts"`
	// Lookups counts the tool answers appended to the user message.
	Lookups int `json:"lookups"`
}

// ExportPrompt builds the prompt Explain would send, without sending it.
//
// The tools are lookups over facts this program already has, so instead of
// letting a model call them, it calls each one itself on every play and
// leave the prompt shows - each candidate play, each candidate's leave, each
// follow-up play in the tables - and appends what came back. The answers are
// the tools' own output, word for word. What is lost is only a lookup of a
// play or leave that appears nowhere in the prompt, and the system message's
// lookups section says that such a figure is not available.
func (s *Service) ExportPrompt(ctx context.Context, in *ExplainInput) (*ExportedPrompt, error) {
	if in == nil || in.Game == nil || in.Simmer == nil || in.SimStats == nil {
		return nil, errors.New("explain needs a game, a simmer and sim stats")
	}
	s.analyzer.SetGame(in.Game)
	s.analyzer.SetLeaveValue(in.LeaveValue)
	s.refreshConfig(in.Provider, in.Model)

	facts, err := s.analyzer.BuildFacts(in.Simmer, in.SimStats, in.Compare, in.Inference)
	if err != nil {
		return nil, fmt.Errorf("failed to analyze position: %w", err)
	}
	prompt, err := buildPrompt(facts, s.config.UseQuirky, toolsOfflineMD)
	if err != nil {
		return nil, fmt.Errorf("failed to build prompt: %w", err)
	}
	lookups, n := s.lookups(ctx, facts, prompt.User)
	prompt.User += "\n" + lookups

	s.last = &Exchange{
		Prompt:     prompt,
		Response:   "(exported with -prompt-out: no model was called)",
		BestPlay:   facts.Best.Play,
		Comparison: comparisonLabel(facts),
	}
	return &ExportedPrompt{
		System:     prompt.System,
		User:       prompt.User,
		BestPlay:   facts.Best.Play,
		Comparison: comparisonLabel(facts),
		Concepts:   prompt.Concepts,
		Lookups:    n,
	}, nil
}

// lookups runs the tools on everything the prompt shows and renders the
// answers. shown is the user message so far: a follow-up play the tables
// leave out is not one the model would know to ask about.
func (s *Service) lookups(ctx context.Context, f *PositionFacts, shown string) (string, int) {
	var plays, leaves, followups []string
	add := func(list *[]string, v string) {
		v = strings.TrimSpace(v)
		if v == "" {
			return
		}
		for _, have := range *list {
			if have == v {
				return
			}
		}
		*list = append(*list, v)
	}
	for _, c := range f.Candidates {
		add(&plays, c.Play)
		add(&leaves, c.Leave)
	}
	if f.Comparison != nil && f.Comparison.Rival != nil {
		add(&plays, f.Comparison.Rival.Play)
		add(&leaves, f.Comparison.Rival.Leave)
	}
	for _, fam := range f.Followups {
		if strings.Contains(shown, fam.Play) {
			add(&followups, fam.Play)
		}
	}

	var ss strings.Builder
	n := 0
	ss.WriteString("## Lookups\n\nWhat each lookup returns, for every play and leave in the tables above.\n")
	section := func(tool, title, param string, args []string) {
		var t interface {
			Execute(context.Context, string) (string, error)
		}
		for _, have := range s.tools {
			if have.Name() == tool {
				t = have
			}
		}
		if t == nil || len(args) == 0 {
			return
		}
		fmt.Fprintf(&ss, "\n### %s\n", title)
		for _, a := range args {
			in, _ := json.Marshal(map[string]string{param: a})
			out, err := t.Execute(ctx, string(in))
			if err != nil {
				// An exchange or a pass has no metadata: leave it out rather
				// than hand the model an error it can do nothing with.
				log.Debug().Err(err).Str("tool", tool).Str("arg", a).Msg("lookup skipped")
				continue
			}
			fmt.Fprintf(&ss, "- `%s`: %s\n", a, strings.TrimSpace(out))
			n++
		}
	}
	section("get_our_play_metadata", "Candidate plays: tiles used and leave balance", "play_string", plays)
	section("evaluate_leave", "Leave values (+2 to +3 is decent, +8 or more is really strong)", "leave", leaves)
	section("get_our_future_play_metadata", "Our follow-up plays", "play_string", followups)
	return ss.String(), n
}
