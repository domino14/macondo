package explainer

import (
	"context"
	"strings"
	"testing"

	"github.com/domino14/macondo/config"
	"github.com/matryer/is"
)

// An exported prompt goes to a model with no tools, so it carries the tools'
// answers instead, and its system message says where they are rather than
// telling the model to call anything.
func TestExportPromptFillsInTheLookups(t *testing.T) {
	is := is.New(t)

	an, simmer, simStats := cannedExample(t, "12K QU(ID)", "12K QA(ID)", "O11 PED")
	svc := NewService(config.DefaultConfig())
	all := simmer.CandidateStats()
	worst := all[len(all)-1]
	p, err := svc.ExportPrompt(context.Background(), &ExplainInput{
		Game:       an.game,
		Simmer:     simmer,
		SimStats:   simStats,
		Compare:    &ComparisonRequest{Move: worst.Move, FromHistory: true},
		LeaveValue: an.leaveValue,
	})
	is.NoErr(err)
	is.Equal(p.Comparison, worst.Play)
	is.True(p.BestPlay != "")

	// The system message: the lookups section, not the tools one.
	is.True(strings.Contains(p.System, "## Lookups"))
	is.True(!strings.Contains(p.System, "## Tools"))
	is.True(!strings.Contains(p.System, "{tools}"))
	is.True(!strings.Contains(p.System, "Call at least one"))

	// The user message: each candidate's metadata and leave value, exactly as
	// the tools return them.
	_, lookups, found := strings.Cut(p.User, "\n## Lookups\n")
	is.True(found)
	is.True(p.Lookups > 0)
	is.Equal(strings.Count(lookups, "\n- `"), p.Lookups)
	for _, c := range all {
		if strings.Contains(p.User[:len(p.User)-len(lookups)], c.Play) {
			is.True(strings.Contains(lookups, "- `"+c.Play+"`: {"))
		}
	}
	tool := NewGetOurPlayMetadataTool(svc.analyzer)
	want, err := tool.Execute(context.Background(), `{"play_string": "`+worst.Play+`"}`)
	is.NoErr(err)
	is.True(strings.Contains(lookups, "- `"+worst.Play+"`: "+want))

	// Nothing was sent, and reading the prompt back says so.
	is.True(strings.Contains(svc.LastExchange().Response, "no model was called"))
}

// The live prompt is unchanged: it still tells the model to call the tools.
func TestLivePromptStillHasTheTools(t *testing.T) {
	is := is.New(t)
	t.Setenv("MACONDO_NO_LLM", "1")
	an, simmer, simStats := cannedExample(t, "12K QU(ID)", "12K QA(ID)", "O11 PED")
	svc := NewService(config.DefaultConfig())
	r, err := svc.Explain(context.Background(), &ExplainInput{
		Game: an.game, Simmer: simmer, SimStats: simStats, LeaveValue: an.leaveValue,
	})
	is.NoErr(err)
	is.True(strings.Contains(r.Prompt.System, "## Tools"))
	is.True(strings.Contains(r.Prompt.System, "Call at least one"))
	is.True(!strings.Contains(r.Prompt.System, "## Lookups"))
	is.True(!strings.Contains(r.Prompt.User, "## Lookups"))
}
