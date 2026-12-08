package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/bot/lambdaevent"
	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

func TestHandleRequest(t *testing.T) {
	t.Skip()
	is := is.New(t)
	evt := lambdaevent.LambdaEvent{
		CGP:     "15/15/15/15/10N4/10O4/10S4/5INEPTER3/10L4/10I4/10T4/10E4/15/15/15 ?AAGSTZ/ 70/82 0 lex CSW21; ld english; tmr 824793/1000;",
		GameID:  "foo",
		BotType: int(pb.BotRequest_SIMMING_BOT),
	}
	dc := config.DefaultConfig()
	cfg = dc
	ctx := context.Background()
	ret, err := HandleRequest(ctx, evt)
	is.NoErr(err)
	is.Equal(ret, " 6A .DEA")
}

// TestTurnLimit: the bot's time for a turn, cut so that the search, its
// stop and a fallback move all end before the Lambda's deadline.
func TestTurnLimit(t *testing.T) {
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
	for _, c := range []struct {
		name        string
		want        time.Duration
		left        time.Duration
		hasDeadline bool
		limit       time.Duration
	}{
		{"no deadline: the clock's share", 180 * time.Second, 0, false, 180 * time.Second},
		{"a 240 s Lambda leaves the full 180", 180 * time.Second, 240 * time.Second, true, 180 * time.Second},
		{"a 180 s Lambda cuts it", 180 * time.Second, 180 * time.Second, true, 180*time.Second - lambdaReserve},
		{"time already spent counts", 60 * time.Second, 70 * time.Second, true, 70*time.Second - lambdaReserve},
		{"a short clock's share stands", 10 * time.Second, 240 * time.Second, true, 10 * time.Second},
		{"past the reserve: nothing", 60 * time.Second, 10 * time.Second, true, 0},
	} {
		got := turnLimit(c.want, now.Add(c.left), c.hasDeadline, now)
		if got != c.limit {
			t.Errorf("%s: got %v, want %v", c.name, got, c.limit)
		}
	}
}

// TestDecisionsDoc: zigcore/DECISIONS.md states the Lambda's time budget
// as it is.
func TestDecisionsDoc(t *testing.T) {
	doc, err := os.ReadFile(filepath.Join("..", "..", "zigcore", "DECISIONS.md"))
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range []string{
		fmt.Sprintf("| `HardTimeLimit` | %d |", HardTimeLimit),
		fmt.Sprintf("| `lambdaReserve` | %v |", lambdaReserve),
		fmt.Sprintf("| `zigStopGrace` | %v |", zigStopGrace),
	} {
		if !strings.Contains(string(doc), row) {
			t.Errorf("DECISIONS.md has no row %q: update it with the constant", row)
		}
	}
}
