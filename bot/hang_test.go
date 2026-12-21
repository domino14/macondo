//go:build !windows

package bot

import (
	"syscall"
	"testing"
	"time"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// An engine that stops answering is killed, and the move comes from a new
// one. How long the bot waits for it leaves a shutdown its time to drain.
func TestHungEngineIsReplaced(t *testing.T) {
	if longest := max(staticSyncTimeout, staticEngineLimit+2*staticStopGrace); longest > 15*time.Second {
		t.Errorf("a hung engine is given %v", longest)
	}
	b, cfg := engineBot(t)
	data := botRequest(t, cfg, pb.BotRequest_HASTY_BOT)
	if resp := b.handle(data); resp.GetMove() == nil {
		t.Fatal(resp)
	}
	hung := b.engine.eng
	if hung.StopGrace != staticStopGrace || hung.SyncTimeout != staticSyncTimeout {
		t.Errorf("the engine's grace is %v, its sync timeout %v", hung.StopGrace, hung.SyncTimeout)
	}
	hung.SyncTimeout = 500 * time.Millisecond
	if err := syscall.Kill(hung.Pid(), syscall.SIGSTOP); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	resp := b.handle(data)
	if resp.GetMove() == nil {
		t.Fatal(resp)
	}
	if b.engine.eng == hung {
		t.Error("the hung engine is still in use")
	}
	if took := time.Since(start); took > 4*time.Second {
		t.Errorf("took %v", took)
	}
	if err := syscall.Kill(hung.Pid(), 0); err != syscall.ESRCH {
		t.Errorf("the hung engine is still there: %v", err)
	}
}
