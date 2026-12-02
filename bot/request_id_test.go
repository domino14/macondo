package bot

import (
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The response carries the request's ID, so the sender can drop an answer
// to a request it no longer cares about.
func TestHandleEchoesRequestID(t *testing.T) {
	cfg := config.DefaultConfig()
	hist, err := gcgio.ParseGCG(cfg, "../gcgio/testdata/guy_vs_bot_almost_complete.gcg")
	if err != nil {
		t.Fatal(err)
	}
	data, err := proto.Marshal(&pb.BotRequest{GameHistory: hist, RequestId: "17"})
	if err != nil {
		t.Fatal(err)
	}
	b := &Bot{config: cfg, goReference: true}
	resp := b.handle(data)
	if resp.GetError() != "" {
		t.Fatal(resp.GetError())
	}
	if resp.GetMove() == nil {
		t.Fatal("no move in response")
	}
	if resp.RequestId != "17" {
		t.Errorf("request_id = %q, want 17", resp.RequestId)
	}
}

// botRequest is a request for the bot's move in a game near its end.
func botRequest(t *testing.T, cfg *config.Config, bt pb.BotRequest_BotCode) []byte {
	t.Helper()
	hist, err := gcgio.ParseGCG(cfg, "../gcgio/testdata/guy_vs_bot_almost_complete.gcg")
	if err != nil {
		t.Fatal(err)
	}
	data, err := proto.Marshal(&pb.BotRequest{GameHistory: hist, BotType: bt})
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// No engine: an error, not a move from Go.
func TestHandleWithoutAnEngine(t *testing.T) {
	cfg := config.DefaultConfig()
	b := &Bot{config: cfg}
	resp := b.handle(botRequest(t, cfg, pb.BotRequest_HASTY_BOT))
	if resp.GetMove() != nil || !strings.Contains(resp.GetError(), "no Zig engine") {
		t.Fatalf("got %v", resp)
	}
}

// A bot type the engine doesn't play is refused; an engine that died is
// replaced, and the move comes from the new one.
func TestHandleBotTypesAndADeadEngine(t *testing.T) {
	cfg := config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	cfg.Set(config.ConfigZigEngine, zigEnginePath(t))
	b := &Bot{config: cfg, engine: newStaticEngine(cfg)}
	defer func() {
		if e := b.engine.eng; e != nil {
			e.Close()
		}
	}()
	resp := b.handle(botRequest(t, cfg, pb.BotRequest_NO_LEAVE_BOT))
	if resp.GetMove() != nil || resp.GetError() == "" {
		t.Fatalf("NO_LEAVE_BOT: %v", resp)
	}
	if err := b.engine.start(); err != nil {
		t.Fatal(err)
	}
	dead := b.engine.eng
	dead.Close()
	resp = b.handle(botRequest(t, cfg, pb.BotRequest_HASTY_BOT))
	if resp.GetMove() == nil || b.engine.eng == nil || b.engine.eng == dead {
		t.Fatalf("after a dead engine: %v", resp)
	}
}
