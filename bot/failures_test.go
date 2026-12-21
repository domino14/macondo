package bot

import (
	"strings"
	"testing"
	"time"

	"github.com/nats-io/nats.go"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// An error is answered to the game that asked, so the bot doesn't spend its
// retries on an answer nobody gets while other games wait.
func TestErrorsCarryTheRequestsIDs(t *testing.T) {
	b := &Bot{config: config.DefaultConfig()}
	for _, c := range []struct {
		name string
		hist *pb.GameHistory
	}{
		{"no such lexicon", &pb.GameHistory{Uid: "abc", Lexicon: "NOSUCH", LetterDistribution: "nosuch"}},
		{"no such board", &pb.GameHistory{Uid: "abc", Lexicon: "NWL23", BoardLayout: "nosuch"}},
	} {
		data, err := proto.Marshal(&pb.BotRequest{GameHistory: c.hist, RequestId: "4"})
		if err != nil {
			t.Fatal(err)
		}
		resp := b.handle(data)
		if resp.GetError() == "" || resp.GameId != "abc" || resp.RequestId != "4" {
			t.Errorf("%s: %v", c.name, resp)
		}
	}
}

// The bot's own refusals carry them too.
func TestRefusalsCarryTheGameID(t *testing.T) {
	cfg := config.DefaultConfig()
	if cfg.GetString(config.ConfigDataPath) == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	req := &pb.BotRequest{}
	if err := proto.Unmarshal(botRequest(t, cfg, pb.BotRequest_HASTY_BOT), req); err != nil {
		t.Fatal(err)
	}
	req.GameHistory.Uid = "abc"
	data, err := proto.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	b := &Bot{config: cfg}
	if resp := b.handle(data); resp.GetError() == "" || resp.GameId != "abc" {
		t.Fatalf("got %v", resp)
	}
}

// A request that names no game is dropped: there is nobody to answer, and
// no connection is touched (it is nil here).
func TestRequestsWithoutAGameAreDropped(t *testing.T) {
	b := &Bot{config: config.DefaultConfig()}
	for _, data := range [][]byte{nil, []byte("not a request")} {
		b.handleMsg(nil, &nats.Msg{Data: data})
	}
}

// The check before the bot takes requests: a bot that can move passes, one
// with no engine, or a program that isn't one, doesn't.
func TestStartCheck(t *testing.T) {
	b, cfg := engineBot(t)
	if err := b.checkWithin(startCheckLimit); err != nil {
		t.Fatal(err)
	}
	if err := (&Bot{config: cfg}).checkWithin(startCheckLimit); err == nil || !strings.Contains(err.Error(), "no Zig engine") {
		t.Errorf("no engine: %v", err)
	}
	bad := &staticEngine{path: "/nonexistent/macondo-zig", cfg: cfg}
	if err := (&Bot{config: cfg, engine: bad}).checkWithin(startCheckLimit); err == nil {
		t.Error("an engine that isn't there passed")
	}
	if err := b.checkWithin(time.Nanosecond); err == nil {
		t.Error("a check past its limit passed")
	}
}
