package bot

import (
	"errors"
	"fmt"
	"time"

	"google.golang.org/protobuf/proto"

	mcfg "github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// startCheckLimit bounds the check before the bot takes requests. ECS
// counts a new task as healthy, and stops the one it replaces, once it has
// run for 40s: a bot that can't play has to have exited by then.
const startCheckLimit = 30 * time.Second

// check has the bot make a move as a request would: a first move in the
// default lexicon. It fails if the engine or its data files are missing or
// don't work.
func (b *Bot) check() error {
	rules, err := game.NewBasicGameRules(b.config, b.config.GetString(mcfg.ConfigDefaultLexicon),
		b.config.GetString(mcfg.ConfigDefaultBoardLayout),
		b.config.GetString(mcfg.ConfigDefaultLetterDistribution), game.VarClassic)
	if err != nil {
		return err
	}
	g, err := game.NewGame(rules, []*pb.PlayerInfo{
		{Nickname: "opponent", RealName: "Arthur Dent"},
		{Nickname: "self", RealName: "Macondo Bot"},
	})
	if err != nil {
		return err
	}
	g.StartGame()
	hist := g.History()
	hist.LastKnownRacks = []string{"", ""}
	hist.LastKnownRacks[g.PlayerOnTurn()] = g.RackLettersFor(g.PlayerOnTurn())
	data, err := proto.Marshal(&pb.BotRequest{GameHistory: hist, BotType: pb.BotRequest_HASTY_BOT})
	if err != nil {
		return err
	}
	resp := b.handle(data)
	if msg := resp.GetError(); msg != "" {
		return errors.New(msg)
	}
	if resp.GetMove() == nil {
		return errors.New("no move in the answer")
	}
	return nil
}

// checkWithin is check, or an error if it takes longer than limit. The bot
// is then no longer to be used: the check may still be running.
func (b *Bot) checkWithin(limit time.Duration) error {
	done := make(chan error, 1)
	go func() { done <- b.check() }()
	select {
	case err := <-done:
		return err
	case <-time.After(limit):
		return fmt.Errorf("no move after %v", limit)
	}
}
