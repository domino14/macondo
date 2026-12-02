package bot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/avast/retry-go/v4"
	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/lambda"
	"github.com/aws/aws-sdk-go-v2/service/lambda/types"
	"github.com/nats-io/nats.go"
	"github.com/rs/zerolog/log"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/board"
	mcfg "github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/turnplayer"
)

type LambdaEvent struct {
	CGP          string `json:"cgp"`
	BotType      int    `json:"botType"`
	ReplyChannel string `json:"replyChannel"`
	GameID       string `json:"gameId"`
	// RequestID is BotRequest.request_id, for the lambda to echo.
	RequestID string `json:"requestId,omitempty"`
}

var (
	ErrNeedSimmingBot = errors.New("need simming bot")
)

const (
	StarPlayThreshold = 10.0 // equity
)

func debugWriteln(msg string) {
	io.WriteString(os.Stderr, msg)
	io.WriteString(os.Stderr, "\n")
}

type Bot struct {
	config  *mcfg.Config
	options *turnplayer.GameOptions

	game         *bot.BotTurnPlayer
	awscfg       aws.Config
	lambdaClient *lambda.Client
	// engine plays the static bots and evaluates moves.
	engine *staticEngine
	// goReference answers in Go instead, with no engine: the cross-checks'
	// reference, until the Go searches go (zigcore/PLAN.md step 18).
	goReference bool
}

// errNoEngine: the bot server plays through the Zig engine, and has none.
var errNoEngine = errors.New("the bot server has no Zig engine (MACONDO_ZIG_ENGINE, or macondo-zig beside it)")

func NewBot(cfg *mcfg.Config, options *turnplayer.GameOptions) *Bot {
	bot := &Bot{}
	bot.config = cfg
	bot.options = options
	bot.game = nil
	bot.engine = newStaticEngine(cfg)

	ctx := context.Background()
	var err error
	bot.awscfg, err = config.LoadDefaultConfig(ctx)
	if err != nil {
		log.Err(err).Msg("loading-aws-default-cfg")
	} else {
		bot.lambdaClient = lambda.NewFromConfig(bot.awscfg)
	}

	return bot
}

func (b *Bot) newGame() error {
	players := []*pb.PlayerInfo{
		{Nickname: "self", RealName: "Macondo Bot"},
		{Nickname: "opponent", RealName: "Arthur Dent"},
	}

	conf := &bot.BotConfig{Config: *b.config}
	game, err := bot.NewBotTurnPlayer(conf, b.options, players, pb.BotRequest_HASTY_BOT)
	if err != nil {
		return err
	}
	b.game = game
	return nil
}

func errorResponse(message string, err error) *pb.BotResponse {
	msg := message
	if err != nil {
		msg = fmt.Sprintf("%s: %s", msg, err.Error())
	}
	return &pb.BotResponse{
		Response: &pb.BotResponse_Error{Error: msg},
	}
}

func (bot *Bot) Deserialize(data []byte) (*game.Game, *pb.BotRequest, error) {
	req := &pb.BotRequest{}
	err := proto.Unmarshal(data, req)
	if err != nil {
		return nil, nil, err
	}
	history := req.GameHistory
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(bot.config, history.Lexicon, boardLayout, ldName, game.CrossScoreAndSet, variant)
	if err != nil {
		return nil, nil, err
	}
	nturns := len(history.Events)
	ng, err := game.NewFromHistory(history, rules, 0)
	if err != nil {
		return nil, nil, err
	}
	ng.PlayToTurn(nturns)
	// debugWriteln(ng.ToDisplayText())
	return ng, req, nil
}

func evalSingleMove(g *bot.BotTurnPlayer, evtIdx int) *pb.SingleEvaluation {
	evts := g.History().Events
	playedEvt := evts[evtIdx]

	g.PlayToTurn(evtIdx)
	moves := g.GenerateMoves(100000)
	// find the played move in the list of moves
	topEquity := moves[0].Equity()
	topIsBingo := moves[0].TilesPlayed() == game.RackTileLimit && moves[0].Action() == move.MoveTypePlay
	topMoveWord := ""
	if moves[0].Action() == move.MoveTypePlay {
		if words, err := g.Board().FormedWords(moves[0]); err == nil && len(words) > 0 {
			topMoveWord = words[0].UserVisible(g.Alphabet())
		}
	}
	foundEquity := float64(0)
	playedBingo := false
	hasStarPlay := false
	if len(moves) > 1 && moves[1].Equity() < topEquity-StarPlayThreshold {
		hasStarPlay = true
	}
	missedStarPlay := false
	for idx, m := range moves {
		evt := g.EventFromMove(m)
		if evt.Type == pb.GameEvent_TILE_PLACEMENT_MOVE || evt.Type == pb.GameEvent_EXCHANGE {
			if evt.PlayedTiles == playedEvt.PlayedTiles &&
				evt.Exchanged == playedEvt.Exchanged &&
				evt.Score == playedEvt.Score {

				if idx > 0 && hasStarPlay {
					// A star play is a stand-alone play that is better than anything else.
					missedStarPlay = true
				}
				// Same move
				foundEquity = m.Equity()
				playedBingo = m.TilesPlayed() == game.RackTileLimit && m.Action() == move.MoveTypePlay
				break
			}
		}
	}
	// if we don't find the move it means the user played a phony. This is ok. In the
	// absence of a better metric, we can evaluate the phony as a 0.
	return &pb.SingleEvaluation{
		EquityLoss:       foundEquity - topEquity,
		TopIsBingo:       topIsBingo,
		TopMoveWord:      topMoveWord,
		MissedBingo:      topIsBingo && !playedBingo,
		PossibleStarPlay: hasStarPlay,
		MissedStarPlay:   missedStarPlay,
	}
}

func (bot *Bot) evaluationResponse(req *pb.EvaluationRequest) *pb.BotResponse {

	evts := bot.game.History().Events
	players := bot.game.History().Players
	evals := []*pb.SingleEvaluation{}

	for idx, evt := range evts {
		evtNickname := players[evt.PlayerIndex].Nickname
		userMatches := strings.EqualFold(evtNickname, req.User)
		if userMatches && (evt.Type == pb.GameEvent_TILE_PLACEMENT_MOVE || evt.Type == pb.GameEvent_EXCHANGE) {
			if bot.goReference {
				evals = append(evals, evalSingleMove(bot.game, idx))
				continue
			}
			if bot.engine == nil {
				return errorResponse(errNoEngine.Error(), nil)
			}
			eval, err := bot.engine.evaluate(bot.game.Game, idx)
			if err != nil {
				// Once more, on a fresh engine if it died.
				log.Err(err).Msg("bot-engine-evaluation-error; trying again")
				eval, err = bot.engine.evaluate(bot.game.Game, idx)
			}
			if err != nil {
				return errorResponse("Could not evaluate the game", err)
			}
			evals = append(evals, eval)
		}
	}
	evaluation := &pb.Evaluation{PlayEval: evals}
	log.Info().Interface("eval", evaluation).Msg("evaluation")

	return &pb.BotResponse{
		Response: nil,
		Eval:     evaluation,
	}
}

// bestMove returns the move the bot wants to play.
//
// bestMove is the move the bot plays: the engine's, tried once more on a
// fresh engine if it fails. A bot type the engine doesn't play is an error.
func (b *Bot) bestMove(botType pb.BotRequest_BotCode) (*move.Move, error) {
	if b.goReference {
		return b.game.GenerateMoves(1)[0], nil
	}
	if b.engine == nil {
		return nil, errNoEngine
	}
	m, ok, err := b.engine.move(b.game.Game, botType)
	if !ok {
		return nil, fmt.Errorf("bot type %v is not one the bot server plays", botType)
	}
	if err != nil {
		log.Err(err).Msg("bot-engine-error; trying again")
		m, _, err = b.engine.move(b.game.Game, botType)
	}
	return m, err
}

func (b *Bot) handle(data []byte) *pb.BotResponse {
	ng, req, err := b.Deserialize(data)
	if err != nil {
		return errorResponse("Could not parse request", err)
	}
	resp := b.respond(ng, req)
	resp.RequestId = req.RequestId
	return resp
}

func (b *Bot) respond(ng *game.Game, req *pb.BotRequest) *pb.BotResponse {
	evalReq := req.EvaluationRequest
	botType := req.BotType

	leavesFile := ""
	if ng.History().BoardLayout == board.SuperCrosswordGameLayout {
		leavesFile = "super-leaves.klv2"
	}

	conf := &bot.BotConfig{Config: *b.config, LeavesFile: leavesFile}
	g, err := bot.NewBotTurnPlayerFromGame(ng, conf, botType)
	if err != nil {
		return errorResponse("Could not create AI player", err)
	}
	b.game = g

	if evalReq != nil {
		// We are asking it to evaluate the last play in the position
		// that we passed in.
		// Generate all possible moves.
		return b.evaluationResponse(evalReq)
	}
	// See if we need to challenge the last move
	valid := true
	if g.LastEvent() != nil && g.LastEvent().Type == pb.GameEvent_TILE_PLACEMENT_MOVE {
		err = g.ValidateWords(g.Lexicon(), g.LastWordsFormed())
		valid = (err == nil)
	}

	var m *move.Move

	if !valid {
		m, _ = g.NewChallengeMove(g.PlayerOnTurn())
	} else if g.IsPlaying() {
		if g.Game.Playing() == pb.PlayState_WAITING_FOR_FINAL_PASS {
			m, _ = g.NewPassMove(g.PlayerOnTurn())
		} else {
			// Redirect to simming bot if needed.
			if botType == pb.BotRequest_SIMMING_BOT || botType == pb.BotRequest_SIMMING_INFER_BOT {
				return errorResponse(ErrNeedSimmingBot.Error(), nil)
			}

			m, err = b.bestMove(botType)
			if err != nil {
				return errorResponse("Could not generate a move", err)
			}
		}
	} else {
		m, _ = g.NewPassMove(g.PlayerOnTurn())
	}
	log.Info().Msgf("Generated move: %s", m.ShortDescription())
	evt := b.game.EventFromMove(m)
	return &pb.BotResponse{
		Response: &pb.BotResponse_Move{Move: evt},
		GameId:   g.Uid(),
	}
}

func (b *Bot) asyncLambdaCall(data []byte) {
	ng, req, err := b.Deserialize(data)
	if err != nil {
		return
	}
	cgp := ng.ToCGP(true)
	if req.MillisRemaining > 0 {
		// Opp MS remaining doesn't matter for now.
		cgp += fmt.Sprintf(" tmr %d/%d;", req.MillisRemaining, 1000)
	}
	lfn := b.config.GetString(mcfg.ConfigLambdaFunctionName)
	replyChannel := "bot.publish_event." + ng.Uid()
	ctx := context.Background()

	lambdaPayload := &LambdaEvent{
		CGP:          cgp,
		BotType:      int(req.BotType),
		ReplyChannel: replyChannel,
		GameID:       ng.Uid(),
		RequestID:    req.RequestId,
	}
	bts, err := json.Marshal(lambdaPayload)
	if err != nil {
		log.Err(err).Msg("marshalling-json-payload")
		return
	}
	log.Info().Interface("payload", lambdaPayload).Msg("sending-lambda-payload")

	out, err := b.lambdaClient.Invoke(ctx, &lambda.InvokeInput{
		FunctionName:   aws.String(lfn),
		InvocationType: types.InvocationTypeEvent,
		Payload:        bts,
	})
	if err != nil {
		log.Err(err).Msg("lambda-invocation-error")
		return
	}
	log.Info().Int32("status", out.StatusCode).Msg("lambda-invocation-output")
}

// Main implements a NATS listener that takes data from a channel.
// It does not respond on a reply channel, because that implies the
// caller would need to block and wait for a response. Instead, we must
// send a bot move on a separate per-game-id channel when ready.
//
// It listens until ctx is done, then drains (see serve) for at most
// drainTimeout, and returns.
func Main(ctx context.Context, channel string, bot *Bot, drainTimeout time.Duration) {
	err := bot.newGame()
	if err != nil {
		log.Fatal().AnErr("newGameErr", err).Msg(":(")
	}
	nc, err := nats.Connect(bot.config.GetString(mcfg.ConfigNatsURL), natsOptions()...)
	if err != nil {
		log.Fatal().AnErr("natsConnectErr", err).Msg(":(")
	}
	err = serve(ctx, nc, channel, func(m *nats.Msg) { bot.handleMsg(nc, m) }, drainTimeout)
	if err != nil {
		log.Fatal().Err(err).Msg("bot-serve")
	}
}

// natsOptions keeps the bot's connection reconnecting for as long as the
// process runs. These match liwords' pkg/natsopts.
//
// nats.go's defaults give up after 60 attempts 2s apart, about two minutes,
// and then close the connection for good: the bot keeps running but never
// gets another request until it restarts.
//
// Connect still fails at startup if NATS isn't reachable, so a bad URL
// crashes the task instead of leaving it running unconnected.
func natsOptions() []nats.Option {
	return []nats.Option{
		nats.Name("macondo-bot"),
		nats.MaxReconnects(-1),
		// Requests published while the bot is disconnected aren't buffered
		// for it: they go to whichever bot is subscribed, or nowhere. A short
		// wait shortens that window after a NATS restart.
		nats.ReconnectWait(100 * time.Millisecond),
		// A server that disappears without closing the socket is noticed
		// only by missed pings: about a minute with these, up to six
		// minutes with the defaults.
		nats.PingInterval(20 * time.Second),
		nats.MaxPingsOutstanding(3),
		// Also called, with a nil error, by Close at shutdown.
		nats.DisconnectErrHandler(func(nc *nats.Conn, err error) {
			if err != nil {
				log.Warn().Err(err).Msg("nats-disconnected")
			}
		}),
		nats.ReconnectHandler(func(nc *nats.Conn) {
			log.Info().Str("server", nc.ConnectedUrlRedacted()).
				Uint64("reconnects", nc.Stats().Reconnects).Msg("nats-reconnected")
		}),
		nats.DiscoveredServersHandler(func(nc *nats.Conn) {
			log.Info().Strs("servers", nc.DiscoveredServers()).Msg("nats-discovered-servers")
		}),
		nats.ClosedHandler(func(nc *nats.Conn) {
			log.Info().Err(nc.LastError()).Msg("nats-closed")
		}),
		nats.ErrorHandler(func(nc *nats.Conn, sub *nats.Subscription, err error) {
			ev := log.Error().Err(err)
			if sub != nil {
				ev = ev.Str("subject", sub.Subject)
			}
			ev.Msg("nats-async-error")
		}),
	}
}

// drainPoll is how often serve checks whether the drain has finished.
const drainPoll = 20 * time.Millisecond

// serve runs handle for each request on channel until ctx is done. A user
// of the bot should send the data to only one bot instance: a queue
// subscription guarantees that only one listening bot receives a message.
//
// Then it drains, so a deploy or restart doesn't lose a move: the
// subscription stops taking requests (NATS sends new ones to the other bots
// in the queue group), the requests already delivered are handled, and
// their moves are sent before the connection closes. NATS handles one
// message at a time per subscription, and only marks a draining
// subscription finished after the handler for its last message returns, so
// once it is no longer valid every request delivered here has been answered.
// If that takes longer than drainTimeout, serve gives up and closes anyway.
func serve(ctx context.Context, nc *nats.Conn, channel string, handle nats.MsgHandler,
	drainTimeout time.Duration) error {
	sub, err := nc.QueueSubscribe(channel, "bot_queue", handle)
	if err != nil {
		return err
	}
	if err := nc.Flush(); err != nil {
		return err
	}
	if err := nc.LastError(); err != nil {
		return err
	}
	log.Info().Msgf("Listening on [%s]", channel)

	<-ctx.Done()
	start := time.Now()
	pending, _, _ := sub.Pending()
	log.Info().Int("pending", pending).Msg("bot-draining")
	if err := sub.Drain(); err != nil {
		log.Err(err).Msg("bot-drain-error")
	}
	deadline := start.Add(drainTimeout)
	for sub.IsValid() && time.Now().Before(deadline) {
		time.Sleep(drainPoll)
	}
	if sub.IsValid() {
		pending, _, _ := sub.Pending()
		log.Error().Int("pending", pending).Dur("took", time.Since(start)).Msg("bot-drain-timed-out")
	} else {
		log.Info().Dur("took", time.Since(start)).Msg("bot-drained")
	}
	// The moves handled during the drain were published on this connection.
	if err := nc.FlushTimeout(2 * time.Second); err != nil {
		log.Err(err).Msg("bot-flush-on-shutdown")
	}
	nc.Close()
	return nil
}

// handleMsg answers one bot request, sending the move on
// bot.publish_event.<game ID> (or the request's reply subject).
func (bot *Bot) handleMsg(nc *nats.Conn, m *nats.Msg) {
	log.Info().Str("replyChannel", m.Reply).Msgf("RECV: %d bytes", len(m.Data))
	resp := bot.handle(m.Data)
	respErr := resp.GetError()
	if respErr != "" {
		if respErr == ErrNeedSimmingBot.Error() {
			// Handle this with an async call to an external Lambda function.
			bot.asyncLambdaCall(m.Data)
			return
		}
	}

	// debugWriteln(proto.MarshalTextString(resp))
	data, err := proto.Marshal(resp)
	if err != nil {
		// Should never happen, ideally, but we need to do something sensible here.
		m.Respond([]byte(err.Error()))
	} else {
		if m.Reply != "" {
			err = m.Respond(data)
			if err != nil {
				log.Err(err).Msg("error-responding")
			}
		} else {
			err := retry.Do(
				func() error {
					_, err := nc.Request(
						"bot.publish_event."+resp.GameId, data, 3*time.Second)
					if err != nil {
						return err
					}
					// We're just waiting for an acknowledgement. The actual
					// data doesn't matter.
					return nil
				},
				retry.DelayType(func(n uint, err error, config *retry.Config) time.Duration {
					log.Err(err).Uint("n", n).Str("gameID", resp.GameId).
						Msg("did-not-receive-ack-try-again")
					return retry.BackOffDelay(n, err, config)
				}),
			)
			if err != nil {
				log.Err(err).Msg("bot-move-failed")
			}
		}
	}
}
