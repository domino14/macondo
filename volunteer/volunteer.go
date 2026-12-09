// Package volunteer analyzes games for Woogles on a volunteer's computer:
// it claims a game from Woogles' analysis queue, analyzes it in the engine
// and sends the analysis back, then claims the next. The shell's
// volunteer command and the app both run it.
package volunteer

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/rs/zerolog/log"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/turnplayer"
	"github.com/domino14/macondo/worker"
)

const (
	// PollInterval is how long a volunteer waits to ask again when no
	// game is waiting.
	PollInterval = 30 * time.Second
	// HeartbeatInterval is how often a volunteer tells Woogles how its
	// game's analysis is going; a claim Woogles stops hearing about goes
	// to another volunteer.
	HeartbeatInterval = 30 * time.Second
)

// Outcome is what came of a job.
type Outcome int

const (
	// Submitted: the analysis was sent to Woogles.
	Submitted Outcome = iota
	// Reported: the game can't be analyzed (its record is corrupt, or a
	// turn failed twice), and Woogles was told why; it isn't given to
	// another volunteer to fail the same way.
	Reported
	// HandedBack: the job was given up (stopped, or an error that may
	// pass), for Woogles to give to a volunteer again once the claim
	// lapses.
	HandedBack
)

func (o Outcome) String() string {
	switch o {
	case Submitted:
		return "submitted"
	case Reported:
		return "reported"
	default:
		return "handed back"
	}
}

// Events are told of the volunteering as it goes, on its goroutine. Any of
// them may be nil.
type Events struct {
	// Idle: no game was waiting (err nil), or the queue couldn't be
	// asked; the next ask is at next.
	Idle func(err error, next time.Time)
	// Claimed: a job was claimed.
	Claimed func(job *worker.Job)
	// Game: the job's game, fetched, about to be analyzed.
	Game func(job *worker.Job, h *pb.GameHistory)
	// Watch: the analysis as it goes.
	Watch gameanalysis.Watch
	// Done: the job is over: what came of it, and the error, if one ended
	// it.
	Done func(job *worker.Job, o Outcome, err error)
}

// Volunteer claims Woogles' games and analyzes them.
type Volunteer struct {
	Config *config.Config
	Client *worker.WooglesClient
	// Version is Macondo's, which Woogles checks.
	Version string
	// Threads are the analysis's threads, whatever the job asks; 0 is
	// every core.
	Threads int
	// Engine is the engine session the analysis runs in, which nothing
	// else uses meanwhile; Restart, if set, gives a fresh one after a turn
	// failed on it (closing the old one).
	Engine  func() (*siuengine.Engine, error)
	Restart func() (*siuengine.Engine, error)
	Events  Events
}

// Run claims games and analyzes them until ctx is done (a job under way is
// then handed back), or until stop says to: it is asked before each claim
// and after each job.
func (v *Volunteer) Run(ctx context.Context, stop func() bool) {
	for {
		if stop() || ctx.Err() != nil {
			return
		}
		job, err := v.Client.ClaimJob(ctx)
		if ctx.Err() != nil {
			return
		}
		if err != nil || job == nil {
			if err != nil {
				log.Warn().Err(err).Msg("failed to claim job")
			}
			next := time.Now().Add(PollInterval)
			if v.Events.Idle != nil {
				v.Events.Idle(err, next)
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(PollInterval):
			}
			continue
		}
		log.Info().Str("job-id", job.JobID).Str("game-id", job.GameID).Msg("claimed job")
		if v.Events.Claimed != nil {
			v.Events.Claimed(job)
		}
		o, err := v.Job(ctx, job)
		if err != nil {
			log.Error().Err(err).Str("job-id", job.JobID).Str("outcome", o.String()).Msg("job ended")
		} else {
			log.Info().Str("job-id", job.JobID).Str("outcome", o.String()).Msg("job done")
		}
		if v.Events.Done != nil {
			v.Events.Done(job, o, err)
		}
	}
}

// Job analyzes a claimed job's game and sends Woogles the analysis, or
// tells it why the game can't be analyzed, or hands the job back.
func (v *Volunteer) Job(ctx context.Context, job *worker.Job) (Outcome, error) {
	// The analysis's progress: the turn under way (1-indexed) and the
	// turns in all, for the heartbeats.
	var current, total atomic.Int64
	done := make(chan struct{})
	defer close(done)
	go func() {
		tick := time.NewTicker(HeartbeatInterval)
		defer tick.Stop()
		for {
			select {
			case <-done:
				return
			case <-ctx.Done():
				return
			case <-tick.C:
				p := &worker.HeartbeatProgress{CurrentTurn: int(current.Load()), TotalTurns: int(total.Load()), Status: "analyzing"}
				if err := v.Client.SendHeartbeat(ctx, job.JobID, p); err != nil {
					log.Warn().Err(err).Str("job-id", job.JobID).Msg("heartbeat failed")
				}
			}
		}
	}()

	history, err := v.Client.FetchGameHistory(ctx, job.GameID)
	if errors.Is(err, worker.ErrUnreadableGCG) {
		// Every volunteer would fail on it until the record changes.
		return v.reportCorrupt(job, err)
	}
	if err != nil {
		return HandedBack, fmt.Errorf("fetching the game: %w", err)
	}
	lexicon := "NWL23"
	if history.Lexicon != "" {
		lexicon = strings.ToUpper(history.Lexicon)
	}
	history.Lexicon = lexicon
	if err := turnplayer.EnsureKWG(lexicon, v.Config.WGLConfig()); err != nil {
		return HandedBack, fmt.Errorf("getting lexicon %s: %w", lexicon, err)
	}
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(v.Config, lexicon, boardLayout, ldName, variant)
	if err != nil {
		return HandedBack, fmt.Errorf("the game's rules: %w", err)
	}
	// Never a relative's leaves when this lexicon has its own: a finished
	// analysis can't be redone, so a borrowed-leaves result would be wrong
	// for good. The job is handed back, to be retried here or elsewhere.
	leaveFile := ""
	if boardLayout == board.SuperCrosswordGameLayout {
		leaveFile = "super-leaves.klv2"
	}
	if err := dataloaders.EnsureOwnLeaves(v.Config.WGLConfig(), leaveFile, lexicon); err != nil &&
		!errors.Is(err, dataloaders.ErrNotPublished) {
		return HandedBack, fmt.Errorf("leaves for %s are published but unavailable: %w", lexicon, err)
	}
	// A corrupt record is reported before it can upset the analysis.
	if vErr := gameanalysis.ValidateHistory(history, rules.LetterDistribution().TileMapping()); vErr != nil {
		return v.reportCorrupt(job, vErr)
	}
	if v.Events.Game != nil {
		v.Events.Game(job, history)
	}

	ac := gameanalysis.DefaultAnalysisConfig()
	if c := job.Config; c != nil {
		if c.SimPlaysEarlyMid > 0 {
			ac.SimPlaysEarlyMid = c.SimPlaysEarlyMid
		}
		if c.SimPliesEarlyMid > 0 {
			ac.SimPliesEarlyMid = c.SimPliesEarlyMid
		}
		if c.SimStopEarlyMid > 0 {
			ac.SimStopEarlyMid = c.SimStopEarlyMid
		}
		if c.SimPlaysEarlyPreendgame > 0 {
			ac.SimPlaysEarlyPreEndgame = c.SimPlaysEarlyPreendgame
		}
		if c.SimPliesEarlyPreendgame > 0 {
			ac.SimPliesEarlyPreEndgame = c.SimPliesEarlyPreendgame
		}
		if c.SimStopEarlyPreendgame > 0 {
			ac.SimStopEarlyPreEndgame = c.SimStopEarlyPreendgame
		}
		ac.PEGEarlyCutoff = c.PEGEarlyCutoff
	}
	// The threads are the volunteer's to give, whatever the job asks.
	ac.Threads = v.Threads

	analyzer := gameanalysis.New(v.Config, ac, v.Version)
	eng, err := v.Engine()
	if err != nil {
		return HandedBack, err
	}
	analyzer.SetEngine(eng)
	// A turn that fails is tried once more on a fresh engine.
	if v.Restart != nil {
		analyzer.SetRestart(v.Restart)
	}
	analyzer.SetProgress(func(done, n, _ int) {
		current.Store(int64(min(done+1, n)))
		total.Store(int64(n))
	})
	analyzer.SetWatch(v.Events.Watch)
	result, err := analyzer.AnalyzeGame(ctx, history)
	if err != nil {
		return HandedBack, fmt.Errorf("analyzing the game: %w", err)
	}
	// A turn that failed twice would fail again: the job is reported, not
	// handed back. Woogles shows the report to the players: what went
	// wrong, then the turn's position to reproduce it.
	if len(result.Failed) > 0 {
		reason := result.FailureReport()
		if ferr := v.Client.FailJob(context.Background(), job.JobID, reason); ferr != nil {
			log.Warn().Err(ferr).Str("job-id", job.JobID).Msg("failed to report the failed analysis")
		}
		return Reported, errors.New(reason)
	}
	b, err := protojson.Marshal(result.ToProto())
	if err != nil {
		return HandedBack, fmt.Errorf("encoding the analysis: %w", err)
	}
	log.Info().Str("job-id", job.JobID).Int("result-size", len(b)).Msg("submitting result")
	if err := v.Client.SubmitResult(ctx, job.JobID, b); err != nil {
		return HandedBack, fmt.Errorf("sending the analysis: %w", err)
	}
	return Submitted, nil
}

// reportCorrupt tells Woogles the job's game record is corrupt, so the
// players see why, and the job isn't given to another volunteer to fail the
// same way.
func (v *Volunteer) reportCorrupt(job *worker.Job, err error) (Outcome, error) {
	log.Warn().Err(err).Str("game-id", job.GameID).Msg("rejecting corrupt game")
	if ferr := v.Client.FailJob(context.Background(), job.JobID, err.Error()); ferr != nil {
		log.Warn().Err(ferr).Str("job-id", job.JobID).Msg("failed to report corrupt game to server")
	}
	return Reported, err
}
