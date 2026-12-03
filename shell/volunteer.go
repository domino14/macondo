package shell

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
	"github.com/domino14/macondo/worker"
)

const (
	VolunteerPollInterval      = 30 * time.Second
	VolunteerHeartbeatInterval = 30 * time.Second
)

// volunteer handles the volunteer command
func (sc *ShellController) volunteer(cmd *shellcmd) (*Response, error) {
	// Check for stop subcommand
	if len(cmd.args) > 0 && cmd.args[0] == "stop" {
		return sc.stopVolunteer()
	}

	threads, err := cmd.options.IntDefault("threads", 0)
	if err != nil || threads < 0 {
		return nil, errors.New("-threads takes a number of threads")
	}
	sc.volunteerThreads = threads
	// Start volunteer mode
	return sc.startVolunteer()
}

// startVolunteer initiates volunteer mode
func (sc *ShellController) startVolunteer() (*Response, error) {
	// Check if already in volunteer mode
	if sc.volunteerMode.Load() {
		return msg("Already in volunteer mode. Use 'volunteer stop' to exit."), nil
	}

	// Require unload first (no active game)
	if sc.game != nil {
		return msg("Please unload the current game first with 'unload' before volunteering."), nil
	}

	// Get API key from config
	apiKey := sc.config.GetString(config.ConfigWooglesApiKey)
	if apiKey == "" {
		return msg("No Woogles API key configured. Set it with: setconfig woogles-api-key YOUR_KEY"), nil
	}

	// Set volunteer mode flags
	sc.volunteerMode.Store(true)
	sc.volunteerStop.Store(false)

	// Create context for volunteer mode
	sc.volunteerCtx, sc.volunteerCancel = context.WithCancel(context.Background())

	// Start volunteer loop in background
	go sc.volunteerLoop()

	return msg("Volunteer mode started. Polling for jobs every 30 seconds...\nUse 'volunteer stop' to exit gracefully."), nil
}

// stopVolunteer stops volunteer mode, immediately if idle or after current job if busy
func (sc *ShellController) stopVolunteer() (*Response, error) {
	if !sc.volunteerMode.Load() {
		return msg("Not in volunteer mode."), nil
	}

	if sc.volunteerBusy.Load() {
		sc.volunteerStop.Store(true)
		return msg("Volunteer mode will stop after current job completes."), nil
	}

	sc.volunteerCancel()
	return msg("Volunteer mode stopped."), nil
}

// volunteerLoop polls for jobs and processes them
func (sc *ShellController) volunteerLoop() {
	// Get API key and create client
	apiKey := sc.config.GetString(config.ConfigWooglesApiKey)
	wooglesURL := sc.config.GetString(config.ConfigWooglesURL)
	client := worker.NewWooglesClient(wooglesURL, apiKey, sc.config, sc.macondoVersion)

	ticker := time.NewTicker(VolunteerPollInterval)
	defer ticker.Stop()

	log.Info().Msg("volunteer loop started")

	poll := func() bool {
		// Check if we should stop
		if sc.volunteerStop.Load() {
			log.Info().Msg("volunteer stop requested")
			sc.cleanupVolunteerMode()
			return false
		}

		// Try to claim a job
		job, err := client.ClaimJob(sc.volunteerCtx)
		if err != nil {
			log.Warn().Err(err).Msg("failed to claim job")
			writeln(fmt.Sprintf("Warning: Failed to claim job: %v", err), sc.l.Stdout())
			return true
		}

		if job == nil {
			log.Info().Msg("no jobs available, polling again in 30s")
			writeln("No jobs available, polling again in 30s...", sc.l.Stdout())
			return true
		}

		log.Info().
			Str("job-id", job.JobID).
			Str("game-id", job.GameID).
			Msg("claimed job")
		writeln(fmt.Sprintf("Claimed job %s for game %s", job.JobID, job.GameID), sc.l.Stdout())

		sc.volunteerBusy.Store(true)
		if err := sc.processVolunteerJob(client, job); err != nil {
			log.Error().
				Err(err).
				Str("job-id", job.JobID).
				Msg("failed to process job")
			writeln(fmt.Sprintf("Error processing job: %v", err), sc.l.Stdout())
		} else {
			log.Info().
				Str("job-id", job.JobID).
				Msg("job completed successfully")
			writeln(fmt.Sprintf("Job %s completed successfully", job.JobID), sc.l.Stdout())
		}
		sc.volunteerBusy.Store(false)

		if sc.volunteerStop.Load() {
			log.Info().Msg("volunteer stop requested after job completion")
			sc.cleanupVolunteerMode()
			return false
		}
		return true
	}

	// Poll immediately on start
	if !poll() {
		return
	}

	for {
		select {
		case <-sc.volunteerCtx.Done():
			log.Info().Msg("volunteer loop cancelled")
			sc.cleanupVolunteerMode()
			return

		case <-ticker.C:
			if !poll() {
				return
			}
		}
	}
}

// processVolunteerJob analyzes a game and submits the result
func (sc *ShellController) processVolunteerJob(client *worker.WooglesClient, job *worker.Job) error {
	ctx := sc.volunteerCtx

	// Start heartbeat ticker
	heartbeatTicker := time.NewTicker(VolunteerHeartbeatInterval)
	defer heartbeatTicker.Stop()

	done := make(chan struct{})
	defer close(done)

	// The analysis's progress: the turn under way (1-indexed) and the
	// turns in all, set by the analyzer and read by the heartbeats.
	var current, total atomic.Int64

	// Start heartbeat goroutine
	go func() {
		for {
			select {
			case <-done:
				return
			case <-ctx.Done():
				return
			case <-heartbeatTicker.C:
				progress := &worker.HeartbeatProgress{
					CurrentTurn: int(current.Load()),
					TotalTurns:  int(total.Load()),
					Status:      "analyzing",
				}
				if err := client.SendHeartbeat(ctx, job.JobID, progress); err != nil {
					log.Warn().
						Err(err).
						Str("job-id", job.JobID).
						Msg("heartbeat failed")
				}
			}
		}
	}()

	// Fetch game history
	log.Info().
		Str("job-id", job.JobID).
		Str("game-id", job.GameID).
		Msg("fetching game history")

	history, err := client.FetchGameHistory(ctx, job.GameID)
	if err != nil {
		return fmt.Errorf("failed to fetch game history: %w", err)
	}

	// Determine lexicon from game history
	lexiconName := "NWL23" // default
	if history.Lexicon != "" {
		lexiconName = strings.ToUpper(history.Lexicon)
	}

	log.Info().
		Str("job-id", job.JobID).
		Str("game-id", job.GameID).
		Str("lexicon", lexiconName).
		Int("turns", len(history.Events)).
		Msg("game history fetched, loading lexicon")

	writeln(fmt.Sprintf("Analyzing game %s with lexicon %s (%d turns)", job.GameID, lexiconName, len(history.Events)), sc.l.Stdout())

	// Load lexicon if needed (this will download if not present)
	err = sc.options.SetLexicon([]string{lexiconName}, sc.config.WGLConfig())
	if err != nil {
		return fmt.Errorf("failed to load lexicon %s: %w", lexiconName, err)
	}

	// Reject corrupt games before they can panic inside the simmer.
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(sc.config, lexiconName, boardLayout, ldName,
		game.CrossScoreAndSet, variant)
	if err != nil {
		return fmt.Errorf("failed to build rules for validation: %w", err)
	}
	// Refuse to analyze with a relative's leaves when this lexicon has its own:
	// a finished analysis can't be redone, so a borrowed-leaves result would be
	// wrong for good. Returning an error without FailJob hands the job back to
	// be retried, here or on another worker.
	leaveFile := ""
	if boardLayout == board.SuperCrosswordGameLayout {
		leaveFile = "super-leaves.klv2"
	}
	if err := dataloaders.EnsureOwnLeaves(sc.config.WGLConfig(), leaveFile, lexiconName); err != nil &&
		!errors.Is(err, dataloaders.ErrNotPublished) {
		return fmt.Errorf("leaves for %s are published but unavailable: %w", lexiconName, err)
	}
	if vErr := validateGameHistory(history, rules.LetterDistribution().TileMapping()); vErr != nil {
		log.Warn().Err(vErr).Str("game-id", job.GameID).Msg("rejecting corrupt game")
		if ferr := client.FailJob(context.Background(), job.JobID, vErr.Error()); ferr != nil {
			log.Warn().Err(ferr).Str("job-id", job.JobID).Msg("failed to report corrupt game to server")
		}
		return nil
	}

	// Create analyzer with job config
	analysisConfig := gameanalysis.DefaultAnalysisConfig()

	// Override with job-specific settings if provided
	if job.Config != nil {
		if job.Config.SimPlaysEarlyMid > 0 {
			analysisConfig.SimPlaysEarlyMid = job.Config.SimPlaysEarlyMid
		}
		if job.Config.SimPliesEarlyMid > 0 {
			analysisConfig.SimPliesEarlyMid = job.Config.SimPliesEarlyMid
		}
		if job.Config.SimStopEarlyMid > 0 {
			analysisConfig.SimStopEarlyMid = job.Config.SimStopEarlyMid
		}
		if job.Config.SimPlaysEarlyPreendgame > 0 {
			analysisConfig.SimPlaysEarlyPreEndgame = job.Config.SimPlaysEarlyPreendgame
		}
		if job.Config.SimPliesEarlyPreendgame > 0 {
			analysisConfig.SimPliesEarlyPreEndgame = job.Config.SimPliesEarlyPreendgame
		}
		if job.Config.SimStopEarlyPreendgame > 0 {
			analysisConfig.SimStopEarlyPreEndgame = job.Config.SimStopEarlyPreendgame
		}
		analysisConfig.PEGEarlyCutoff = job.Config.PEGEarlyCutoff
	}
	// The threads are this volunteer's to give (-threads), whatever the
	// job asks.
	analysisConfig.Threads = sc.volunteerThreads

	analyzer := gameanalysis.New(sc.config, analysisConfig, sc.macondoVersion)
	eng, err := sc.engine()
	if err != nil {
		return err
	}
	analyzer.SetEngine(eng)
	// A turn that fails is tried once more on a fresh engine.
	analyzer.SetRestart(sc.restartEngine)
	analyzer.SetProgress(func(done, n, _ int) {
		current.Store(int64(min(done+1, n)))
		total.Store(int64(n))
	})

	log.Info().
		Str("job-id", job.JobID).
		Str("game-id", job.GameID).
		Msg("starting analysis")

	// Analyze the game
	result, err := analyzer.AnalyzeGame(ctx, history)
	if err != nil {
		return fmt.Errorf("failed to analyze game: %w", err)
	}
	// A turn that failed twice would fail again: the job is reported, with
	// the turn's position to reproduce it, not handed back.
	if len(result.Failed) > 0 {
		f := result.Failed[0]
		reason := fmt.Sprintf("analysis failed on %d turn(s); the first, %v", len(result.Failed), f)
		if ferr := client.FailJob(context.Background(), job.JobID, reason); ferr != nil {
			log.Warn().Err(ferr).Str("job-id", job.JobID).Msg("failed to report the failed analysis")
		}
		return errors.New(reason)
	}

	log.Info().
		Str("job-id", job.JobID).
		Str("game-id", job.GameID).
		Int("turns-analyzed", len(result.Turns)).
		Msg("analysis complete")

	// Convert result to protobuf and serialize as proto-JSON
	resultProto := result.ToProto()

	resultBytes, err := protojson.Marshal(resultProto)
	if err != nil {
		return fmt.Errorf("failed to marshal result: %w", err)
	}

	log.Info().
		Str("job-id", job.JobID).
		Int("result-size", len(resultBytes)).
		Msg("submitting result")

	// Submit the result
	if err := client.SubmitResult(ctx, job.JobID, resultBytes); err != nil {
		return fmt.Errorf("failed to submit result: %w", err)
	}

	return nil
}

// cleanupVolunteerMode resets volunteer mode state
func (sc *ShellController) cleanupVolunteerMode() {
	sc.volunteerMode.Store(false)
	sc.volunteerStop.Store(false)
	if sc.volunteerCancel != nil {
		sc.volunteerCancel()
		sc.volunteerCancel = nil
	}
	writeln("Volunteer mode stopped.", sc.l.Stdout())
	log.Info().Msg("volunteer mode stopped")
}
