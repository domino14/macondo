package shell

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/volunteer"
	"github.com/domino14/macondo/worker"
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

// volunteerLoop claims jobs and analyzes them until stopped.
func (sc *ShellController) volunteerLoop() {
	out := sc.l.Stdout()
	v := &volunteer.Volunteer{
		Config:  sc.config,
		Client:  worker.NewWooglesClient(sc.config.GetString(config.ConfigWooglesURL), sc.config.GetString(config.ConfigWooglesApiKey), sc.config, sc.macondoVersion),
		Version: sc.macondoVersion,
		Threads: sc.volunteerThreads,
		Engine:  sc.engine,
		Restart: sc.restartEngine,
		Events: volunteer.Events{
			Idle: func(err error, next time.Time) {
				if err != nil {
					writeln(fmt.Sprintf("Warning: Failed to claim job: %v", err), out)
					return
				}
				writeln(fmt.Sprintf("No jobs available, polling again in %s...", time.Until(next).Round(time.Second)), out)
			},
			Claimed: func(job *worker.Job) {
				sc.volunteerBusy.Store(true)
				writeln(fmt.Sprintf("Claimed job %s for game %s", job.JobID, job.GameID), out)
			},
			Game: func(job *worker.Job, h *pb.GameHistory) {
				writeln(fmt.Sprintf("Analyzing game %s with lexicon %s (%d turns)", job.GameID, h.Lexicon, len(h.Events)), out)
			},
			Done: func(job *worker.Job, o volunteer.Outcome, err error) {
				sc.volunteerBusy.Store(false)
				switch {
				case o == volunteer.Submitted:
					writeln(fmt.Sprintf("Job %s completed successfully", job.JobID), out)
				case o == volunteer.Reported:
					writeln(fmt.Sprintf("Game %s can't be analyzed, and Woogles was told why: %v", job.GameID, err), out)
				default:
					writeln(fmt.Sprintf("Error processing job: %v", err), out)
				}
			},
		},
	}
	v.Run(sc.volunteerCtx, sc.volunteerStop.Load)
	sc.cleanupVolunteerMode()
}

// cleanupVolunteerMode resets volunteer mode state
func (sc *ShellController) cleanupVolunteerMode() {
	sc.volunteerMode.Store(false)
	sc.volunteerStop.Store(false)
	sc.volunteerBusy.Store(false)
	if sc.volunteerCancel != nil {
		sc.volunteerCancel()
		sc.volunteerCancel = nil
	}
	writeln("Volunteer mode stopped.", sc.l.Stdout())
}
