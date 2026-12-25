package main

import "github.com/domino14/macondo/gameanalysis"

// The app's default settings, every one of them said: a setting the file
// doesn't have is the default here, and a number stored means itself (0
// is none or no limit, as the engine has it, never "the default"). The
// app reads them (DefaultSettings) rather than keeping its own. The one
// exception is the engine's threads and its tables' memory, where 0 is
// automatic: every core, and the app's size for each table.

// defaultStyle is the board's style until one is chosen: Lagoon, but on
// Woogles' analysis board Woogles' own board (main_js.go).
var defaultStyle = "lagoon"

// DefaultSettings are the defaults of every setting.
func DefaultSettings() Settings {
	return Settings{
		Look:    &Look{Style: defaultStyle, TileColor: "orange", BoardColor: "jade", Mode: "dark"},
		NewGame: &NewGameOptions{Players: []string{"Player 1", "Player 2"}, Variant: "classic", Challenge: "double"},
		// bot.go's defaults (levelBest, botDefaultSeconds), which the
		// browser's build hasn't.
		Play: &PlaySettings{Name: "Me", First: "me", Challenge: "void", Level: "best", Seconds: 10},
		// 5 plies, the best 100 plays (and the move played, simmed as
		// much as the leader), stopping once the best play is told apart
		// at 99% or the leader has 10,000 rollouts; endgames searched
		// where rollouts reach them from 7 or fewer in the bag; no read of
		// the opponent, but if asked for, 1,000 mini-sims.
		Sim: &SimSettings{
			Plies: 5, Candidates: 100, Stop: "99", BestCap: 10000, Cycle: true,
			EndgameLeavesBag: 7,
			InferBudget:      1000, InferTauCap: 0.1, InferIterations: 200,
			MatchPlayed: true,
		},
		// Up to 25 plies (sooner once the answer is exact), the best first
		// move, its spread, lines estimated past the depth, iterative
		// deepening, the move made here solved too.
		Endgame: &EndgameSettings{Plies: 25, Top: 1, Estimate: true, SolvePlayed: true},
		// 1,000 mini-sims (the elite bot's read), each 200 iterations of
		// the ten best plays, 2 plies deep, and 6 refinement rounds; the
		// temperature by the tiles in the bag, capped at 0.1; no two-turn
		// read.
		Infer: &InferSettings{Budget: 1000, TauCap: 0.1, Iterations: 200, Plays: 10, Plies: 2, Rounds: 6},
		// Endgames 3 plies deep (played out greedily past them), plays
		// leaving at most one tile in the bag, one later turn of ours
		// with tiles in the bag solved, the early cutoff, the spread
		// tiebreak, iterative deepening.
		Peg:       &PegSettings{Plies: 3, MaxTilesLeft: 1, Nested: 1, Cutoff: true},
		Explain:   &ExplainSettings{},
		Analysis:  defaultAnalysisSettings(),
		Volunteer: &VolunteerSettings{},
		Batch:     &BatchSettings{},
		Engine:    &EngineSettings{},
	}
}

// DefaultSettings are the defaults of every setting, for the app.
func (s *GameService) DefaultSettings() Settings { return DefaultSettings() }

// defaultAnalysisSettings are the analyzer's defaults
// (gameanalysis.DefaultAnalysisConfig), the sims' endgames searched with
// up to 7 tiles in the bag.
func defaultAnalysisSettings() *AnalysisSettings {
	ac := gameanalysis.DefaultAnalysisConfig()
	return &AnalysisSettings{
		EndgameLeavesBag: 7,
		SimPlaysEarlyMid: ac.SimPlaysEarlyMid, SimPliesEarlyMid: ac.SimPliesEarlyMid, SimStopEarlyMid: ac.SimStopEarlyMid,
		SimPlaysLate: ac.SimPlaysEarlyPreEndgame, SimPliesLate: ac.SimPliesEarlyPreEndgame, SimStopLate: ac.SimStopEarlyPreEndgame,
		PegMaxBag: ac.PEGMaxBag, PegModel: pegPessimistic, PegPlies: ac.PEGPlies, PegMaxTime: ac.PEGTime.Seconds(),
		EndgamePlies: ac.EndgamePlies, EndgameMaxTime: ac.EndgameTime.Seconds(),
		ReadBudget: 1000,
	}
}
