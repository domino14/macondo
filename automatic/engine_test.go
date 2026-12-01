package automatic

import (
	"testing"

	"github.com/matryer/is"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The bots the engine plays in its own autoplay, as its `autoplayer` specs,
// and those it leaves to Macondo.
func TestEngineBotSpec(t *testing.T) {
	is := is.New(t)
	cases := []struct {
		p    AutomaticRunnerPlayer
		spec string
		ok   bool
	}{
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, SimThreads: 4}, "gen", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_LEVEL4_COMMON_WORD_BOT}, "gen commonwords ECWL", true},
		// The elite bot's defaults, its threads no matter.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, SimThreads: 1, EndgameThreads: 8},
			"auto sim 1 endgame 1 peg 1", true},
		// An N-ply bot without endgames, its sim's budgets given.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT_NO_EG, FixedSimPlies: 2, SimPlays: 40,
			SimStopRule: "bai", SimStopCap: 500, SimPlayCap: -1, NoSimEndgameLeaves: true},
			"auto sim 1 endgame 0 peg 0 depth 2 candidates 40 cap 500 bestcap 0 leaves 0", true},
		// A read bounded by leaves: Macondo's paired budget if none is given.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT, MinSimPlies: 3, InferenceTimeSecs: 5},
			"auto sim 1 endgame 1 peg 1 minplies 3 inferbudget 200", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT, InferenceBudget: 1000},
			"auto sim 1 endgame 1 peg 1 inferbudget 1000", true},
		// The read's temperature, its cap and a mini-sim's iterations; a
		// negative cap is none.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT, InferenceTau: 0.05, InferenceTauCap: 0.25,
			InferenceSimIters: 120}, "auto sim 1 endgame 1 peg 1 inferbudget 200 infertau 0.05 infertaucap 0.25 inferiterations 120", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_INFER_BOT_NO_EG, InferenceTauCap: -1},
			"auto sim 1 endgame 0 peg 0 inferbudget 200 infertaucap 0", true},
		// An oracle: the sim deals the opponent's true leave; nothing for a
		// bot that doesn't sim.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, OracleInference: true}, "auto sim 1 endgame 1 peg 1 oracle", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, OracleInference: true}, "gen", true},
		// Read settings for a bot that doesn't read change nothing.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, InferenceTau: 0.05}, "auto sim 1 endgame 1 peg 1", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_PLUS_ENDGAME_BOT}, "auto sim 0 endgame 1 peg 1", true},
		// Quick endgames, their time cap no matter; none for a bot that
		// solves its endgames.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, QuickEndgamePlies: 2, QuickEndgameMargin: 60,
			QuickEndgameCapMs: 100, QuickEndgameNoPrune: true}, "gen quick 2 quickmargin 60 quickprune 0", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_LEVEL4_COMMON_WORD_BOT, QuickEndgamePlies: 3},
			"gen commonwords ECWL quick 3", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT_NO_EG, FixedSimPlies: 2, QuickEndgamePlies: 2},
			"auto sim 1 endgame 0 peg 0 depth 2 quick 2", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, QuickEndgamePlies: 2}, "auto sim 1 endgame 1 peg 1", true},
		// Each bot's own leave file and pre-endgame table; the no-leave bot
		// has neither, whatever it is given.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, LeaveFile: "alt.klv2", PEGFile: "quackle_preendgame.json",
			QuickEndgamePlies: 2}, "gen leavefile alt.klv2 pegfile quackle_preendgame.json quick 2", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, PEGFile: "quackle_preendgame.json"},
			"auto sim 1 endgame 1 peg 1 pegfile quackle_preendgame.json", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_NO_LEAVE_BOT, LeaveFile: "alt.klv2", QuickEndgamePlies: 2},
			"gen noleave quick 2", true},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_RANDOM_BOT_WITH_TEMPERATURE, QuickEndgamePlies: 2},
			"gen random 1 60 quick 2", true},
		// What only Macondo does: another stop rule, a model, the bots it
		// has no search for.
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_SIMMING_BOT, SimStopRule: "classic"}, "", false},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_FAST_ML_BOT}, "", false},
		{AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT, MinSimPlies: 3}, "", false},
	}
	for _, c := range cases {
		spec, ok := engineBotSpec(c.p, "NWL23")
		is.Equal(ok, c.ok)
		is.Equal(spec, c.spec)
	}
}
