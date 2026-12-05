package siuengine

import (
	"testing"

	"github.com/matryer/is"
)

// A sim's lines with the optional counts of rollouts, endgames and time
// (open-protocols' siu.md), and without them.
func TestParseSimLines(t *testing.T) {
	is := is.New(t)
	p, ok := ParseSimPlay("info sim move 8D.WINDY score 32 leave NV wp 61.25 wpse 0.40 eq 31.5 eqse 0.2 iters 3000 " +
		"endgames 412 endgamewp 63.2 rollouttime 5120 ply1score 30.1 ply1sd 12.3 ply1bingo 8.5 ply1iters 3000 " +
		"ply2score 28.0 ply2sd 11.0 ply2bingo 7.0 ply2iters 2950")
	is.True(ok)
	is.Equal(p.Move, "8D.WINDY")
	is.Equal(p.Iters, 3000)
	is.Equal(p.Endgames, 412)
	is.Equal(p.EndgameWinPct, 63.2)
	is.Equal(p.RolloutMs, 5120.0)
	is.Equal(len(p.Plies), 2)
	is.Equal(p.Plies[0], SimPly{Score: 30.1, Stdev: 12.3, BingoPct: 8.5, Iters: 3000})
	is.Equal(p.Plies[1].Iters, 2950)

	p, ok = ParseSimPlay("info sim move 8D.WINDY score 32 leave NV wp 61.25 wpse 0.40 eq 31.5 eqse 0.2 iters 3000 ply1score 30.1 ply1sd 12.3 ply1bingo 8.5")
	is.True(ok)
	is.Equal(p.Endgames, -1) // not said
	is.Equal(p.EndgameWinPct, -1.0)
	is.Equal(p.RolloutMs, -1.0)
	is.Equal(p.Plies[0].Iters, -1)

	st, ok := ParseSimStatus("info sim status threshold iters 12000 rollouts 48000 time 3210 threads 16")
	is.True(ok)
	is.Equal(st, SimStatus{Reason: "threshold", Iters: 12000, Rollouts: 48000, Ms: 3210, Threads: 16})
	st, ok = ParseSimStatus("info sim status stop iters 500")
	is.True(ok)
	is.Equal(st, SimStatus{Reason: "stop", Iters: 500, Rollouts: -1, Ms: -1, Threads: -1})
	_, ok = ParseSimStatus("info sim move x")
	is.True(!ok)
}
