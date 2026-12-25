package bot

import (
	"testing"
	"time"
)

// over: d over turns, as the Lambda had it, in seconds.
func over(d time.Duration, turns float64) time.Duration {
	return time.Duration(d.Seconds() / turns * float64(time.Second))
}

func TestTurnShare(t *testing.T) {
	const hard = 180 * time.Second
	for _, c := range []struct {
		name         string
		clock        time.Duration
		ours, unseen int
		want         time.Duration
	}{
		// 100 in the bag: (50 + 7) / 4.25 turns.
		{"the opening", 25 * time.Minute, 7, 100 + 7, over(1495*time.Second, 57/4.25)},
		{"capped", 25 * time.Minute, 7, 7 + 7, hard},
		{"an empty bag", 60 * time.Second, 5, 7, over(55*time.Second, 5/4.25)},
		{"no turns left", 60 * time.Second, 0, 7, hard},
		{"under the reserve", 3 * time.Second, 7, 20, over(-2*time.Second, 13.5/4.25)},
	} {
		got := TurnShare(c.clock, TurnsLeft(c.ours, c.unseen), hard)
		if d := got - c.want; d < -time.Microsecond || d > time.Microsecond {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
}
