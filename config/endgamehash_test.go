package config

import (
	"strings"
	"testing"

	"github.com/matryer/is"
	"github.com/pbnjay/memory"
)

func TestEndgameHashMB(t *testing.T) {
	is := is.New(t)
	total := int(memory.TotalMemory() >> 20)
	if total < 4096 {
		t.Skip("needs a machine with 4 GB of memory or more")
	}
	quarter := FloorPowerOfTwo(total / 4)

	// Unset: a quarter of memory.
	c := DefaultConfig()
	mb, note := c.EndgameHashMB()
	is.Equal(mb, quarter)
	is.Equal(note, "")

	// A size, rounded down to a power of two.
	c.Set(ConfigEndgameHash, 600)
	mb, _ = c.EndgameHashMB()
	is.Equal(mb, 512)

	// More than half the machine: a quarter, for the session, said.
	c.Set(ConfigEndgameHash, total)
	mb, note = c.EndgameHashMB()
	is.Equal(mb, quarter)
	is.True(strings.Contains(note, "more than half"))

	// An old fraction in the config file: that share of memory.
	c = DefaultConfig()
	c.SetConfigType("yaml")
	is.NoErr(c.ReadConfig(strings.NewReader("ttable-mem-fraction: 0.125\n")))
	mb, _ = c.EndgameHashMB()
	is.Equal(mb, FloorPowerOfTwo(total/8))
	// endgame-hash wins over it.
	c.Set(ConfigEndgameHash, 256)
	mb, _ = c.EndgameHashMB()
	is.Equal(mb, 256)
}

func TestFloorPowerOfTwo(t *testing.T) {
	is := is.New(t)
	for n, want := range map[int]int{0: 1, 1: 1, 2: 2, 3: 2, 1023: 512, 1024: 1024, 65537: 65536} {
		is.Equal(FloorPowerOfTwo(n), want)
	}
}

// A sim's table: an eighth of memory, 64 MB to 1 GB.
func TestSimTableFor(t *testing.T) {
	is := is.New(t)
	for _, c := range []struct{ total, mb int }{
		{0, 256}, {909, 64}, {1024, 128}, {2048, 256}, {4096, 512}, {8192, 1024}, {65536, 1024}, {256, 64},
	} {
		is.Equal(simTableFor(c.total), c.mb)
	}
	is.True(SimTableMB() >= 64 && SimTableMB() <= 1024)
}
