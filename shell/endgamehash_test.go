package shell

import (
	"testing"

	"github.com/matryer/is"
)

func TestParseEndgameHash(t *testing.T) {
	is := is.New(t)
	const total = 32768
	for arg, want := range map[string]int{
		"512": 512, "600": 512, "1024MB": 1024, "300mb": 256,
		"25%": 8192, "10%": 2048, "100%": 32768, "1": 1, "100000": 65536,
	} {
		got, err := parseEndgameHash(arg, total)
		is.NoErr(err)
		is.Equal(got, want)
	}
	for _, arg := range []string{"", "0", "-5", "0.25", "abc", "0%", "150%", "25 %"} {
		_, err := parseEndgameHash(arg, total)
		is.True(err != nil)
	}
}
