package shell

import (
	"errors"
	"testing"

	"github.com/domino14/macondo/config"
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

func TestCheckConfigKey(t *testing.T) {
	is := is.New(t)
	is.NoErr(checkConfigKey("woogles-api-key"))
	is.NoErr(checkConfigKey("endgame-hash"))
	is.NoErr(checkConfigKey("labs"))
	for _, k := range []string{"woogles-apikey", "engine", "ttable-mem-fraction", "aliases", ""} {
		is.True(checkConfigKey(k) != nil)
	}
}

// A script's commands are checked as typed ones are.
func TestScriptCommandChecksOptions(t *testing.T) {
	is := is.New(t)
	cmd, err := scriptCommand("sim -plies 3 -stop 99")
	is.NoErr(err)
	is.Equal(cmd.cmd, "sim")
	_, err = scriptCommand("sim -plys 3")
	is.True(err != nil)
	_, err = scriptCommand("infer -carry 1 -budget 50")
	is.NoErr(err)
}

// The commands that read or change the game say to load one first when
// none is loaded, rather than crashing.
func TestCommandsNeedAGame(t *testing.T) {
	is := is.New(t)
	sc := &ShellController{config: config.DefaultConfig(), options: NewShellOptions()}
	for _, line := range []string{"last", "s", "challenge", "commit 8D CAT", "add 8D CAT", "cgp", "mleval"} {
		_, err := sc.standardModeSwitch(line, nil)
		is.True(errors.Is(err, errNoGame)) // line
	}
}
