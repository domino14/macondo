package shell

import (
	"testing"

	"github.com/matryer/is"

)

func TestExtractFields(t *testing.T) {
	is := is.New(t)
	type testdata struct {
		line   string
		expCmd *shellcmd
		expErr error
	}
	cases := []testdata{
		{"", nil, errNoData},
		{"autoplay -file /path/to/log.txt",
			&shellcmd{"autoplay", nil, map[string][]string{"file": {"/path/to/log.txt"}}},
			nil},
		{"autoplay stop",
			&shellcmd{"autoplay", []string{"stop"}, map[string][]string{}},
			nil},
		{"autoplay exhaustiveleave noleave -file foo.txt ",
			&shellcmd{"autoplay",
				[]string{"exhaustiveleave", "noleave"},
				map[string][]string{"file": {"foo.txt"}}},
			nil,
		},
		// {"autoplay exhaustiveleave noleave -file",
		// 	nil, errWrongOptionSyntax},

		// A declared boolean flag does not eat the argument after it...
		{"analyze-batch -continue /path/to/games",
			&shellcmd{"analyze-batch",
				[]string{"/path/to/games"},
				map[string][]string{"continue": {"true"}}},
			nil},
		{"analyze-batch -force -continue /path/to/games",
			&shellcmd{"analyze-batch",
				[]string{"/path/to/games"},
				map[string][]string{"force": {"true"}, "continue": {"true"}}},
			nil},
		// ...but still takes a value when one is written out.
		{"analyze-batch -continue false /path/to/games",
			&shellcmd{"analyze-batch",
				[]string{"/path/to/games"},
				map[string][]string{"continue": {"false"}}},
			nil},
		// Options that take a value are unaffected.
		{"analyze-batch -player \"Eric Smith\" /path/to/games",
			&shellcmd{"analyze-batch",
				[]string{"/path/to/games"},
				map[string][]string{"player": {"Eric Smith"}}},
			nil},
	}
	for _, t := range cases {
		cmd, err := extractFields(t.line)
		is.Equal(cmd, t.expCmd)
		is.Equal(err, t.expErr)
	}
}

// Command-line arguments reach the command as given: JSON settings and
// -set values with spaces and quotes in them.
func TestCommandLine(t *testing.T) {
	is := is.New(t)
	line := CommandLine([]string{"autoplay", `{"numGames": 5, "description": "a b"}`,
		"-set", "player1.engine=auto sim 1 depth 3", "-set", `description="it's"`})
	cmd, err := extractFields(line)
	is.NoErr(err)
	is.Equal(cmd.cmd, "autoplay")
	is.Equal(cmd.args, []string{`{"numGames": 5, "description": "a b"}`})
	is.Equal(cmd.options["set"], []string{"player1.engine=auto sim 1 depth 3", `description="it's"`})
	is.Equal(CommandLine([]string{"gen", "15"}), "gen 15")
}

// writesCounter counts the writes made to it.
type writesCounter struct{ writes []string }

func (w *writesCounter) Write(b []byte) (int, error) {
	w.writes = append(w.writes, string(b))
	return len(b), nil
}

// TestWritelnOneWrite: readline wipes the cursor's row before each write
// to its Stdout, so a message and its newline must go in one write, or the
// message's last row is wiped.
func TestWritelnOneWrite(t *testing.T) {
	is := is.New(t)
	w := &writesCounter{}
	writeln("Error processing job: the engine refused", w)
	is.Equal(w.writes, []string{"Error processing job: the engine refused\n"})
}
