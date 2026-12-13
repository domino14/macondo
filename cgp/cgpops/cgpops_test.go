package cgpops

import (
	"testing"

	"github.com/matryer/is"
)

func TestOperations(t *testing.T) {
	is := is.New(t)
	for _, tc := range []struct {
		text string
		want []Op
	}{
		{"-lex OSPD1", []Op{{"lex", "OSPD1"}}},
		{"lex OSPD1;", []Op{{"lex", "OSPD1"}}},
		{"-lex CSW24;", []Op{{"lex", "CSW24"}}},
		{"-lex NWL23 -ld english -tmr -2500/10000 -oru -lm 8G.S(CAT)TER 10 -mcnz 4", []Op{
			{"lex", "NWL23"}, {"ld", "english"}, {"tmr", "-2500/10000"}, {"oru", ""},
			{"lm", "8G.S(CAT)TER 10"}, {"mcnz", "4"},
		}},
		{"lex NWL23; ld english; mcnz 4;", []Op{{"lex", "NWL23"}, {"ld", "english"}, {"mcnz", "4"}}},
		{"", nil},
	} {
		is.Equal(Operations(tc.text), tc.want)
	}
	is.Equal(Operation("-gid abc -lex OSPD1", "lex"), "OSPD1")
	is.Equal(Operation("gid abc; lex OSPD1;", "lex"), "OSPD1")
	is.Equal(Operation("-gid abc", "lex"), "")
}
