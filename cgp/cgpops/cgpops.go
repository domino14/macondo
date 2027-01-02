// Package cgpops reads the operations of a CGP's fifth field.
package cgpops

import (
	"strings"
	"unicode"
)

// Op is one operation of a CGP's fifth field: its name and its argument.
type Op struct {
	Name string
	Arg  string
}

// Operations splits a CGP's fifth field into its operations, in either
// form: `-lex CSW24 -lm 8G.S(CAT)TER 10` (an operation runs to the next
// token that is a dash and a letter, so `-tmr -2500/10000` keeps its
// negative number; a stray trailing semicolon is ignored), or the
// deprecated `lex CSW24; lm 8G.S(CAT)TER 10;`. The engine reads them the
// same way (zigcore/src/board/cgp.zig).
func Operations(text string) []Op {
	t := strings.TrimSpace(text)
	var parts []string
	if startsOperation(t) {
		fields := strings.Fields(t)
		var cur []string
		for _, f := range fields {
			if startsOperation(f) && len(cur) > 0 {
				parts = append(parts, strings.Join(cur, " "))
				cur = nil
			}
			cur = append(cur, f)
		}
		if len(cur) > 0 {
			parts = append(parts, strings.Join(cur, " "))
		}
	} else {
		parts = strings.Split(t, ";")
	}
	var ops []Op
	for _, p := range parts {
		p = strings.Trim(strings.TrimPrefix(strings.TrimSpace(p), "-"), " \t;")
		if p == "" {
			continue
		}
		name, arg, _ := strings.Cut(p, " ")
		ops = append(ops, Op{Name: name, Arg: strings.TrimSpace(arg)})
	}
	return ops
}

// Operation is the argument of the named operation in a CGP's fifth
// field, in either form, or "" if it has none.
func Operation(text, name string) string {
	for _, op := range Operations(text) {
		if op.Name == name {
			return op.Arg
		}
	}
	return ""
}

// startsOperation is whether s starts with a dash and a letter (a
// negative number has a digit after its dash).
func startsOperation(s string) bool {
	r := []rune(s)
	return len(r) >= 2 && r[0] == '-' && unicode.IsLetter(r[1])
}

// With is a CGP's fifth field with the named operation's argument changed
// to arg, or the operation left out if arg is "". It is written in the
// `-lex CSW24 -lm ...` form.
func With(text, name, arg string) string {
	var out []string
	for _, op := range Operations(text) {
		if op.Name == name {
			if arg == "" {
				continue
			}
			op.Arg = arg
		}
		out = append(out, strings.TrimSpace("-"+op.Name+" "+op.Arg))
	}
	return strings.Join(out, " ")
}
