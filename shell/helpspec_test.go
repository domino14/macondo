package shell

import (
	"regexp"
	"sort"
	"strings"
	"testing"
)

// helpOption is an option as help texts write it: -name, after a space,
// a bracket or the line's start.
var helpOption = regexp.MustCompile(`(?:^|[\s\[(])-([a-z][a-z0-9-]*)`)

// TestHelpMatchesSpecs: every command's help names each option its spec
// takes, and no other but those of the commands it shows (`sim -plies 2`
// in alias's help, `macondo.sim('-plies 5')` in script's).
func TestHelpMatchesSpecs(t *testing.T) {
	names := make([]string, 0, len(commandSpecs))
	for name := range commandSpecs {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		spec := commandSpecs[name]
		dat, err := helptext.ReadFile("helptext/" + name + ".txt")
		if err != nil {
			if len(spec.Options) > 0 {
				t.Errorf("%s: options but no help text", name)
			}
			continue
		}
		inHelp := map[string]bool{}
		for _, m := range helpOption.FindAllStringSubmatch(string(dat), -1) {
			inHelp[m[1]] = true
		}
		for _, o := range spec.Options {
			if o.Deprecated != "" {
				continue
			}
			if !inHelp[o.Name] {
				t.Errorf("%s: -%s is in the spec but not the help", name, o.Name)
			}
			delete(inHelp, o.Name)
		}
		var extra []string
		for o := range inHelp {
			if spec.lookupOption(o) == nil && !shownElsewhere(string(dat), name, o) {
				extra = append(extra, "-"+o)
			}
		}
		sort.Strings(extra)
		if len(extra) > 0 {
			t.Errorf("%s: %s in the help but not the spec", name, strings.Join(extra, " "))
		}
	}
}

// shownElsewhere says whether help text shows another command that takes
// the option o with it.
func shownElsewhere(help, self, o string) bool {
	for name, spec := range commandSpecs {
		if name == self || spec.lookupOption(o) == nil {
			continue
		}
		if regexp.MustCompile(`(?m)(^|[\s.` + "`" + `])` + regexp.QuoteMeta(name) + `(\(['"]| )(\S+ )*-` + regexp.QuoteMeta(o) + `\b`).MatchString(help) {
			return true
		}
	}
	return false
}
