package main

import (
	"strings"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
)

// Labs are features still being built, merged a part at a time but off
// unless turned on by name in the labs setting: config.yaml's labs (a
// list, or names separated by commas or spaces), MACONDO_LABS, or the
// shell's setconfig labs. Nothing turns one on by default, in a release
// or a build from source. A feature's unfinished UI shows only while it
// is on, and its service starts nothing while it is off; once it is
// done, it leaves labs and is simply part of the app.
type Labs struct {
	// Play: playing the computer (PLAY.md).
	Play bool `json:"play"`
}

// labNames are the labs by their names in the setting.
var labNames = map[string]func(*Labs){
	"play": func(l *Labs) { l.Play = true },
}

// labsOf are the labs the setting's values name.
func labsOf(values []string) Labs {
	var l Labs
	for _, v := range values {
		for _, name := range strings.FieldsFunc(v, func(r rune) bool { return r == ',' || r == ' ' }) {
			name = strings.ToLower(strings.TrimSpace(name))
			if on, ok := labNames[name]; ok {
				on(&l)
			} else if name != "" {
				log.Warn().Str("name", name).Msg("no such lab")
			}
		}
	}
	return l
}

// Labs are the features still being built that the labs setting turns on.
func (s *GameService) Labs() Labs {
	return labsOf(s.cfg.GetStringSlice(config.ConfigLabs))
}
