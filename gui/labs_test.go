package main

import (
	"testing"

	"github.com/domino14/macondo/config"
)

func TestLabs(t *testing.T) {
	for _, c := range []struct {
		name string
		set  any // the setting; nil: not set
		want Labs
	}{
		{"unset", nil, Labs{}},
		{"empty", "", Labs{}},
		{"one", "play", Labs{Play: true}},
		{"case", "Play", Labs{Play: true}},
		{"commas", "nothing,play", Labs{Play: true}},
		{"spaces", " nothing  play ", Labs{Play: true}},
		{"unknown", "nothing", Labs{}},
		{"list", []string{"nothing", "play"}, Labs{Play: true}},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg := config.DefaultConfig()
			if c.set != nil {
				cfg.Set(config.ConfigLabs, c.set)
			}
			s := &GameService{cfg: cfg}
			if got := s.Labs(); got != c.want {
				t.Errorf("labs %v: %+v, want %+v", c.set, got, c.want)
			}
		})
	}
}

// The environment turns labs on as config.yaml does.
func TestLabsFromEnvironment(t *testing.T) {
	t.Setenv("MACONDO_LABS", "play")
	cfg := &config.Config{}
	if err := cfg.Load(); err != nil {
		t.Fatal(err)
	}
	if got := (&GameService{cfg: cfg}).Labs(); !got.Play {
		t.Errorf("MACONDO_LABS=play: %+v", got)
	}
}
