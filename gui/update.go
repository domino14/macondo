package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/rs/zerolog/log"
	"github.com/wailsapp/wails/v3/pkg/application"

	"github.com/domino14/macondo/installer"
)

// The app installs and updates itself as the shell does (the installer
// package): a release that isn't installed (run from where it was
// unpacked, or from the macOS disk image) offers to install itself for the
// user (the app, the shell, the engine and the shipped data, which the
// user knows as Macondo); when it starts it looks on GitHub for a newer release, which it
// downloads, checks against the release's checksums and installs (the new
// version's own `macondo install --replace`), then starts in its place.
// A development build does neither.

func init() {
	application.RegisterEvent[UpdateProgress]("update")
}

// UpdateStatus is where the app stands: its version, whether it is a
// release run from where it was unpacked (CanInstall: then it offers to
// install itself), what is installed, and a newer release if one was
// found.
type UpdateStatus struct {
	Version    string `json:"version"`
	Release    bool   `json:"release"`
	CanInstall bool   `json:"canInstall"`
	// Installed is the installed version ("" if none, or unknown) and
	// InstallDir where it goes.
	Installed  string `json:"installed"`
	InstallDir string `json:"installDir"`
	// Latest is a newer release's tag, "" when there is none (or it
	// wasn't looked for).
	Latest string `json:"latest"`
	// From is, on macOS, where the app runs from when it offers to add
	// itself to Applications: "disk image" or "download" (macOS's
	// temporary copy of a download that wasn't moved). Elsewhere "".
	From string `json:"from"`
}

// UpdateProgress is a download's or an install's progress: the bytes so
// far and in all (-1 unknown), and once it is done, whether it went well.
type UpdateProgress struct {
	Tag   string `json:"tag"`
	Done  int64  `json:"done"`
	Total int64  `json:"total"`
	// Stage: "download", "install", "ready" (installed: restart into it)
	// or "failed" (Error says why).
	Stage string `json:"stage"`
	Error string `json:"error"`
}

// updater is the app's dealings with releases: the GitHub client (a fake
// one in tests) and the layout it installs to.
type updater struct {
	mu      sync.Mutex
	client  installer.Client
	layout  *installer.Layout
	exe     string
	version string
	// goos is runtime.GOOS, but for tests.
	goos    string
	busy    bool
	onEvent func(UpdateProgress)
}

func (u *updater) init() {
	if u.layout == nil {
		if l, err := installer.DefaultLayout(); err == nil {
			u.layout = &l
		}
	}
	if u.exe == "" {
		u.exe, _ = os.Executable()
		if p, err := filepath.EvalSymlinks(u.exe); err == nil {
			u.exe = p
		}
	}
	if u.version == "" {
		u.version = GitVersion
	}
	if u.goos == "" {
		u.goos = runtime.GOOS
	}
	if u.client.HTTP == nil {
		u.client = installer.DefaultClient
	}
}

func (u *updater) emit(p UpdateProgress) {
	if u.onEvent != nil {
		u.onEvent(p)
		return
	}
	if app := application.Get(); app != nil {
		app.Event.Emit("update", p)
	}
}

// from is where a macOS app runs from that it shouldn't stay
// (installer.MacPlace), "" elsewhere.
func (u *updater) from() string {
	if u.goos != "darwin" {
		return ""
	}
	return installer.MacPlace(u.exe)
}

// installable says whether the running app is a release run from where it
// was unpacked, which can install itself: not a development build, not a
// checkout's, not the installed copy. On macOS only an app on the disk
// image or left where it was downloaded offers (to add itself to
// Applications): one the user put elsewhere stays there unasked.
func (u *updater) installable() bool {
	if !installer.IsRelease(u.version) || u.layout == nil {
		return false
	}
	if u.goos == "darwin" && u.from() == "" {
		return false
	}
	src := installer.ReleaseDir(u.exe)
	app, _ := filepath.EvalSymlinks(u.layout.App)
	return !installer.FromCheckout(src) && src != app && src != u.layout.App
}

// UpdateStatus is where the app stands, without looking for a release.
func (s *GameService) UpdateStatus() UpdateStatus {
	u := &s.updater
	u.init()
	st := UpdateStatus{Version: u.version, Release: installer.IsRelease(u.version)}
	if u.layout != nil {
		st.InstallDir = u.layout.App
		if u.layout.Installed() {
			st.Installed = u.layout.InstalledVersion()
		}
	}
	st.CanInstall = u.installable()
	if st.CanInstall {
		st.From = u.from()
	}
	return st
}

// CheckUpdate looks on GitHub for a release newer than this one (a
// preview's newer previews too): UpdateStatus with Latest set if there is
// one. A development build looks for nothing.
func (s *GameService) CheckUpdate() (UpdateStatus, error) {
	st := s.UpdateStatus()
	if !st.Release {
		return st, nil
	}
	u := &s.updater
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	rel, err := u.client.LatestFor(ctx, u.version)
	if err != nil {
		return st, fmt.Errorf("looking for a newer release: %w", err)
	}
	if newer, err := installer.Newer(rel.Tag, u.version); err == nil && newer {
		st.Latest = rel.Tag
	}
	return st, nil
}

// InstallHere installs the release the app runs from for the user, then
// starts the installed app and quits this one.
func (s *GameService) InstallHere() error {
	u := &s.updater
	u.init()
	if !u.installable() {
		return errors.New("this copy of Macondo can't install itself: it is installed, or isn't a release")
	}
	var out strings.Builder
	err := installer.Install(installer.ReleaseDir(u.exe), *u.layout, true, &out)
	log.Info().Str("output", out.String()).Err(err).Msg("install")
	if err != nil {
		return err
	}
	return s.RestartApp()
}

// Update downloads the newest release, checks it and installs it, saying
// how it goes with "update" events; once it is "ready", RestartApp starts
// it. It returns at once.
func (s *GameService) Update() error {
	u := &s.updater
	u.init()
	if !installer.IsRelease(u.version) {
		return installer.ErrDevBuild
	}
	u.mu.Lock()
	if u.busy {
		u.mu.Unlock()
		return errors.New("an update is already under way")
	}
	u.busy = true
	u.mu.Unlock()
	go func() {
		defer func() {
			u.mu.Lock()
			u.busy = false
			u.mu.Unlock()
		}()
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
		defer cancel()
		fail := func(tag string, err error) {
			log.Err(err).Msg("update")
			u.emit(UpdateProgress{Tag: tag, Stage: "failed", Error: err.Error()})
		}
		rel, err := u.client.LatestFor(ctx, u.version)
		if err != nil {
			fail("", err)
			return
		}
		var last time.Time
		up, err := u.client.Fetch(ctx, rel, func(done, total int64) {
			if time.Since(last) > 200*time.Millisecond || done == total {
				last = time.Now()
				u.emit(UpdateProgress{Tag: rel.Tag, Done: done, Total: total, Stage: "download"})
			}
		})
		if err != nil {
			fail(rel.Tag, err)
			return
		}
		defer up.Cleanup()
		u.emit(UpdateProgress{Tag: rel.Tag, Stage: "install"})
		var out strings.Builder
		err = up.Install(&out)
		log.Info().Str("output", out.String()).Err(err).Msg("update-install")
		if err != nil {
			fail(rel.Tag, err)
			return
		}
		u.emit(UpdateProgress{Tag: rel.Tag, Stage: "ready"})
	}()
	return nil
}

// RestartApp starts the installed app and quits this one.
func (s *GameService) RestartApp() error {
	u := &s.updater
	u.init()
	if u.layout == nil {
		return errors.New("no install location")
	}
	if _, err := os.Stat(u.layout.GUI()); err != nil {
		return fmt.Errorf("the installed app isn't there: %w", err)
	}
	s.stopSearches()
	s.StopAnalysis()
	s.engine.close()
	if err := installer.StartGUI(*u.layout); err != nil {
		return err
	}
	if app := application.Get(); app != nil {
		app.Quit()
	}
	return nil
}

// handOver starts the installed app instead of this one, when this one is
// a release run from where it was unpacked and the installed app is this
// version or a newer one, and says whether it did (then quit).
func handOver() bool {
	u := &updater{}
	u.init()
	if !u.installable() || !u.layout.Installed() {
		return false
	}
	if _, err := os.Stat(u.layout.GUI()); err != nil {
		return false
	}
	iv := u.layout.InstalledVersion()
	if newer, err := installer.Newer(u.version, iv); err != nil || newer {
		// This one is newer (or the installed one's version can't be
		// told): run it, which offers to install it.
		return false
	}
	if err := installer.StartGUI(*u.layout); err != nil {
		log.Err(err).Msg("starting the installed app")
		return false
	}
	return true
}
