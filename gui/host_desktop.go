//go:build !js

package main

import (
	"errors"
	"fmt"
	"strings"

	"github.com/wailsapp/wails/v3/pkg/application"
)

// The app's dealings with its window (host_js.go has the browser's): events
// to the frontend, file dialogs, the clipboard, quitting.

func init() {
	application.RegisterEvent[AnalysisUpdate]("analysis")
	application.RegisterEvent[EndgameUpdate]("endgame")
	application.RegisterEvent[LexiconProgress]("lexicon")
	application.RegisterEvent[VolunteerUpdate]("volunteer")
	application.RegisterEvent[application.Void]("confirm-quit")
	application.RegisterEvent[ExplainUpdate]("explain")
	application.RegisterEvent[InferUpdate]("infer")
	application.RegisterEvent[PegUpdate]("peg")
	application.RegisterEvent[PegOrderProgress]("peg-order")
	application.RegisterEvent[SimUpdate]("sim")
	application.RegisterEvent[BatchUpdate]("batch")
	application.RegisterEvent[UpdateProgress]("update")
}

// hostEmit sends an event to the frontend.
func hostEmit(name string, data ...any) {
	if app := application.Get(); app != nil {
		app.Event.Emit(name, data...)
	}
}

// hostOpenFile asks for a file; "" if none was chosen. filters: a name and
// its patterns (separated by ;).
func hostOpenFile(title string, filters [][2]string) (string, error) {
	d := application.Get().Dialog.OpenFile().SetTitle(title)
	for _, f := range filters {
		d.AddFilter(f[0], f[1])
	}
	return d.PromptForSingleSelection()
}

// hostOpenFiles asks for files.
func hostOpenFiles(title string, filters [][2]string) ([]string, error) {
	d := application.Get().Dialog.OpenFile().SetTitle(title)
	for _, f := range filters {
		d.AddFilter(f[0], f[1])
	}
	return d.PromptForMultipleSelection()
}

// hostOpenFolder asks for a folder.
func hostOpenFolder(title string) (string, error) {
	return application.Get().Dialog.OpenFile().
		SetTitle(title).
		CanChooseFiles(false).
		CanChooseDirectories(true).
		PromptForSingleSelection()
}

// hostSaveFile asks where to save a file named name (in dir, if not "").
var hostSaveFile = func(name, dir string, filter [2]string) (string, error) {
	d := application.Get().Dialog.SaveFile().
		SetFilename(name).
		AddFilter(filter[0], filter[1]).
		CanCreateDirectories(true)
	if strings.TrimSpace(dir) != "" {
		d.SetDirectory(dir)
	}
	return d.PromptForSingleSelection()
}

// keepsGames: the desktop app saves games as GCG files, and keeps none
// itself (saved.go). Variables, for tests to keep games in memory.
var (
	keepsGames      = false
	errKeepsNoGames = errors.New("the desktop app saves games as GCG files")
	hostSavedGames  = func() ([]string, error) { return nil, errKeepsNoGames }
	hostKeepGame    = func(id, record string) error { return errKeepsNoGames }
	hostForgetGame  = func(id string) error { return errKeepsNoGames }
)

// hostEngineFile: the engine reads the user's files where they are.
func hostEngineFile(string) error { return nil }

// hostClipboard puts text on the clipboard.
func hostClipboard(text string) bool {
	return application.Get().Clipboard.SetText(text)
}

// hostQuit quits the app.
// hostWooglesMe: the desktop app isn't logged in to Woogles.
func hostWooglesMe() string { return "" }

func hostQuit() {
	if app := application.Get(); app != nil {
		app.Quit()
	}
}

// goneNote is what a game reopened from the library's copy says: its file
// is gone.
func goneNote(source string) string {
	return fmt.Sprintf("%s is gone (moved or deleted): this is the copy the library kept with its analysis. Save it as a GCG to keep it elsewhere.", source)
}
