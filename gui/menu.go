//go:build !js

package main

import (
	"runtime"

	"github.com/wailsapp/wails/v3/pkg/application"
)

// The app's menus on macOS, in its menu bar: what its toolbar does,
// where a Mac's apps keep it (File > Open…, Save…), and the menus every
// Mac app has. Each of the app's own items sends a "menu" event naming its
// action, which the frontend takes as a click on the matching button
// (App.tsx). Windows and Linux, whose apps mostly have no menu bar now,
// have the same actions in a menu in the toolbar (AppMenu, App.tsx).

// menuActions are the actions a menu item sends, as the frontend reads
// them.
var menuActions = []string{
	"about", "settings",
	"open", "library", "find-games", "new-game", "save-gcg", "save-gcg-as", "copy-cgp",
	"analysis", "volunteer", "full-view",
	"guide", "shortcuts", "release-notes",
}

func init() {
	application.RegisterEvent[string]("menu")
	application.RegisterEvent[string]("open-file")
}

// setMenu gives the app its menu bar, on macOS.
func setMenu(app *application.App) {
	if runtime.GOOS == "darwin" {
		app.Menu.SetApplicationMenu(appMenu(app, true))
	}
}

// appMenu is the menu bar; mac, macOS's (the rest, a menu bar in the
// window for Windows and Linux, is unused, kept should they want one).
func appMenu(app *application.App, mac bool) *application.Menu {
	send := func(action string) func(*application.Context) {
		return func(*application.Context) { app.Event.Emit("menu", action) }
	}
	m := application.NewMenu()

	if mac {
		am := m.AddSubmenu("Macondo")
		am.Add("About Macondo").OnClick(send("about"))
		am.AddSeparator()
		am.Add("Settings…").SetAccelerator("CmdOrCtrl+,").OnClick(send("settings"))
		am.AddSeparator()
		am.AddRole(application.ServicesMenu)
		am.AddSeparator()
		am.AddRole(application.Hide)
		am.AddRole(application.HideOthers)
		am.AddRole(application.UnHide)
		am.AddSeparator()
		am.AddRole(application.Quit)
	}

	file := m.AddSubmenu("File")
	file.Add("New Game…").SetAccelerator("CmdOrCtrl+N").OnClick(send("new-game"))
	file.Add("Open…").SetAccelerator("CmdOrCtrl+O").OnClick(send("open"))
	file.Add("Library").SetAccelerator("CmdOrCtrl+L").OnClick(send("library"))
	file.Add("Find Games…").OnClick(send("find-games"))
	file.AddSeparator()
	// Save saves to the GCG opened or last saved as, else asks (SaveGCG).
	file.Add("Save").SetAccelerator("CmdOrCtrl+S").OnClick(send("save-gcg"))
	file.Add("Save as GCG…").SetAccelerator("CmdOrCtrl+Shift+S").OnClick(send("save-gcg-as"))
	file.Add("Copy Position as CGP").SetAccelerator("CmdOrCtrl+Shift+C").OnClick(send("copy-cgp"))
	file.AddSeparator()
	if mac {
		file.AddRole(application.CloseWindow)
	} else {
		file.Add("Settings…").SetAccelerator("CmdOrCtrl+,").OnClick(send("settings"))
		file.AddSeparator()
		file.AddRole(application.Quit)
	}

	m.AddRole(application.EditMenu)

	game := m.AddSubmenu("Game")
	game.Add("Analyze Game").OnClick(send("analysis"))
	game.Add("Volunteer…").OnClick(send("volunteer"))

	view := m.AddSubmenu("View")
	// The board alone, full screen; macOS's own Enter Full Screen is the
	// whole app's.
	view.Add("Full-Screen Board").OnClick(send("full-view"))
	view.AddSeparator()
	view.AddRole(application.ToggleFullscreen)

	if mac {
		m.AddRole(application.WindowMenu)
	}

	help := m.AddSubmenu("Help")
	help.Add("Macondo Guide").OnClick(send("guide"))
	help.Add("Keyboard Shortcuts").OnClick(send("shortcuts"))
	help.Add("Release Notes").OnClick(send("release-notes"))
	if !mac {
		help.AddSeparator()
		help.Add("About Macondo").OnClick(send("about"))
	}
	return m
}
