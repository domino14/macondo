//go:build !js

package main

import (
	"runtime"

	"github.com/wailsapp/wails/v3/pkg/application"
)

// The app's menus, on macOS: what its toolbar does, where a Mac's apps
// keep it (File > Open…, Save…), and the menus every Mac app has. Each of
// the app's own items sends a "menu" event naming its action, which the
// frontend takes as a click on the matching button (App.tsx). Windows and
// Linux keep the window as it is, the toolbar's buttons there: a menu bar
// would sit inside it.

// menuActions are the actions a menu item sends, as the frontend reads
// them.
var menuActions = []string{
	"about", "settings",
	"open", "library", "find-games", "new-game", "save-gcg", "copy-cgp",
	"analysis", "volunteer", "full-view",
	"guide", "shortcuts", "release-notes",
}

func init() {
	application.RegisterEvent[string]("menu")
	application.RegisterEvent[string]("open-file")
}

// setMenu gives the app its menus, on macOS.
func setMenu(app *application.App) {
	if runtime.GOOS != "darwin" {
		return
	}
	app.Menu.SetApplicationMenu(appMenu(app))
}

// appMenu is the menu bar.
func appMenu(app *application.App) *application.Menu {
	send := func(action string) func(*application.Context) {
		return func(*application.Context) { app.Event.Emit("menu", action) }
	}
	m := application.NewMenu()

	mac := m.AddSubmenu("Macondo")
	mac.Add("About Macondo").OnClick(send("about"))
	mac.AddSeparator()
	mac.Add("Settings…").SetAccelerator("CmdOrCtrl+,").OnClick(send("settings"))
	mac.AddSeparator()
	mac.AddRole(application.ServicesMenu)
	mac.AddSeparator()
	mac.AddRole(application.Hide)
	mac.AddRole(application.HideOthers)
	mac.AddRole(application.UnHide)
	mac.AddSeparator()
	mac.AddRole(application.Quit)

	file := m.AddSubmenu("File")
	file.Add("New Game…").SetAccelerator("CmdOrCtrl+N").OnClick(send("new-game"))
	file.Add("Open…").SetAccelerator("CmdOrCtrl+O").OnClick(send("open"))
	file.Add("Library").SetAccelerator("CmdOrCtrl+L").OnClick(send("library"))
	file.Add("Find Games…").OnClick(send("find-games"))
	file.AddSeparator()
	file.Add("Save as GCG…").SetAccelerator("CmdOrCtrl+S").OnClick(send("save-gcg"))
	file.Add("Copy Position as CGP").SetAccelerator("CmdOrCtrl+Shift+C").OnClick(send("copy-cgp"))
	file.AddSeparator()
	file.AddRole(application.CloseWindow)

	m.AddRole(application.EditMenu)

	game := m.AddSubmenu("Game")
	game.Add("Game Analysis").OnClick(send("analysis"))
	game.Add("Volunteer…").OnClick(send("volunteer"))

	view := m.AddSubmenu("View")
	view.Add("Full View").OnClick(send("full-view"))
	view.AddSeparator()
	view.AddRole(application.ToggleFullscreen)

	m.AddRole(application.WindowMenu)

	help := m.AddSubmenu("Help")
	help.Add("The Guide").OnClick(send("guide"))
	help.Add("Keyboard Shortcuts").OnClick(send("shortcuts"))
	help.Add("Release Notes").OnClick(send("release-notes"))
	return m
}
