//go:build js

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path"
	"strings"
	"syscall/js"

	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/webhost"
)

// The page's side of the app's dealings with its window (host_desktop.go
// has the desktop's): main_js.go's macondoHost.

func hostEmit(name string, data ...any) {
	var payload any
	if len(data) == 1 {
		payload = data[0]
	} else if len(data) > 1 {
		payload = data
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return
	}
	hostObj.Call("emit", name, string(b))
}

// pick asks the page for files: it writes them into its file system and
// gives their paths.
func pick(title string, filters [][2]string, multiple bool) ([]string, error) {
	var accept []string
	anyFile := false
	for _, f := range filters {
		for _, p := range strings.Split(f[1], ";") {
			// "*" is any file: no accept list at all.
			anyFile = anyFile || p == "*"
			accept = append(accept, strings.TrimPrefix(p, "*"))
		}
	}
	if anyFile {
		accept = nil
	}
	done := make(chan []string, 1)
	var cb js.Func
	cb = js.FuncOf(func(_ js.Value, args []js.Value) any {
		defer cb.Release()
		var paths []string
		if len(args) > 0 && args[0].Type() == js.TypeObject {
			for i := range args[0].Length() {
				paths = append(paths, args[0].Index(i).String())
			}
		}
		done <- paths
		return nil
	})
	hostObj.Call("pickFiles", title, strings.Join(accept, ","), multiple, cb)
	return <-done, nil
}

func hostOpenFile(title string, filters [][2]string) (string, error) {
	paths, err := pick(title, filters, false)
	if err != nil || len(paths) == 0 {
		return "", err
	}
	return paths[0], nil
}

func hostOpenFiles(title string, filters [][2]string) ([]string, error) {
	return pick(title, filters, true)
}

// hostOpenFolder: a browser picks files, not folders; the games chosen
// stand for the folder.
func hostOpenFolder(title string) (string, error) {
	paths, err := pick(title, [][2]string{{"Games", "*.gcg"}}, true)
	if err != nil || len(paths) == 0 {
		return "", err
	}
	return path.Dir(paths[0]), nil
}

// hostSaveFile: a file written under /downloads is handed to the user as
// a download when it is closed (the page's file system does it).
func hostSaveFile(name, _ string, _ [2]string) (string, error) {
	return "/downloads/" + path.Base(name), nil
}

// keepsGames: the board saves games in the page's IndexedDB, its "games"
// records (saved.go). Variables, as the desktop's are.
const gamesRecords = "games"

var (
	keepsGames     = true
	hostSavedGames = func() ([]string, error) { return webhost.Records(gamesRecords) }
	hostKeepGame   = func(id, record string) error { return webhost.Put(gamesRecords, id, record) }
	hostForgetGame = func(id string) error { return webhost.Delete(gamesRecords, id) }
)

// hostEngineFile gives the engine, in its worker, a file of the page's
// (a word list picked, under /uploads) to read at path.
func hostEngineFile(path string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	bytes := js.Global().Get("Uint8Array").New(len(b))
	js.CopyBytesToJS(bytes, b)
	hostObj.Call("engineFile", path, bytes)
	return nil
}

func hostClipboard(text string) bool {
	hostObj.Call("clipboard", text)
	return true
}

// hostWooglesMe is whoever is logged in to Woogles, the page's site (""
// for no one, or when Woogles can't say).
func hostWooglesMe() string {
	me, err := gamesource.WooglesMe()
	if err != nil {
		return ""
	}
	return me
}

// hostQuit: the page stays; the frontend is told.
func hostQuit() {}

// goneNote is what a game reopened from the library's copy says. A file
// the user picked lasts until the page reloads, so its copy is the
// game from then on, as expected.
func goneNote(source string) string {
	if strings.HasPrefix(source, "/uploads/") {
		return fmt.Sprintf("The library's copy of %s, kept with its analysis (a page keeps a file picked on this device only until it reloads). Save it as a GCG to keep it elsewhere.", path.Base(source))
	}
	return fmt.Sprintf("%s can't be read now: this is the copy the library kept with its analysis.", source)
}
