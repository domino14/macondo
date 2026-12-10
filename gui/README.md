# Macondo's desktop app

The GUI of `zigcore/GUI.md`: a [Wails 3](https://v3.wails.io) app, its
own Go module beside Macondo's (so Wails and its C dependencies stay out of
the shell, the bot and the release builds). The Go side (`*.go`) holds the
games and drives the engine through Macondo's packages; the frontend
(`frontend/`, React, Mantine, react-three-fiber) draws and asks.

## Building

Needs Node, and on Linux GTK 4 and WebKitGTK 6.0 (Arch: `webkitgtk-6.0`;
Debian and Ubuntu: `libgtk-4-dev libwebkitgtk-6.0-dev`). From the
repository's root:

```
make
bin/macondo-gui
```

(`make macondo_zig macondo_gui` builds just the engine and the app.)

The app finds `macondo-zig` beside it, or where `zig-engine` (or
`MACONDO_ZIG_ENGINE`) says, and the data where `data-path` says, else in
a Macondo data folder beside it (as a release unpacks; in a checkout, the
checkout's `data/`), else in the per-user data directory, never in the
folder it was started from (`datapath.go`). Without letter distributions
there it says so when it starts, and to unzip it first when it runs from
inside its zip.

On Linux the app adds itself, with its name and icon, to the desktop's
menus when it starts (`desktop_linux.go`): the desktop matches the app's
windows to an entry named by the app's ID (`io.github.domino14.macondo`),
and without one they show a generic icon. A package installs the entry
instead (`build/linux/`), and then the app writes none. The icons are in
`build/`.

## Developing

The frontend with hot reload, the app on it (a build without the
`production` tag reads the frontend from `FRONTEND_DEVSERVER_URL`):

```
cd gui/frontend && npm install && npm run dev
cd gui && FRONTEND_DEVSERVER_URL=http://127.0.0.1:9245 go run .
```

After changing a service's methods or types, regenerate the TypeScript
bindings in `frontend/bindings` (committed, so a build doesn't need the
CLI):

```
go install github.com/wailsapp/wails/v3/cmd/wails3@v3.1.0
cd gui && wails3 generate bindings -ts -d frontend/bindings
```

`go test .` here needs the engine (`MACONDO_ZIG_ENGINE`) and the data
(`MACONDO_DATA_PATH`).
