# Icons and desktop files

- `appicon.svg`: the app's icon, a yellow butterfly landing on an M tile.
  It is the source of the others.
- `appicon.png`: the icon at 1024 px. The app embeds it (the About box,
  and the window icon where the system takes one from the app).
- `windows/icon.ico`: 16 to 256 px, for the Windows executable.
- `darwin/icon.icns`: for the macOS app bundle.
- `linux/io.github.domino14.Macondo.desktop`: the desktop entry. Its name is the
  app's application ID (`ApplicationID` in `main.go`), which is how Linux
  desktops match the app's windows to their name and icon. `make
  macondo_gui_desktop` installs it with the SVG icon under
  `~/.local/share`.

After changing the SVG, make the others again (in `gui/`):

    magick -background none -density 800 build/appicon.svg -resize 1024x1024 -depth 8 PNG32:build/appicon.png
    wails3 generate icons -input build/appicon.png -windowsfilename build/windows/icon.ico -macfilename build/darwin/icon.icns
