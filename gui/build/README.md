# Icons and desktop files

- `appicon.svg`: the app's icon, a yellow butterfly on a wooden tile,
  with an M where the score goes. It is also the docs site's picture and
  icon (`docs/assets/macondo.svg`).
  It is the source of the others.
- `appicon.png`: the icon at 1024 px. The app embeds it (the About box,
  and the window icon where the system takes one from the app).
- `windows/icon.ico`: 16 to 256 px, for the Windows executable.
- `windows/macondo.exe.manifest` and `windows/info.json`: the Windows
  program's manifest (per-monitor DPI, the common controls' look) and its
  description. With the icon they make `rsrc_windows_*.syso` in `gui/`,
  which Go links into the Windows program: Explorer and the taskbar show
  its icon, and the app's window takes it (Wails looks for icon 3).
- `darwin/icon.icns`: for the macOS app bundle.
- `linux/io.github.domino14.macondo.desktop`: the desktop entry, with
  `@EXEC@` for the program's path. Its name is the app's application ID
  (`ApplicationID` in `main.go`), which is how Linux desktops match the
  app's windows to their name and icon. A package installs it with the
  SVG as `icons/hicolor/scalable/apps/io.github.domino14.macondo.svg`;
  otherwise the app writes both under `~/.local/share` when it starts.

After changing the SVG, make the others again (in `gui/`):

    magick -background none -density 800 build/appicon.svg -resize 1024x1024 -depth 8 PNG32:build/appicon.png
    wails3 generate icons -input build/appicon.png -windowsfilename build/windows/icon.ico -macfilename build/darwin/icon.icns

and after changing the icon, the manifest or the info, the resources:

    for a in amd64 arm64; do wails3 generate syso -arch $a -icon build/windows/icon.ico -manifest build/windows/macondo.exe.manifest -info build/windows/info.json -out rsrc_windows_$a.syso; done
