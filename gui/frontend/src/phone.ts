// Whether the app runs on a phone-sized screen (read once: a phone doesn't
// become a desktop), and the side drawers' size there: the whole width.
export const isPhone = typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches;

export const drawerSize = (desktop: number) => (isPhone ? "100%" : desktop);

// Whether the app is the analysis board in a browser (src/web), not the
// desktop app: its Go side is the page's (web/boot.ts). Set by the build
// (vite.web.config.ts), not read from the page, which modules imported
// during boot would read too soon.
export const isWeb = __MACONDO_WEB__;

// How the app saves a game: in a browser it keeps it there, every line of
// it (the Library's saved games: gui/saved.go); the desktop app writes a
// GCG file of a line of it. The one switch: the store's saveGame reads it,
// and what's shown for saving says it with saveLabel.
export const savesInBrowser = isWeb;
export const saveLabel = savesInBrowser ? "Save" : "Save as GCG";

// Whether it runs on a Mac, and the modifier its shortcuts are shown
// with there and elsewhere (Ctrl+O, ⌘O).
export const isMac = typeof navigator !== "undefined" && /Mac/.test(navigator.userAgent);
export const mod = isMac ? "⌘" : "Ctrl+";
// shiftMod is mod with Shift (Ctrl+Shift+S, ⇧⌘S).
export const shiftMod = isMac ? "⇧⌘" : "Ctrl+Shift+";

// fileName is a path's last part: the file, as a label shows it.
export const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;
