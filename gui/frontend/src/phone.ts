// Whether the app runs on a phone-sized screen (read once: a phone doesn't
// become a desktop), and the side drawers' size there: the whole width.
export const isPhone = typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches;

export const drawerSize = (desktop: number) => (isPhone ? "100%" : desktop);

// Whether the app is the analysis board in a browser (src/web), not the
// desktop app: its Go side is the page's (web/boot.ts sets macondoBridge
// before the app is loaded).
export const isWeb = typeof window !== "undefined" && "macondoBridge" in window;

// Whether it runs on a Mac, and the modifier its shortcuts are shown
// with there and elsewhere (Ctrl+O, ⌘O).
export const isMac = typeof navigator !== "undefined" && /Mac/.test(navigator.userAgent);
export const mod = isMac ? "⌘" : "Ctrl+";
