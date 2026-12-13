// Whether the app runs on a phone-sized screen (read once: a phone doesn't
// become a desktop), and the side drawers' size there: the whole width.
export const isPhone = typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches;

export const drawerSize = (desktop: number) => (isPhone ? "100%" : desktop);

// Whether the app is the analysis board in a browser (src/web), not the
// desktop app: its Go side is the page's (web/boot.ts sets macondoBridge
// before the app is loaded).
export const isWeb = typeof window !== "undefined" && "macondoBridge" in window;
