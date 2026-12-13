// Whether the app runs on a phone-sized screen (read once: a phone doesn't
// become a desktop), and the side drawers' size there: the whole width.
export const isPhone = typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches;

export const drawerSize = (desktop: number) => (isPhone ? "100%" : desktop);
