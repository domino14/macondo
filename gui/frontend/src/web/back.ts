// Where the page that opened the analysis board asked to be taken back to:
// the query's back, a path on the board's own site (Woogles' game room it
// was opened from, say). Another site's address isn't taken, so a link to
// the board can't send someone elsewhere. null if there's none.
export function backTo(): string | null {
  if (typeof window === "undefined") return null;
  const back = new URLSearchParams(window.location.search).get("back");
  if (!back || !back.startsWith("/") || back.startsWith("//") || back.startsWith("/\\")) return null;
  try {
    const u = new URL(back, window.location.origin);
    return u.origin === window.location.origin ? u.pathname + u.search + u.hash : null;
  } catch {
    return null;
  }
}
