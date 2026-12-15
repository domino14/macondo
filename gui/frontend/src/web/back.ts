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

// The board's way back, with its button's label: to the page that asked
// (back=, "Back to game"); else, on Woogles, to the Woogles page it was
// opened from (the referrer, a page of this site but the board's own and
// /analysis/<id>, which only sends the browser back here), or Woogles'
// home ("Back to Woogles"). null elsewhere.
export function backLink(woogles: boolean): { href: string; label: string } | null {
  const back = backTo();
  if (back) return { href: back, label: "Back to game" };
  if (!woogles || typeof window === "undefined") return null;
  let href = "/";
  try {
    const r = document.referrer ? new URL(document.referrer) : null;
    if (r && r.origin === window.location.origin && !/^\/(analysis-board|analysis)\//.test(r.pathname)) href = r.pathname + r.search + r.hash;
  } catch {
    // No referrer to read: Woogles' home.
  }
  return { href, label: "Back to Woogles" };
}
