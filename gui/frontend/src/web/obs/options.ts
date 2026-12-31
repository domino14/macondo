// The overlay's options, all in its address (an OBS browser source has
// nothing else): what it follows, when it shows an analysis, and its look,
// named as Woogles' other OBS sources name theirs.
//
//   source    what to follow, as Woogles' OBS addresses have it:
//             user/<username>/<stream slot>, slot/<broadcast>/<slot> or
//             game/<annotated game's id>
//   view      analysis: the plays; live_win_pct: only who's favored, as a
//             bar with each player's win %
//   win       1 puts that bar over the plays too
//   layout    vertical or horizontal: how live_win_pct's bar runs
//   color1, color2  the players' colors in the bar, the first to play first
//   show      live: the position on the board, as soon as the rack is in;
//             after: the last move's position, once the move is made
//   rows      plays (an endgame's moves) shown
//   time      seconds a search may take (0: until it's done)
//   threads   the engine's threads (read by boot.ts; 4 unless it says)
//   rack      0 hides the rack
//   bg, color, size, font, bold, padding

export type Options = {
  events: string; // the address of the source's events
  gameID: string; // the game followed, of a game/ source
  after: boolean;
  plays: boolean; // the plays are shown
  win: boolean; // the bar is
  vertical: boolean;
  colors: string[];
  rows: number;
  time: number;
  rack: boolean;
  bg: string;
  color: string;
  size: number;
  font: string;
  bold: boolean;
  padding: number;
};

function eventsOf(source: string): { events: string; gameID: string } {
  const parts = source.split("/").filter(Boolean);
  const [kind, ...rest] = parts;
  const path = rest.map(encodeURIComponent).join("/");
  if (kind === "game" && rest.length === 1) return { events: `/api/annotations/obs/game/${path}/events`, gameID: rest[0] };
  if (kind === "user" && rest.length === 2) return { events: `/api/annotations/obs/user/${path}/events`, gameID: "" };
  if (kind === "slot" && rest.length === 2) return { events: `/api/broadcasts/obs/${path}/events`, gameID: "" };
  throw new Error("This address needs a source: source=user/<username>/<slot>, slot/<broadcast>/<slot> or game/<game id>");
}

// A number of the address between lo and hi, or the default.
function num(q: URLSearchParams, name: string, def: number, lo: number, hi: number): number {
  const s = q.get(name);
  const v = Number(s);
  return s === null || s === "" || !Number.isFinite(v) ? def : Math.min(hi, Math.max(lo, v));
}

export function readOptions(search: string): Options {
  const q = new URLSearchParams(search);
  const plays = q.get("view") !== "live_win_pct";
  return {
    ...eventsOf(q.get("source") ?? ""),
    after: q.get("show") === "after",
    plays,
    win: !plays || q.get("win") === "1",
    vertical: !plays && q.get("layout") !== "horizontal",
    colors: [q.get("color1") || "#2f74d0", q.get("color2") || "#e8812a"],
    rows: Math.round(num(q, "rows", 5, 1, 20)),
    time: num(q, "time", 60, 0, 3600),
    rack: q.get("rack") !== "0",
    bg: q.get("bg") || "#ffffff",
    color: q.get("color") || "#000000",
    size: num(q, "size", 24, 8, 200),
    font: q.get("font") || "'Courier New', monospace",
    bold: q.get("bold") !== "0",
    padding: num(q, "padding", 8, 0, 100),
  };
}
