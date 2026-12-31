// A search's results as the overlay shows them: the same few columns for
// a sim, a pre-endgame and an endgame.
import type { EndgameUpdate, PegUpdate, SimUpdate } from "../../../bindings/github.com/domino14/macondo/gui/models";
import { splitMove } from "../../panels/MoveCells";
import { winText } from "../../simText";

export type Row = {
  key: string;
  rank: string;
  coords: string;
  word: string;
  score: string;
  // The columns after the score, as Results.columns heads them.
  values: string[];
  played: boolean;
  dim: boolean;
};

export type Results = { status: string; running: boolean; columns: string[]; rows: Row[]; summary: string };

const signed = (n: number, digits = 0) => (n > 0 ? "+" : "") + n.toFixed(digits);
const count = (n: number) => n.toLocaleString("en-US", { maximumFractionDigits: 1 });

// A move's text, for telling whether two are the same: a record's
// exchange is "exch ABC", the engine's "(exch BCA)".
export function moveKey(text: string): string {
  const t = text.trim().replace(/^\(|\)$/g, "").trim();
  const exch = /^exch\s+(.*)$/i.exec(t);
  if (exch) return "exch " + [...exch[1]].sort().join("");
  return /^pass$/i.test(t) ? "pass" : t.replace(/\s+/g, " ");
}

// The first n rows, and the move played after them where it ranks lower.
function top(rows: Row[], n: number): Row[] {
  const played = rows.findIndex((r) => r.played);
  if (played < n) return rows.slice(0, n);
  return [...rows.slice(0, Math.max(1, n - 1)), rows[played]];
}

type Named = { move: string; score: number; siu: string };
function row(m: Named, rank: number, played: string | null, values: string[], dim = false): Row {
  const [coords, word] = splitMove(m.move);
  return { key: m.siu, rank: String(rank), coords, word: word.replace(/^\(|\)$/g, coords ? "$&" : ""), score: String(m.score), values, played: played !== null && moveKey(m.move) === played, dim };
}

export function simResults(u: SimUpdate, n: number, played: string | null): Results {
  const plays = u.plays ?? [];
  const rollouts = u.rollouts || plays.reduce((a, p) => a + p.iters, 0);
  const rows = plays.filter((p) => p.iters > 0 || p.exact).map((p, i) => row(p.move, i + 1, played, [winText(p.win), signed(p.equity, 1)]));
  return {
    status: `Sim${rollouts ? ` · ${count(rollouts)} rollouts` : ""}`,
    running: u.running,
    columns: ["Win %", "Equity"],
    rows: top(rows, n),
    summary: "",
  };
}

// peg's plays are those last sent: a progress report comes without them.
export function pegResults(u: PegUpdate, n: number, played: string | null): Results {
  const rows = (u.plays ?? [])
    .map((p, i) => ({ p, i, orders: p.wins + p.draws + p.losses }))
    .filter(({ p, orders }) => orders > 0 && (!p.cut || p.pinned))
    .map(({ p, i, orders }) =>
      row(p.move, i + 1, played, p.cut ? ["cut off", ""] : [`${count(p.points)}/${count(orders)}`, p.hasSpread ? signed(p.spread, 1) : ""], p.cut),
    );
  return {
    status: `Pre-endgame · ${u.inBag} in the bag`,
    running: u.running,
    columns: [u.model === "practical" ? "Wins" : "Sure wins", "Spread"],
    rows: top(rows, n),
    summary: "",
  };
}

// The best line, a move a row, and how the game ends along it.
export function endgameResults(u: EndgameUpdate, n: number, played: string | null, names: string[]): Results {
  const best = u.best;
  const [me, them] = names;
  const result = (spread: number) => (spread === 0 ? "a tie" : `${spread > 0 ? me : them} by ${Math.abs(spread)}`);
  const rows = (best?.steps ?? []).slice(0, n).map((s, i) => ({
    ...row({ ...s.move, siu: `${i} ${s.move.siu}` }, i + 1, i === 0 ? played : null, [names[s.player] ?? ""]),
  }));
  let summary = "";
  if (best) {
    summary = `${best.exact ? "Best play" : "Best so far"}: ${result(u.spread + best.spread)}`;
    const made = (u.others ?? []).find((l) => l.played);
    if (made?.steps[0] && !best.played) summary += ` · Played ${made.steps[0].move.move.trim()}: ${result(u.spread + made.spread)}`;
  }
  return { status: best?.exact && !u.running ? "Endgame · solved" : `Endgame${best ? ` · depth ${best.depth}` : ""}`, running: u.running, columns: [""], rows, summary };
}
