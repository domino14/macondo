// The board drawn in the page (a CSS grid), without WebGL: for browsers
// that have none, and phones, where it is lighter and its squares are the
// page's own (tapped, sized and read by the browser). Woogles' colors; the
// same props as Board's that it can show.
import { memo, useMemo } from "react";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { Arrow } from "../editor/placement";
import { woogles } from "./woogles";
import type { Heat } from "./Board";

const bonusLabel: Record<string, string> = { DLS: "2L", TLS: "3L", DWS: "2W", TWS: "3W", "4WS": "4W", "4LS": "4L" };

type Look = { body: string; text: string; blank: string; blankText: string };

function heatColor(f: number): string {
  // Yellow to orange to red, as the 3D board's.
  const stops = [
    [255, 224, 102],
    [255, 140, 26],
    [232, 34, 45],
  ];
  const t = f < 0.5 ? f * 2 : (f - 0.5) * 2;
  const [a, b] = f < 0.5 ? [stops[0], stops[1]] : [stops[1], stops[2]];
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * t));
  return `rgba(${c[0]},${c[1]},${c[2]},${0.25 + 0.6 * f})`;
}

const FlatTile = memo(function FlatTile({ letter, blank, score, look }: { letter: string; blank: boolean; score?: number; look: Look }) {
  return (
    <div
      style={{
        position: "absolute",
        inset: "6%",
        borderRadius: "12%",
        background: blank ? look.blank : look.body,
        color: blank ? look.blankText : look.text,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontWeight: 700,
        fontSize: "calc(var(--sq) * 0.58)",
        fontFamily: "system-ui, sans-serif",
        lineHeight: 1,
        userSelect: "none",
      }}
    >
      {letter.toUpperCase()}
      {!blank && score !== undefined && score > 0 && (
        <span style={{ position: "absolute", right: "8%", bottom: "4%", fontSize: "calc(var(--sq) * 0.24)", fontWeight: 600 }}>{score}</span>
      )}
    </div>
  );
});

export function FlatBoard({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  rackFaded = 0,
  alphabet,
  arrow = null,
  onSquare,
  onRack,
  onRackTile,
  heat = null,
  reply = [],
}: {
  bonuses: string[][];
  tiles: Tile[];
  last: [number, number][];
  preview: Tile[];
  rack: string;
  rackFaded?: number;
  alphabet: { letter: string; score: number }[];
  arrow?: Arrow | null;
  onSquare?: (row: number, col: number) => void;
  onRack?: () => void;
  onRackTile?: (letter: string) => void;
  heat?: Heat | null;
  reply?: Tile[];
}) {
  const dim = bonuses.length;
  const scores = useMemo(() => new Map(alphabet.map((a) => [a.letter, a.score])), [alphabet]);
  const cells = useMemo(() => {
    const out: ({ t: Tile; look: Look } | null)[] = new Array(dim * dim).fill(null);
    const lastSet = new Set(last.map(([r, c]) => r * dim + c));
    for (const t of tiles) out[t.row * dim + t.col] = { t, look: lastSet.has(t.row * dim + t.col) ? woogles.last : woogles.tile };
    for (const t of preview) out[t.row * dim + t.col] = { t, look: woogles.preview };
    for (const t of reply) out[t.row * dim + t.col] = { t, look: woogles.reply };
    return out;
  }, [tiles, preview, reply, last, dim]);
  const rackTiles = useMemo(() => {
    const out: string[] = [];
    for (let i = 0; i < rack.length; i++) {
      // A multi-letter tile is written in brackets ([CH]).
      if (rack[i] === "[") {
        const j = rack.indexOf("]", i);
        out.push(rack.slice(i + 1, j));
        i = j;
      } else out.push(rack[i]);
    }
    return out;
  }, [rack]);
  const cols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: 8,
        padding: 6,
        boxSizing: "border-box",
        // One square: the board and its labels fit both ways, with the rack below.
        ["--sq" as string]: `min(calc((100cqw - 12px) / ${dim + 1}), calc((100cqh - 12px) / ${dim + 2.6}))`,
        containerType: "size",
      }}
    >
      <div style={{ display: "grid", gridTemplateColumns: `calc(var(--sq) * 0.6) repeat(${dim}, var(--sq))`, gridAutoRows: "var(--sq)", background: woogles.grid, gap: 1, padding: 1 }}>
        <div />
        {Array.from({ length: dim }, (_, c) => (
          <div key={"c" + c} style={{ color: "#aaa", fontSize: "calc(var(--sq) * 0.32)", display: "flex", alignItems: "end", justifyContent: "center", height: "calc(var(--sq) * 0.6)", alignSelf: "end" }}>
            {cols[c]}
          </div>
        ))}
        {bonuses.map((row, r) => [
          <div key={"r" + r} style={{ color: "#aaa", fontSize: "calc(var(--sq) * 0.32)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            {r + 1}
          </div>,
          ...row.map((b, c) => {
            const i = r * dim + c;
            const cell = cells[i];
            const sel = arrow && arrow.row === r && arrow.col === c;
            const f = heat && heat.dim === dim && heat.max > 0 ? heat.counts[i] / heat.max : 0;
            const center = r === (dim - 1) / 2 && c === (dim - 1) / 2;
            return (
              <div
                key={i}
                onClick={onSquare ? () => onSquare(r, c) : undefined}
                style={{
                  position: "relative",
                  background: sel ? woogles.selected : woogles.bonus[b] ?? woogles.empty,
                  cursor: onSquare ? "pointer" : undefined,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "rgba(255,255,255,0.55)",
                  fontSize: "calc(var(--sq) * 0.3)",
                  fontFamily: "system-ui, sans-serif",
                }}
              >
                {!cell && (sel ? <span style={{ color: woogles.arrow, fontSize: "calc(var(--sq) * 0.6)" }}>{arrow!.down ? "↓" : "→"}</span> : center ? "★" : bonusLabel[b] ?? "")}
                {cell && <FlatTile letter={cell.t.letter} blank={cell.t.blank} score={cell.t.blank ? 0 : scores.get(cell.t.letter.toUpperCase())} look={cell.look} />}
                {f > 0 && <div style={{ position: "absolute", inset: 0, background: heatColor(f), pointerEvents: "none" }} />}
              </div>
            );
          }),
        ])}
      </div>
      <div
        onClick={onRack}
        style={{ display: "flex", gap: 3, minHeight: "calc(var(--sq) * 1.3)", cursor: onRack ? "pointer" : undefined }}
      >
        {rackTiles.map((l, i) => (
          <div
            key={i}
            onClick={
              onRackTile
                ? (e) => {
                    e.stopPropagation();
                    onRackTile(l);
                  }
                : undefined
            }
            style={{ position: "relative", width: "calc(var(--sq) * 1.3)", height: "calc(var(--sq) * 1.3)", opacity: i >= rackTiles.length - rackFaded ? 0.45 : 1, ["--sq" as string]: "calc(min(calc((100cqw - 12px) / " + (dim + 1) + "), calc((100cqh - 12px) / " + (dim + 2.6) + ")) * 1.3)" }}
          >
            <FlatTile letter={l === "?" ? "" : l} blank={l === "?"} score={scores.get(l)} look={woogles.tile} />
          </div>
        ))}
      </div>
    </div>
  );
}

let webgl: boolean | null = null;

/** Whether the browser can draw the 3D board. */
export function hasWebGL(): boolean {
  if (webgl === null) {
    try {
      const c = document.createElement("canvas");
      webgl = !!(c.getContext("webgl2") || c.getContext("webgl"));
    } catch {
      webgl = false;
    }
  }
  return webgl;
}
