// The Woogles style: the board drawn in the page (a CSS grid), not in 3D,
// and the board of browsers without WebGL. It is Woogles' board:
// liwords' markup and class names, styled by liwords' own styles
// (woogles.css, made by gui/web/woogles-styles.mjs), in the app's color
// mode, and in the player's board and tile styles where it is Woogles'
// analysis board (look.ts).
// The same props as Board's that it can show.
import "@fontsource/roboto-mono/400.css";
import "@fontsource/mulish/800.css";
import "@fontsource/courier-prime/400.css";
import "./woogles.css";
import "./FlatBoard.css";
import { memo, useEffect, useMemo, useRef } from "react";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { Arrow } from "../editor/placement";
import type { Heat } from "./Board";
import { lookClasses, useBoardLook } from "./look";
import { RecallButton, ShuffleButton } from "./RackButtons";
import { type From, makingWay, setSpace, useDrag } from "./drag";
import { GAP } from "../editor/rack";
import { type Mark, markColors } from "./ScoreMark";
import { UNSEEN_COLS, UNSEEN_PITCH, unseenTiles } from "./unseen";
import { choiceMark, playedTile, splitRack, tileFace } from "../tiles";
import { bonusWords } from "./colors";

// Macondo's bonus names -> liwords' classes (board_space.tsx); their
// labels are bonusWords'.
const bonusClass: Record<string, string> = { DLS: "2LS", TLS: "3LS", DWS: "2WS", TWS: "3WS", "4LS": "4LS", "4WS": "4WS" };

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

// antd's outlined icons (MIT), as liwords draws them on its squares.
const icons = {
  star: "M908.1 353.1l-253.9-36.9L540.7 86.1c-3.1-6.3-8.2-11.4-14.5-14.5-15.8-7.8-35-1.3-42.9 14.5L369.8 316.2l-253.9 36.9c-7 1-13.4 4.3-18.3 9.3a32.05 32.05 0 00.6 45.3l183.7 179.1-43.4 252.9a31.95 31.95 0 0046.4 33.7L512 754l227.1 119.4c6.2 3.3 13.4 4.4 20.3 3.2 17.4-3 29.1-19.5 26.1-36.9l-43.4-252.9 183.7-179.1c5-4.9 8.3-11.3 9.3-18.3 2.7-17.5-9.5-33.7-27-36.3zM664.8 561.6l36.1 210.3L512 672.7 323.1 772l36.1-210.3-152.8-149L417.6 382 512 190.7 606.4 382l211.2 30.7-152.8 148.9z",
  right:
    "M869 487.8L491.2 159.9c-2.9-2.5-6.6-3.9-10.5-3.9h-88.5c-7.4 0-10.8 9.2-5.2 14l350.2 304H152c-4.4 0-8 3.6-8 8v60c0 4.4 3.6 8 8 8h585.1L386.9 854c-5.6 4.9-2.2 14 5.2 14h91.5c1.9 0 3.8-.7 5.2-2L869 536.2a32.07 32.07 0 000-48.4z",
  down: "M862 465.3h-81c-4.6 0-9 2-12.1 5.5L550 723.1V160c0-4.4-3.6-8-8-8h-60c-4.4 0-8 3.6-8 8v563.1L255.1 470.8c-3-3.5-7.4-5.5-12.1-5.5h-81c-6.8 0-10.5 8.1-6 13.2L487.9 861a31.96 31.96 0 0048.3 0L868 478.5c4.5-5.2.8-13.2-6-13.2z",
};

function Icon({ d, name }: { d: string; name: string }) {
  return (
    <span className={`anticon anticon-${name}${name === "star" ? " center-square" : ""}`}>
      <svg viewBox="64 64 896 896" width="1em" height="1em" fill="currentColor" aria-hidden>
        <path d={d} />
      </svg>
    </span>
  );
}

// A rack tile's size, and from one to the next, in squares (FlatBoard.css).
const RACK_TILE = 44 / 34;
const RACK_PITCH = RACK_TILE + 0.12;

type Kind = "played" | "last" | "preview" | "reply";

// A tile, as liwords' Tile draws it: the letter (a played blank's in its
// circle; one not played yet, on a rack or unseen, is an empty tile, as on
// Woogles), the score, the last play's in the second color, a play being
// shown tentative.
const FlatTile = memo(function FlatTile({ letter, blank, score, kind }: { letter: string; blank: boolean; score?: number; kind: Kind }) {
  const cls = [
    "tile",
    kind === "last" && "second-color",
    (kind === "preview" || kind === "reply") && "tentative",
    kind === "reply" && "reply",
    blank && "blank",
  ]
    .filter(Boolean)
    .join(" ");
  // Drawn as its face: [CH] as CH, OMGNums' ?5 (a blank played as 5) as
  // 5 and ⊕ as +.
  const face = letter ? tileFace(letter).toUpperCase() : "";
  // A choice tile played (OMGNums' ± as +) has the choice tile's face in
  // its top corner, so it isn't taken for the tile it's played as.
  const mark = choiceMark(letter);
  return (
    <div className={cls} data-length={face.length || 1}>
      <p className="rune">
        <span>{face || "\u00a0"}</span>
      </p>
      {mark && <p className="point-value choice-mark" data-length={mark.length}>
          {mark}
        </p>}
      {!blank && !!score && <p className="point-value">{score}</p>}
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
  unseen = null,
  rackButtons = false,
  onGrab,
  grabPlaced = false,
  mark = null,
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
  onRackTile?: (letter: string, place?: number) => void;
  heat?: Heat | null;
  reply?: Tile[];
  // The unseen tiles, by letter, laid beside the board (the full view).
  unseen?: Record<string, number | undefined> | null;
  // The rack's buttons (take back, shuffle) at its ends.
  rackButtons?: boolean;
  onGrab?: (from: From, e: PointerEvent) => void;
  grabPlaced?: boolean;
  mark?: Mark | null;
}) {
  const look = useBoardLook();
  const dim = bonuses.length;
  const scores = useMemo(() => new Map(alphabet.map((a) => [a.letter, a.score])), [alphabet]);
  const cells = useMemo(() => {
    const out: ({ t: Tile; kind: Kind } | null)[] = new Array(dim * dim).fill(null);
    const lastSet = new Set(last.map(([r, c]) => r * dim + c));
    for (const t of tiles)
      out[t.row * dim + t.col] = {
        t,
        kind: lastSet.has(t.row * dim + t.col) ? "last" : "played",
      };
    for (const t of preview) out[t.row * dim + t.col] = { t, kind: "preview" };
    for (const t of reply) out[t.row * dim + t.col] = { t, kind: "reply" };
    return out;
  }, [tiles, preview, reply, last, dim]);
  // As written ([CH]), as the alphabet and onRackTile have them.
  const rackTiles = useMemo(() => splitRack(rack), [rack]);
  const shownUnseen = useMemo(() => (unseen ? unseenTiles(alphabet, unseen) : []), [alphabet, unseen]);
  // The unseen tiles' area, in squares: their columns and a gap before.
  const side = unseen ? UNSEEN_COLS * UNSEEN_PITCH + 0.6 : 0;
  const cols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const center = (dim - 1) / 2;
  const root = useRef<HTMLDivElement>(null);
  const spaces = useRef<HTMLDivElement>(null);
  const rackRef = useRef<HTMLDivElement>(null);
  const grabs = !!onGrab;
  // Where the squares and the rack are on the page, for a drag.
  useEffect(() => {
    if (!grabs) return;
    return setSpace({
      square: (x, y) => {
        const r = spaces.current!.getBoundingClientRect();
        const col = Math.floor(((x - r.left) / r.width) * dim);
        const row = Math.floor(((y - r.top) / r.height) * dim);
        return row >= 0 && col >= 0 && row < dim && col < dim ? { row, col } : null;
      },
      rack: (count) => {
        const r = rackRef.current!.getBoundingClientRect();
        const pitch = (spaces.current!.getBoundingClientRect().width / dim) * RACK_PITCH;
        return { origin: { x: (r.left + r.right) / 2 - (pitch * (count - 1)) / 2, y: (r.top + r.bottom) / 2 }, step: { x: pitch, y: 0 } };
      },
    });
  }, [grabs, dim]);
  // The drag, as far as the board itself shows it (Floating follows the
  // pointer): the tile it's of, and the place it would take on the rack.
  const from = useDrag((s) => (grabs && s.drag ? s.drag.from : null));
  useDrag((s) => (s.drag?.over?.on === "rack" ? s.drag.over.slot : null));
  // The places the rack's tiles move to, to make way.
  const drag = useDrag.getState().drag;
  const places = from && drag ? makingWay(rackTiles, drag) : null;
  return (
    <div
      ref={root}
      className={lookClasses(look) + " flat-board"}
      style={{
        ["--dim" as string]: dim,
        // One square: the board and its labels fit both ways, with the rack below
        // (the size is the room inside the padding).
        ["--bsq" as string]: `min(calc(100cqw / ${dim + 0.8 + side}), calc(100cqh / ${dim + 2.4}))`,
      }}
    >
      <div className="flat-main">
        <div className="flat-frame">
          <div />
          <div className="flat-coords flat-cols">
            {Array.from({ length: dim }, (_, c) => (
              <p key={c} className="coord-label">
                {cols[c]}
              </p>
            ))}
          </div>
          <div className="flat-coords flat-rows">
            {Array.from({ length: dim }, (_, r) => (
              <p key={r} className="coord-label">
                {r + 1}
              </p>
            ))}
          </div>
          <div className="board-spaces-container">
            <div className="board-spaces" ref={spaces}>
              {bonuses.map((row, r) =>
                row.map((b, c) => {
                  const i = r * dim + c;
                  const [cls, bonusText] = [bonusClass[b] ?? "none", bonusWords(b)];
                  const sel = !!arrow && arrow.row === r && arrow.col === c && !cells[i];
                  const f = heat && heat.dim === dim && heat.max > 0 ? heat.counts[i] / heat.max : 0;
                  const start = r === center && c === center;
                  return (
                    <div
                      key={i}
                      className={`board-space bonus-${cls}${sel ? " selected" : ""}`}
                      onClick={onSquare ? () => onSquare(r, c) : undefined}
                      style={onSquare ? { cursor: "pointer" } : undefined}
                    >
                      {start ? <Icon d={icons.star} name="star" /> : bonusText && <p className="bonus-label">{bonusText}</p>}
                      {sel && <Icon d={arrow!.down ? icons.down : icons.right} name={arrow!.down ? "arrow-down" : "arrow-right"} />}
                      {f > 0 && !cells[i] && <div className="flat-heat" style={{ background: heatColor(f) }} />}
                    </div>
                  );
                }),
              )}
            </div>
            <div className="tiles">
              {cells.map((cell, i) =>
                cell ? (
                  <div
                    key={i}
                    className={onGrab && grabPlaced && cell.kind === "preview" ? "flat-grab" : undefined}
                    style={from && "row" in from && from.row * dim + from.col === i ? { visibility: "hidden" } : undefined}
                    onPointerDown={onGrab && grabPlaced && cell.kind === "preview" ? (e) => onGrab({ row: cell.t.row, col: cell.t.col }, e.nativeEvent) : undefined}
                    onClick={onSquare && grabPlaced && cell.kind === "preview" ? () => onSquare(cell.t.row, cell.t.col) : undefined}
                  >
                    <FlatTile
                      letter={cell.t.letter === "?" ? "" : cell.t.letter}
                      blank={cell.t.blank}
                      score={cell.t.blank ? 0 : scores.get(playedTile(cell.t.letter).letter)}
                      kind={cell.kind}
                    />
                  </div>
                ) : (
                  <div key={i} />
                ),
              )}
            </div>
            {mark && (
              <div
                className="flat-score"
                style={{ left: `calc(var(--bsq) * ${mark.col})`, top: `calc(var(--bsq) * ${mark.row})`, background: markColors[look.dark ? "dark" : "light"].bg, color: markColors[look.dark ? "dark" : "light"].text }}
              >
                {mark.score}
              </div>
            )}
          </div>
        </div>
        {unseen && (
          <div className="flat-unseen">
            {shownUnseen.map((l, i) => (
              <FlatTile key={i} letter={l === "?" ? "" : l} blank={false} score={scores.get(l)} kind="played" />
            ))}
          </div>
        )}
      </div>
      <div className="flat-rackrow">
        {rackButtons ? <RecallButton /> : <span />}
        <div className="flat-rack" ref={rackRef} onClick={onRack} style={onRack ? { cursor: "pointer" } : undefined}>
          {rackTiles.map((l, i) =>
            l === GAP ? (
              <div key={i} className="flat-gap" />
            ) : (
              <div
                key={i}
                className={onGrab ? "flat-grab" : undefined}
                onPointerDown={onGrab ? (e) => onGrab({ rack: i }, e.nativeEvent) : undefined}
                onClick={
                  onRackTile
                    ? (e) => {
                        e.stopPropagation();
                        onRackTile(l, i);
                      }
                    : undefined
                }
                style={{
                  opacity: i >= rackTiles.length - rackFaded ? 0.45 : 1,
                  cursor: onRackTile ? "pointer" : undefined,
                  transform: from ? `translateX(calc(var(--bsq) * ${(places ? places[i] - i : 0) * RACK_PITCH}))` : undefined,
                  transition: from ? undefined : "none",
                  visibility: from && "rack" in from && from.rack === i ? "hidden" : undefined,
                }}
              >
                <FlatTile letter={l === "?" ? "" : l} blank={false} score={scores.get(l)} kind="played" />
              </div>
            ),
          )}
        </div>
        {rackButtons ? <ShuffleButton /> : <span />}
      </div>
      {from && <Floating root={root} spaces={spaces} dim={dim} />}
    </div>
  );
}

// The tile dragged, as liwords shows it: under the pointer, or on the
// square it's over.
function Floating({ root, spaces, dim }: { root: React.RefObject<HTMLDivElement | null>; spaces: React.RefObject<HTMLDivElement | null>; dim: number }) {
  const drag = useDrag((s) => s.drag);
  if (!drag || !root.current || !spaces.current) return null;
  const o = root.current.getBoundingClientRect();
  const b = spaces.current.getBoundingClientRect();
  const sq = b.width / dim;
  const over = drag.over?.on === "square" ? drag.over : null;
  const size = over ? sq : sq * RACK_TILE;
  const [x, y] = over ? [b.left + over.col * sq, b.top + over.row * sq] : [drag.x - size / 2, drag.y - size / 2];
  return (
    <div className="flat-floating" style={{ left: x - o.left, top: y - o.top, width: size, height: size, ["--sq" as string]: `${size}px` }}>
      <FlatTile letter={drag.letter === "?" ? "" : drag.letter} blank={drag.blank && drag.letter !== "?"} score={drag.score} kind="preview" />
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
