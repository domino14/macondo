import { memo, useContext, useMemo } from "react";
import * as THREE from "three";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { Arrow } from "../editor/placement";
import { Clickable } from "./Clickable";
import { cssEm, glyphOnLine, glyphRun } from "./glyphs";
import { at } from "./lagoon";
import { Light, useTint } from "./mono";
import { splitRack, tileFace } from "../tiles";
import { unseenAt } from "./unseen";
import { RackButtons } from "./RackButtons";

// The Woogles style: the board of woogles.io (liwords) in the app's color
// mode, with its default board and tiles. Squares of flat color on a dark grid,
// no bonus labels but the center's star, low tiles with Roboto Mono
// letters, the coordinates in Courier Prime. The colors are liwords'
// (color_modes.scss), as are the sizes: a square there is 34 pixels,
// its letters 0.68 of it (in CSS ems), its points 2.8 times smaller. Drawn as it is
// there from above, without lighting (the board's and the tops' colors are
// exactly liwords'), but for the tiles' sides, which the 3D view shows.

const wooglesDark = {
  grid: "#232323",
  empty: "#313131",
  bonus: {
    DLS: "#6dadc9",
    TLS: "#115d92",
    DWS: "#a9545a",
    TWS: "#6b2125",
    "4WS": "#5f3367",
    "4LS": "#96729e",
  } as Record<string, string>,
  // The center's star, in the triple word's color.
  star: "#6b2125",
  coords: "#ffffff",
  tile: { body: "#baadbb", text: "#313131", blank: "#643e69", blankText: "#baadbb" },
  last: { body: "#fbe5ae", text: "#414141", blank: "#414141", blankText: "#fbe5ae" },
  // A play being placed (liwords' tentative tiles).
  preview: { body: "#b094b3", text: "#313131", blank: "#5d4269", blankText: "#baadbb" },
  // A move that follows it (a sim's reply): liwords has none; its green.
  reply: { body: "#b2e49b", text: "#313131", blank: "#24542d", blankText: "#b2e49b" },
  // The square typed from, and its arrow (the timer's greens).
  selected: "#24542d",
  arrow: "#b2e49b",
};

// liwords' light mode (its default).
const wooglesLight: typeof wooglesDark = {
  grid: "#c3c3c3",
  empty: "#ffffff",
  bonus: {
    DLS: "#b9e7f5",
    TLS: "#3b88ca",
    DWS: "#f6c0c0",
    TWS: "#a92e2e",
    "4WS": "#693072",
    "4LS": "#ac8bb0",
  },
  star: "#a92e2e",
  coords: "#414141",
  tile: { body: "#6b268b", text: "#ffffff", blank: "#cfb7d1", blankText: "#6b268b" },
  last: { body: "#f4b000", text: "#414141", blank: "#414141", blankText: "#f4b000" },
  preview: { body: "#955f9a", text: "#ffffff", blank: "#dec5e4", blankText: "#6b268b" },
  reply: { body: "#449e2d", text: "#ffffff", blank: "#e5ffdf", blankText: "#449e2d" },
  selected: "#e5ffdf",
  arrow: "#449e2d",
};

type Palette = typeof wooglesDark;
export type TileColors = Palette["tile"];

// The colors in the app's color mode.
function useWoogles(): Palette {
  return useContext(Light) ? wooglesLight : wooglesDark;
}

// Colors mixed as Sass mixes them: w of a, the rest of b.
function mix(a: string, b: string, w: number): string {
  const p = (c: string) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return "#" + x.map((v, i) => Math.round(v * w + y[i] * (1 - w)).toString(16).padStart(2, "0")).join("");
}

// The square typed from: liwords' selected square, by its bonus.
function selectedFill(woogles: Palette, b: string): string {
  switch (b) {
    case "TWS":
      return mix(woogles.bonus.TWS, "#ffffff", 0.7);
    case "TLS":
      return mix(woogles.bonus.TLS, "#ffffff", 0.7);
    case "DWS":
      return mix(woogles.bonus.DWS, woogles.selected, 0.6);
    case "4WS":
      return mix(woogles.bonus["4WS"], woogles.selected, 0.6);
    case "DLS":
      return mix(woogles.bonus.DLS, woogles.selected, 0.3);
    case "4LS":
      return mix(woogles.bonus["4LS"], woogles.selected, 0.3);
  }
  return woogles.selected;
}

// A square is 1 (34 pixels in liwords); the grid's lines between squares
// are 2 of those pixels.
const SQUARE = 0.94;
const SLAB = 0.3;
// The tiles: as wide as a square, their corners rounded 7%, low.
const TILE = 1;
const TILE_DEPTH = 0.14;
// liwords' letters are 0.68 of a tile, its points 2.8 times smaller, in
// CSS ems: a three.js typeface's size is 72/100 of one.
const LETTER = 0.68 / cssEm;
const POINTS = 0.68 / 2.8 / cssEm;
// The rack's tiles are liwords' 44 pixels to the board's 34, 4 apart.
const RACK_SCALE = 44 / 34;
const RACK_PITCH = 48 / 34;

// A tile's body: its outline (a rounded square) raised. The caps are the
// geometry's first group, the sides its second.
const bodies = new Map<number, THREE.ExtrudeGeometry>();
function tileBody(size: number): THREE.ExtrudeGeometry {
  let g = bodies.get(size);
  if (!g) {
    const h = size / 2;
    const r = size * 0.07;
    const s = new THREE.Shape();
    s.moveTo(-h + r, -h);
    s.lineTo(h - r, -h);
    s.quadraticCurveTo(h, -h, h, -h + r);
    s.lineTo(h, h - r);
    s.quadraticCurveTo(h, h, h - r, h);
    s.lineTo(-h + r, h);
    s.quadraticCurveTo(-h, h, -h, h - r);
    s.lineTo(-h, -h + r);
    s.quadraticCurveTo(-h, -h, -h + r, -h);
    g = new THREE.ExtrudeGeometry(s, { depth: TILE_DEPTH, bevelEnabled: false, curveSegments: 4 });
    bodies.set(size, g);
  }
  return g;
}

// A blank's disc: 70% of the tile.
const disc = new THREE.CircleGeometry(0.35, 40);

// The center's star: liwords' outlined star (Ant Design's), a ring of a
// five-pointed star.
const star = (() => {
  const points = (outer: number, inner: number) => {
    const p: THREE.Vector2[] = [];
    for (let i = 0; i < 10; i++) {
      const a = Math.PI / 2 + (i * Math.PI) / 5;
      const r = i % 2 ? inner : outer;
      p.push(new THREE.Vector2(r * Math.cos(a), r * Math.sin(a)));
    }
    return p;
  };
  const s = new THREE.Shape(points(0.3, 0.13));
  s.holes.push(new THREE.Path(points(0.235, 0.095).reverse()));
  return new THREE.ShapeGeometry(s);
})();

// The arrow typed letters go from (Ant Design's ArrowRight): a shaft and
// an open head, pointing right.
const arrowShape = (() => {
  const t = 0.035;
  const shaft = new THREE.PlaneGeometry(0.5, 2 * t).translate(0, 0, 0);
  const head = (sign: number) => {
    const g = new THREE.PlaneGeometry(0.26, 2 * t);
    g.translate(-0.13 + t, 0, 0);
    g.rotateZ(sign * (Math.PI / 4));
    g.translate(0.25, 0, 0);
    return g;
  };
  return [shaft, head(1), head(-1)];
})();

// A tile as liwords draws it: a flat-colored top with its letter in the
// middle and its points at the bottom right; a blank's letter on a tilted
// disc, and a blank not yet played (on the rack, unseen) empty. Seen from
// the side, its body in the top's color, lit.
export function WooglesTile({
  x,
  y,
  letter,
  score,
  blank,
  colors,
  size = TILE,
  points = POINTS,
  faded = false,
}: {
  x: number;
  y: number;
  letter: string;
  score: number;
  blank: boolean;
  colors: TileColors;
  size?: number;
  points?: number;
  // A tile drawn at random (the record doesn't know it): see-through.
  faded?: boolean;
}) {
  const tint = useTint();
  // As the Lagoon tiles do: both props always, and new materials when the
  // fade changes (three.js compiles a solid material to ignore opacity).
  const fade = { transparent: faded, opacity: faded ? 0.6 : 1 };
  const k = faded ? "faded" : "solid";
  const face = tileFace(letter).toUpperCase();
  // Tiles of several letters are squeezed across, as liwords does; three
  // (Catalan's L·L) set -1em apart first, each back over the one before.
  const squeeze = face.length >= 3 ? 1 / 1.8 : face.length === 2 ? 1 / 1.5 : 1;
  const letters = (em: number) => (face.length >= 3 ? glyphRun(face, em, "mono", -1, "center") : glyphOnLine(face, em, "mono"));
  const top = TILE_DEPTH + 0.002;
  const s = size / TILE;
  return (
    <group position={[x, y, 0]} scale={[s, s, 1]}>
      <mesh geometry={tileBody(TILE)}>
        <meshBasicMaterial key={"cap" + k} attach="material-0" color={tint(colors.body)} toneMapped={false} {...fade} />
        <meshStandardMaterial key={"side" + k} attach="material-1" color={tint(colors.body)} roughness={0.7} {...fade} />
      </mesh>
      {face === "?" ? null : blank ? (
        <group position={[0, 0, top]} rotation={[0, 0, (10 * Math.PI) / 180]}>
          <mesh geometry={disc}>
            <meshBasicMaterial key={"disc" + k} color={tint(colors.blank)} toneMapped={false} {...fade} />
          </mesh>
          <mesh geometry={letters(LETTER * 0.9)} position={[0, -0.02, 0.002]} scale={[squeeze, 1, 1]}>
            <meshBasicMaterial key={"letter" + k} color={tint(colors.blankText)} toneMapped={false} {...fade} />
          </mesh>
        </group>
      ) : (
        <>
          <mesh geometry={letters(LETTER)} position={[0, 0.03, top]} scale={[squeeze, 1, 1]}>
            <meshBasicMaterial key={"letter" + k} color={tint(colors.text)} toneMapped={false} {...fade} />
          </mesh>
          {score > 0 && (
            <mesh geometry={glyphRun(String(score), points, "mono", -0.13)} position={[0.43, -0.27, top]}>
              <meshBasicMaterial key={"points" + k} color={tint(colors.text)} toneMapped={false} {...fade} />
            </mesh>
          )}
        </>
      )}
    </group>
  );
}

// The board: the grid, its squares and the center's star, the coordinates,
// and the square typed from.
export const WooglesSquares = memo(function WooglesSquares({ bonuses, arrow }: { bonuses: string[][]; arrow: Arrow | null }) {
  const dim = bonuses.length;
  const tint = useTint();
  const woogles = useWoogles();
  const mid = (dim - 1) / 2;
  const sel = arrow && arrow.row < dim && arrow.col < dim ? arrow : null;
  return (
    <group>
      <mesh position={[0, 0, -SLAB / 2 - 0.001]}>
        <boxGeometry args={[dim, dim, SLAB]} />
        <meshBasicMaterial color={tint(woogles.grid)} toneMapped={false} />
      </mesh>
      {bonuses.map((row, r) =>
        row.map((b, c) => {
          const [x, y] = at(r, c, dim);
          const selected = sel && sel.row === r && sel.col === c;
          return (
            <group key={r * dim + c} position={[x, y, 0]}>
              {selected && (
                <mesh position={[0, 0, -0.0005]}>
                  <planeGeometry args={[SQUARE + 0.06, SQUARE + 0.06]} />
                  <meshBasicMaterial color={woogles.arrow} toneMapped={false} />
                </mesh>
              )}
              <mesh>
                <planeGeometry args={selected ? [SQUARE - 0.02, SQUARE - 0.02] : [SQUARE, SQUARE]} />
                <meshBasicMaterial color={tint(selected ? selectedFill(woogles, b) : (woogles.bonus[b] ?? woogles.empty))} toneMapped={false} />
              </mesh>
              {r === mid && c === mid && !selected && (
                <mesh geometry={star} position={[0, 0, 0.002]}>
                  <meshBasicMaterial color={tint(woogles.star)} toneMapped={false} />
                </mesh>
              )}
            </group>
          );
        }),
      )}
      {sel && (
        <group position={[...at(sel.row, sel.col, dim), 0.004]} rotation={[0, 0, sel.down ? -Math.PI / 2 : 0]}>
          {arrowShape.map((g, i) => (
            <mesh key={i} geometry={g}>
              <meshBasicMaterial color={woogles.arrow} toneMapped={false} />
            </mesh>
          ))}
        </group>
      )}
      {bonuses.map((_, i) => {
        const [x, top] = at(0, i, dim);
        const [left, y] = at(i, 0, dim);
        return (
          <group key={"coord" + i}>
            <mesh geometry={glyphOnLine(String.fromCharCode(65 + i), 0.4, "courier")} position={[x, top + 0.85, 0]}>
              <meshBasicMaterial color={woogles.coords} toneMapped={false} />
            </mesh>
            {/* The row numbers are right-aligned, left of the board. */}
            <mesh geometry={glyphOnLine(String(i + 1), 0.4, "courier", 0.004, "right")} position={[left - 0.75, y, 0]}>
              <meshBasicMaterial color={woogles.coords} toneMapped={false} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
});

// The tiles on the board, apart from the play being placed, which changes
// with each key: the last play's in liwords' second color.
export const WooglesTiles = memo(function WooglesTiles({ tiles, last, dim }: { tiles: Tile[]; last: Set<number>; dim: number }) {
  const woogles = useWoogles();
  return (
    <>
      {tiles.map((t) => {
        const [x, y] = at(t.row, t.col, dim);
        return (
          <WooglesTile
            key={t.row * dim + t.col}
            x={x}
            y={y}
            letter={t.letter}
            blank={t.blank}
            score={t.score}
            colors={last.has(t.row * dim + t.col) ? woogles.last : woogles.tile}
          />
        );
      })}
    </>
  );
});

// The rack's buttons, either side of it, as liwords has them.
function WooglesRackButtons({ rack, dim }: { rack: string; dim: number }) {
  const y = -(dim / 2 + 1.35);
  const x = (Math.max(RACK_SLOTS, splitRack(rack).length) * RACK_PITCH) / 2 + 0.6;
  return <RackButtons left={[-x, y, 0.2]} right={[x, y, 0.2]} />;
}

// The rack below the board: liwords' bigger rack tiles in a row, centered,
// on nothing (its rack is the page). The row's whole width is clickable,
// tiles or not.
const RACK_SLOTS = 7;
export function WooglesRack({
  rack,
  faded = 0,
  dim,
  scores,
  onTile,
}: {
  rack: string;
  // How many of the rack's last tiles were drawn at random, shown faded.
  faded?: number;
  dim: number;
  scores: Map<string, number>;
  onTile?: (letter: string) => void;
}) {
  const letters = useMemo(() => splitRack(rack), [rack]);
  const woogles = useWoogles();
  const y = -(dim / 2 + 1.35);
  const x = (i: number) => (i - (letters.length - 1) / 2) * RACK_PITCH;
  return (
    <group position={[0, y, 0]}>
      <mesh position={[0, 0, 0.001]}>
        <planeGeometry args={[Math.max(RACK_SLOTS, letters.length) * RACK_PITCH, RACK_PITCH]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
      {letters.map((l, i) => (
        <Clickable key={i} onClick={onTile && (() => onTile(l))}>
          <WooglesTile
            x={x(i)}
            y={0}
            letter={l}
            blank={l === "?"}
            score={scores.get(l) ?? 0}
            colors={woogles.tile}
            size={RACK_SCALE}
            points={0.243}
            faded={i >= letters.length - faded}
          />
        </Clickable>
      ))}
    </group>
  );
}

// The unseen tiles beside the board (the full view), a little smaller.
export function WooglesUnseen({ tiles, dim, scores }: { tiles: string[]; dim: number; scores: Map<string, number> }) {
  const x0 = dim / 2 + 1.2;
  const woogles = useWoogles();
  return (
    <>
      {tiles.map((l, i) => {
        const [x, y] = unseenAt(i, x0, dim);
        return <WooglesTile key={i} x={x} y={y} letter={l} blank={l === "?"} score={scores.get(l) ?? 0} colors={woogles.tile} size={0.85} />;
      })}
    </>
  );
}

export function WooglesScene({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  rackFaded = 0,
  scores,
  onRack,
  onRackTile,
  reply = [],
  unseen = [],
  arrow = null,
  rackButtons = false,
}: {
  bonuses: string[][];
  tiles: Tile[];
  last: Set<number>;
  preview: Tile[];
  rack: string;
  rackFaded?: number;
  scores: Map<string, number>;
  onRack?: () => void;
  onRackTile?: (letter: string) => void;
  reply?: Tile[];
  unseen?: string[];
  arrow?: Arrow | null;
  rackButtons?: boolean;
}) {
  const dim = bonuses.length;
  const woogles = useWoogles();
  const placed = (ts: Tile[], colors: TileColors, key: string) =>
    ts.map((t) => {
      const [x, y] = at(t.row, t.col, dim);
      return <WooglesTile key={key + (t.row * dim + t.col)} x={x} y={y} letter={t.letter} blank={t.blank} score={t.score} colors={colors} />;
    });
  return (
    <>
      {/* For the tiles' sides alone: the rest is drawn unlit. */}
      <ambientLight intensity={1.2} />
      <directionalLight position={[6, 10, 24]} intensity={1.4} />
      <WooglesSquares bonuses={bonuses} arrow={arrow} />
      <WooglesTiles tiles={tiles} last={last} dim={dim} />
      {placed(preview, woogles.preview, "p")}
      {placed(reply, woogles.reply, "r")}
      <Clickable onClick={onRack}>
        <WooglesRack rack={rack} faded={rackFaded} dim={dim} scores={scores} onTile={onRackTile} />
      </Clickable>
      {rackButtons && <WooglesRackButtons rack={rack} dim={dim} />}
      <WooglesUnseen tiles={unseen} dim={dim} scores={scores} />
    </>
  );
}
