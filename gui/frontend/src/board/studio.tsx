import { memo, useEffect, useMemo } from "react";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";
import { HDRLoader } from "three/examples/jsm/loaders/HDRLoader.js";
import studio from "./assets/studio_small_09_1k.hdr?url";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { glyph } from "./glyphs";
import { bonusLabel } from "./colors";
import { RoundedBox } from "@react-three/drei";
import { choiceMark, splitRack, tileFace } from "../tiles";
import { RackButtons } from "./RackButtons";
import { Clickable } from "./Clickable";
import { type From, draggedFrom, useDrag } from "./drag";
import { Grabbable, RackEnds, useFloating, useRackTiles } from "./drag3d";
import { unseenAt } from "./unseen";
import { useTint } from "./mono";
import { normalMaps } from "./textures";
import { useApp } from "../store";

// The Studio style (it was "classic"): liwords' 3D board
// (board3d/scene.ts), itself a port of macondo render's template, lit by a
// photo studio: the look to render pictures in. Its units are kept: the
// board is 75 wide whatever its size, a square 75 / dim; the caller scales
// the whole group by 1 / square, so that a square is 1 as in the other
// styles.

export const tileColors: Record<string, { hex: number; text: number }> = {
  orange: { hex: 0xff6b35, text: 0x000000 },
  yellow: { hex: 0xffa500, text: 0x000000 },
  pink: { hex: 0xff69b4, text: 0x000000 },
  red: { hex: 0xe53935, text: 0xffffff },
  blue: { hex: 0x1976d2, text: 0xffffff },
  black: { hex: 0x2c2c2c, text: 0xffffff },
  white: { hex: 0xe8e4da, text: 0x000000 }, // ivory: pure white vanished on the squares
};

export const boardColors: Record<string, number> = {
  jade: 0x00ffbd,
  teal: 0x00897b,
  blue: 0x2196f3,
  purple: 0x9c27b0,
  green: 0x4caf50,
  yellow: 0xf0c000,
  red: 0xc62828,
  slate: 0x455a64,
};

const bonusColors: Record<string, number> = {
  TWS: 0xcc5555,
  DWS: 0xff9999,
  TLS: 0x5566cc,
  DLS: 0x4eb7e1,
  "4WS": 0x22ff22,
  "4LS": 0x99ff99,
};


const WIDTH = 75;
const BOARD_THICKNESS = 2;
const GRID_HEIGHT = 1;
const SURFACE = BOARD_THICKNESS / 2 + GRID_HEIGHT; // the squares' top
// A tile's rounded edge, and how dark its sides and edge are beside its
// face (a fraction of the face's lightness): together they set a tile off
// from the squares, which white tiles otherwise blend into.
const bevel = { size: 0.25, thickness: 0.2 };
const EDGE = 0.6;
// The coordinates' size, a square being 1.
const COORD = 0.32;
const RACK = { height: 3, width: 50, depth: 7, y: -38, z: 2 };
// The rack lying flat, for the top-down view: its middle's height (y), and
// its depth.
const FLAT_RACK = { y: -43, depth: 8, height: 1.6 };

// Normal maps' strengths.
const grain = {
  tile: new THREE.Vector2(0.3, 0.3),
  board: new THREE.Vector2(0.12, 0.12),
  wood: new THREE.Vector2(0.5, 0.5),
  table: new THREE.Vector2(0.35, 0.35),
};

export const squareSize = (dim: number) => WIDTH / dim;
// The squares' top, a square being 1.
export const surface = (dim: number) => SURFACE / squareSize(dim);

function labelColor(board: number): number {
  const r = (board >> 16) & 0xff,
    g = (board >> 8) & 0xff,
    b = board & 0xff;
  return r * 0.299 + g * 0.587 + b * 0.114 > 128 ? 0x222222 : 0xffffff;
}

// A tile's body: a rounded rectangle extruded, with a bevel; its corner at
// the origin, its face at z = depth - bevel.thickness.
const tileGeometries = new Map<number, { geometry: THREE.ExtrudeGeometry; width: number; height: number; depth: number }>();
function tileGeometry(S: number) {
  let t = tileGeometries.get(S);
  if (!t) {
    const depth = (1.5 * 15) / (WIDTH / S);
    const width = S - 0.75 - 2 * bevel.size;
    const height = S - 0.25 - 2 * bevel.size;
    const radius = Math.max(0.1, 0.5 - bevel.size);
    const shape = new THREE.Shape();
    shape.moveTo(radius, 0);
    shape.lineTo(width - radius, 0);
    shape.quadraticCurveTo(width, 0, width, radius);
    shape.lineTo(width, height - radius);
    shape.quadraticCurveTo(width, height, width - radius, height);
    shape.lineTo(radius, height);
    shape.quadraticCurveTo(0, height, 0, height - radius);
    shape.lineTo(0, radius);
    shape.quadraticCurveTo(0, 0, radius, 0);
    const geometry = new THREE.ExtrudeGeometry(shape, {
      steps: 1,
      depth: depth - 2 * bevel.thickness,
      bevelEnabled: true,
      bevelThickness: bevel.thickness,
      bevelSize: bevel.size,
      bevelSegments: 3,
    });
    t = { geometry, width, height, depth };
    tileGeometries.set(S, t);
  }
  return t;
}

export type Highlight = "last" | "preview" | "reply" | null;

// A play being shown (a move picked in a list, tiles being placed): its
// own color, whatever the tiles' color, its letters dark or light as reads
// best on it; a blank in it is pale, its letter the play's color.
export const previewTile = { hex: 0x7c4dff, blankHex: 0xd1c4e9, blankText: 0x4527a0 };
// A move that follows it (a reply in a sim's details), on top of it.
export const replyTile = { hex: 0x00897b, blankHex: 0xb2dfdb, blankText: 0x00695c };

// The last play's tiles are a shade of the tiles' color, as in liwords'
// 2D board: darker, or a little lighter for tiles too dark to darken
// (black ones a dark gray: lighter, they read as another color). (A glow
// lightened red and blue tiles to pastel and didn't show on white ones.)
function shade(hex: number): number {
  const c = new THREE.Color(hex);
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  c.setHSL(hsl.h, hsl.s, hsl.l < 0.25 ? hsl.l + 0.1 : hsl.l * 0.62);
  return c.getHex();
}

function darker(hex: number, factor: number): number {
  const c = new THREE.Color(hex);
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  c.setHSL(hsl.h, hsl.s, hsl.l * factor);
  return c.getHex();
}

const StudioTile = memo(function StudioTile({
  S,
  letter,
  score,
  blank,
  tileColor,
  highlight = null,
  faded = false,
}: {
  S: number;
  letter: string;
  score: number;
  blank: boolean;
  tileColor: string;
  highlight?: Highlight;
  // A tile drawn at random (the record doesn't know it): see-through.
  faded?: boolean;
}) {
  // A tile drawn at random is see-through. Both props always (R3F sets a
  // material prop taken away to 0, which hides the tile), and a material
  // made anew when the tile changes (the key): three.js compiles a solid
  // material's shader to ignore opacity, and R3F doesn't recompile it.
  const fade = { transparent: faded, opacity: faded ? 0.6 : 1 };
  const fadeKey = faded ? "faded" : "solid";
  const { geometry, width, height, depth } = tileGeometry(S);
  const config = tileColors[tileColor] ?? tileColors.orange;
  const maps = normalMaps();
  const shown = tileFace(letter).toUpperCase();
  // A choice tile played (OMGNums' ± as +) has the choice tile's face in
  // its top corner, opposite the score.
  const mark = choiceMark(letter);
  const size = shown.length === 1 ? Math.min(2.6, width * 0.6) : shown.length === 2 ? Math.min(2.0, width * 0.45) : Math.min(1.6, width * 0.35);
  const tint = useTint();
  const lit = highlight === "preview" ? previewTile : highlight === "reply" ? replyTile : null;
  const last = highlight === "last";
  const hex = lit ? (blank ? lit.blankHex : lit.hex) : tint(last ? shade(config.hex) : config.hex);
  const text = lit
    ? blank
      ? lit.blankText
      : labelColor(hex)
    : blank
      ? tint(tileColor === "red" || tileColor === "pink" ? 0x0000ff : 0xff0000)
      : config.text;
  const face = depth - bevel.thickness + 0.07;
  return (
    <group>
      <mesh geometry={geometry} castShadow receiveShadow>
        {[hex, darker(hex, EDGE)].map((c, i) => (
          <meshPhysicalMaterial
            key={`${i}-${fadeKey}`}
            attach={`material-${i}`}
            color={c}
            roughness={0.55}
            clearcoat={0.25}
            clearcoatRoughness={0.3}
            normalMap={maps.tile}
            normalScale={grain.tile}
            envMapIntensity={1.5}
            {...fade}
          />
        ))}
      </mesh>
      <mesh geometry={glyph(shown, size, 0.1, "regular")} position={[width * 0.42, height * 0.47, face]} castShadow>
        <meshBasicMaterial key={fadeKey} color={text} {...fade} />
      </mesh>
      {mark && (
        <mesh geometry={glyph(mark, S * (mark.length > 1 ? 0.23 : 0.36), 0.1, "regular")} position={[width * 0.17, height * 0.8, face]}>
          <meshBasicMaterial key={fadeKey} color={text} {...fade} />
        </mesh>
      )}
      {!blank && score > 0 && (
        <mesh geometry={glyph(String(score), S * 0.2, 0.1, "regular")} position={[width * (score >= 10 ? 0.78 : 0.83), height * 0.16, face]}>
          <meshBasicMaterial key={fadeKey} color={text} {...fade} />
        </mesh>
      )}
    </group>
  );
});

// The board: its round base, raised squares with walls between them, the
// bonus labels and the coordinates.
const StudioBoard = memo(function StudioBoard({ bonuses, boardColor }: { bonuses: string[][]; boardColor: string }) {
  const dim = bonuses.length;
  const S = squareSize(dim);
  const offset = (dim * S) / 2 - S / 2;
  const tint = useTint();
  const board = tint(boardColors[boardColor] ?? boardColors.jade);
  const label = labelColor(board);
  const labels = !useApp((s) => s.look.hideLabels);
  const maps = normalMaps();
  const wall = { thickness: S * 0.05, height: S * 0.11 };
  const lines = Array.from({ length: dim + 1 }, (_, k) => -offset - S / 2 + k * S);
  return (
    <group>
      <mesh rotation={[Math.PI / 2, 0, 0]} receiveShadow>
        <cylinderGeometry args={[55, 55, BOARD_THICKNESS, 96]} />
        <meshPhysicalMaterial
          color={board}
          roughness={0.35}
          metalness={0.05}
          clearcoat={0.5}
          clearcoatRoughness={0.2}
          normalMap={maps.board}
          normalScale={grain.board}
          envMapIntensity={0.9}
        />
      </mesh>
      {bonuses.map((row, r) =>
        row.map((b, c) => {
          const x = c * S - offset;
          const y = (dim - 1 - r) * S - offset;
          return (
            <group key={r * dim + c} position={[x, y, 0]}>
              <mesh position={[0, 0, BOARD_THICKNESS / 2 + GRID_HEIGHT / 2]} receiveShadow>
                <boxGeometry args={[S, S, GRID_HEIGHT]} />
                <meshStandardMaterial color={tint(bonusColors[b] ?? 0xffffff)} roughness={0.8} envMapIntensity={0.5} />
              </mesh>
              {labels && bonusLabel(b) && (
                <mesh geometry={glyph(bonusLabel(b)!, S * 0.28, 0.02, "regular")} position={[0, 0, SURFACE + 0.02]}>
                  <meshBasicMaterial color={label} />
                </mesh>
              )}
            </group>
          );
        }),
      )}
      {lines.map((p, k) => (
        <group key={"wall" + k}>
          <mesh position={[0, p, SURFACE]}>
            <boxGeometry args={[dim * S + wall.thickness, wall.thickness, wall.height]} />
            <meshBasicMaterial color={0x444444} />
          </mesh>
          <mesh position={[p, 0, SURFACE]}>
            <boxGeometry args={[wall.thickness, dim * S + wall.thickness, wall.height]} />
            <meshBasicMaterial color={0x444444} />
          </mesh>
        </group>
      ))}
      {bonuses.map((_, i) => {
        const row = glyph(String(i + 1), S * COORD, 0.05, "regular");
        // The row numbers are right-aligned, just left of the squares.
        const right = -offset - S / 2 - S * 0.14;
        return (
          <group key={"coord" + i}>
            <mesh geometry={glyph(String.fromCharCode(65 + i), S * COORD, 0.05, "regular")} position={[i * S - offset, offset + S * 0.95, BOARD_THICKNESS / 2 + 0.03]}>
              <meshBasicMaterial color={label} />
            </mesh>
            <mesh geometry={row} position={[right - row.boundingBox!.max.x, (dim - 1 - i) * S - offset, BOARD_THICKNESS / 2 + 0.03]}>
              <meshBasicMaterial color={label} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
});

// The rack's profile (macondo's createRack): a ledge the tiles lean on.
function rackParams() {
  const { height, depth } = RACK;
  const height2 = height * 0.3;
  const depth1 = 0.16 * depth;
  const depth2 = 0.4 * depth;
  const depth3 = 0.8 * depth;
  const radius1 = 0.015 * depth;
  const radius2 = 0.16 * depth;
  const slope = (height - radius1 - height2) / (depth2 + radius1 - depth3);
  return { height2, depth1, depth2, depth3, radius1, radius2, slope };
}

let rackGeometry: THREE.ExtrudeGeometry | null = null;
function rackBody(): THREE.ExtrudeGeometry {
  if (!rackGeometry) {
    const { height, width, depth } = RACK;
    const { height2, depth1, depth2, depth3, radius1, radius2 } = rackParams();
    const shape = new THREE.Shape();
    shape.moveTo(radius1, 0);
    shape.lineTo(depth - radius1, 0);
    shape.quadraticCurveTo(depth, 0, depth, radius1);
    shape.lineTo(depth, height2);
    const cx = (depth + depth3) / 2;
    shape.bezierCurveTo(cx, height2 + radius2, cx, height2, depth3, height2);
    shape.lineTo(depth2 + radius1, height - radius1);
    shape.quadraticCurveTo(depth2, height, depth2 - radius1, height);
    shape.lineTo(depth1 + radius1, height);
    shape.quadraticCurveTo(depth1, height, depth1 - radius1, height - radius1);
    shape.lineTo(0, height2);
    shape.lineTo(0, radius1);
    shape.quadraticCurveTo(0, 0, radius1, 0);
    rackGeometry = new THREE.ExtrudeGeometry(shape, { steps: 1, depth: width, bevelEnabled: false });
  }
  return rackGeometry;
}

function StudioRack({
  rack,
  faded = 0,
  S,
  scores,
  tileColor,
  onTile,
  onGrab,
}: {
  rack: string;
  faded?: number;
  S: number;
  scores: Map<string, number>;
  tileColor: string;
  onTile?: (letter: string, place?: number) => void;
  onGrab?: (from: From, e: PointerEvent) => void;
}) {
  const letters = useMemo(() => splitRack(rack), [rack]);
  const maps = normalMaps();
  const tint = useTint();
  const { slope, height2, depth3 } = rackParams();
  const shown = useRackTiles(letters);
  const x = (i: number) => -RACK.width / 2 + 2 * S + i * (S - 0.6);
  // The tiles lean back on the ledge, their bottom-back bevel on it.
  const theta = -Math.atan(slope);
  const tileY = RACK.y - depth3 + bevel.size * Math.cos(theta) - bevel.thickness * Math.sin(theta);
  const tileZ = RACK.z + height2 + bevel.size * Math.sin(theta) + bevel.thickness * Math.cos(theta);
  return (
    <group>
      <mesh geometry={rackBody()} position={[RACK.width / 2, RACK.y, RACK.z]} rotation={[Math.PI / 2, (3 * Math.PI) / 2, 0]} castShadow receiveShadow>
        <meshPhysicalMaterial
          color={tint(0xc8a850)}
          roughness={0.45}
          clearcoat={0.2}
          clearcoatRoughness={0.35}
          normalMap={maps.wood}
          normalScale={grain.wood}
          envMapIntensity={0.9}
        />
      </mesh>
      <group position={[0, tileY, tileZ]} rotation={[theta, 0, 0]}>
        <RackEnds last={6} at={(i) => [x(i) + (S - 0.75) / 2 - bevel.size, (S - 0.25) / 2 - bevel.size, 0]} />
        {shown.map(({ letter: l, i, at, held }) => (
          <group key={i ?? "held"} position={[x(at), 0, held ? 1 : 0]}>
            <Clickable onClick={onTile && (() => onTile(l, i ?? undefined))}>
              <Grabbable onGrab={onGrab && i !== null ? (e) => onGrab({ rack: i }, e) : undefined}>
                <StudioTile S={S} letter={l} blank={l === "?"} score={scores.get(l) ?? 0} tileColor={tileColor} faded={i !== null && i >= letters.length - faded} />
              </Grabbable>
            </Clickable>
          </group>
        ))}
      </group>
    </group>
  );
}

// The rack's buttons, either side of it: the flat rack's (the top-down
// view's) or the standing one's.
function StudioRackButtons({ rack, S, flat }: { rack: string; S: number; flat: boolean }) {
  if (flat) {
    const x = (Math.max(7, splitRack(rack).length) * (S + 0.3) + 3.4) / 2 + S * 0.7;
    const z = BOARD_THICKNESS / 2 + FLAT_RACK.height;
    return <RackButtons left={[-x, FLAT_RACK.y, z]} right={[x, FLAT_RACK.y, z]} />;
  }
  const x = RACK.width / 2 + S * 0.7;
  const y = RACK.y - RACK.depth / 2;
  const z = RACK.z + RACK.height / 2;
  return <RackButtons left={[-x, y, z]} right={[x, y, z]} />;
}

// The rack lying flat below the board, for the top-down view, where the
// standing rack is seen edge on: a wooden tray with a slot for each of the
// seven tiles a rack holds, the tiles lying in them.
function StudioFlatRack({
  rack,
  faded = 0,
  S,
  scores,
  tileColor,
  onTile,
  onGrab,
}: {
  rack: string;
  faded?: number;
  S: number;
  scores: Map<string, number>;
  tileColor: string;
  onTile?: (letter: string, place?: number) => void;
  onGrab?: (from: From, e: PointerEvent) => void;
}) {
  const letters = useMemo(() => splitRack(rack), [rack]);
  const maps = normalMaps();
  const tint = useTint();
  const slots = Math.max(7, letters.length);
  const pitch = S + 0.3;
  const shown = useRackTiles(letters);
  const { height, depth, y } = FLAT_RACK;
  const base = BOARD_THICKNESS / 2;
  const tray = base + height;
  const x = (i: number) => (i - (slots - 1) / 2) * pitch;
  return (
    <group>
      <RoundedBox args={[slots * pitch + 3.4, depth, height]} radius={0.6} smoothness={4} position={[0, y, base + height / 2]} castShadow receiveShadow>
        <meshPhysicalMaterial
          color={tint(0xc8a850)}
          roughness={0.45}
          clearcoat={0.2}
          clearcoatRoughness={0.35}
          normalMap={maps.wood}
          normalScale={grain.wood}
          envMapIntensity={0.9}
        />
      </RoundedBox>
      {Array.from({ length: slots }, (_, i) => (
        <RoundedBox key={i} args={[S - 0.3, S, 0.3]} radius={0.12} smoothness={2} position={[x(i), y, tray - 0.1]} receiveShadow>
          <meshStandardMaterial color={tint(0x8a6d2c)} roughness={0.8} envMapIntensity={0.5} />
        </RoundedBox>
      ))}
      <RackEnds last={slots - 1} at={(i) => [x(i), y, tray]} />
      {shown.map(({ letter: l, i, at, held }) => (
        <group key={i ?? "held"} position={[x(at) - S / 2 + 0.375 + bevel.size, y - S / 2 + 0.125 + bevel.size, tray + (held ? 1 : 0)]}>
          <Clickable onClick={onTile && (() => onTile(l, i ?? undefined))}>
            <Grabbable onGrab={onGrab && i !== null ? (e) => onGrab({ rack: i }, e) : undefined}>
              <StudioTile S={S} letter={l} blank={l === "?"} score={scores.get(l) ?? 0} tileColor={tileColor} faded={i !== null && i >= letters.length - faded} />
            </Grabbable>
          </Clickable>
        </group>
      ))}
    </group>
  );
}

const Table = memo(function Table() {
  const maps = normalMaps();
  const tint = useTint();
  return (
    <mesh position={[0, 0, -BOARD_THICKNESS / 2 - 2]} receiveShadow>
      {/* Wide enough for the full view, the unseen tiles beside the board. */}
      <boxGeometry args={[360, 210, 4]} />
      <meshPhysicalMaterial
        color={tint(0x8b4513)}
        roughness={0.6}
        clearcoat={0.15}
        clearcoatRoughness={0.4}
        normalMap={maps.table}
        normalScale={grain.table}
        envMapIntensity={0.7}
      />
    </mesh>
  );
});

// The lighting: macondo's lights, and the studio its tiles and board
// reflect (an HDR image, as in liwords and macondo render). The studio
// matters: a brighter one (three's RoomEnvironment) washes dark tiles out.
export function StudioLights() {
  const { gl, scene, invalidate } = useThree();
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    let env: THREE.Texture | null = null;
    let live = true;
    new HDRLoader().load(studio, (hdr) => {
      if (!live) return;
      env = pmrem.fromEquirectangular(hdr).texture;
      hdr.dispose();
      scene.environment = env;
      invalidate();
    });
    const exposure = gl.toneMappingExposure;
    gl.toneMappingExposure = 1.2;
    invalidate();
    return () => {
      live = false;
      scene.environment = null;
      env?.dispose();
      pmrem.dispose();
      gl.toneMappingExposure = exposure;
    };
  }, [gl, scene, invalidate]);
  return (
    <>
      <ambientLight intensity={1.2} />
      <directionalLight
        position={[10, 20, 10]}
        intensity={0.5}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-20}
        shadow-camera-right={20}
        shadow-camera-top={20}
        shadow-camera-bottom={-20}
        shadow-camera-far={100}
        shadow-bias={-0.0001}
      />
      <directionalLight position={[-6, 10, -6]} intensity={0.3} />
      <pointLight position={[0, 4, 6]} intensity={0.3} color={0xfff8e7} />
    </>
  );
}

export function StudioScene({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  rackFaded = 0,
  scores,
  tileColor,
  boardColor,
  flatRack,
  onRack,
  onRackTile,
  reply = [],
  unseen = [],
  rackButtons = false,
  onGrab,
  grabPlaced = false,
}: {
  bonuses: string[][];
  tiles: Tile[];
  last: Set<number>;
  preview: Tile[];
  rack: string;
  rackFaded?: number;
  scores: Map<string, number>;
  unseen?: string[];
  tileColor: string;
  boardColor: string;
  flatRack: boolean;
  onRack?: () => void;
  onRackTile?: (letter: string, place?: number) => void;
  reply?: Tile[];
  rackButtons?: boolean;
  onGrab?: (from: From, e: PointerEvent) => void;
  grabPlaced?: boolean;
}) {
  const dim = bonuses.length;
  const S = squareSize(dim);
  const from = useDrag((s) => (onGrab && s.drag && "row" in s.drag.from ? s.drag : null));
  return (
    <group scale={1 / S}>
      <Table />
      <StudioBoard bonuses={bonuses} boardColor={boardColor} />
      <StudioTiles tiles={tiles} last={last} dim={dim} tileColor={tileColor} />
      <StudioUnseen tiles={unseen} dim={dim} scores={scores} tileColor={tileColor} />
      {preview.map((t) =>
        draggedFrom(from, t.row, t.col) ? null : (
          <group key={"p" + (t.row * dim + t.col)} position={place(t, dim)}>
            <Grabbable onGrab={onGrab && grabPlaced ? (e) => onGrab({ row: t.row, col: t.col }, e) : undefined}>
              <StudioTile S={S} letter={t.letter} score={t.score} blank={t.blank} tileColor={tileColor} highlight="preview" />
            </Grabbable>
          </group>
        ),
      )}
      {onGrab && <StudioFloating dim={dim} tileColor={tileColor} occupied={(r, c) => preview.some((t) => t.row === r && t.col === c)} />}
      {reply.map((t) => (
        <group key={"r" + (t.row * dim + t.col)} position={place(t, dim)}>
          <StudioTile S={S} letter={t.letter} score={t.score} blank={t.blank} tileColor={tileColor} highlight="reply" />
        </group>
      ))}
      <Clickable onClick={onRack}>
        {flatRack ? (
          <StudioFlatRack rack={rack} faded={rackFaded} S={S} scores={scores} tileColor={tileColor} onTile={onRackTile} onGrab={onGrab} />
        ) : (
          <StudioRack rack={rack} faded={rackFaded} S={S} scores={scores} tileColor={tileColor} onTile={onRackTile} onGrab={onGrab} />
        )}
      </Clickable>
      {rackButtons && <StudioRackButtons rack={rack} S={S} flat={flatRack} />}
    </group>
  );
}

// The tile dragged over the board, as the play's tiles are.
function StudioFloating({ dim, tileColor, occupied }: { dim: number; tileColor: string; occupied: (row: number, col: number) => boolean }) {
  const S = squareSize(dim);
  const t = useFloating(dim, SURFACE / S, occupied);
  if (!t) return null;
  return (
    <group position={[t.x * S - S / 2 + 0.375 + bevel.size, t.y * S - S / 2 + 0.125 + bevel.size, t.z * S]}>
      <StudioTile S={S} letter={t.letter} score={t.score} blank={t.blank} tileColor={tileColor} highlight="preview" />
    </group>
  );
}

// The left edge of the unseen tiles, on the table to the right of the
// board's disk, in squares.
export const studioUnseenX = (dim: number) => 55 / squareSize(dim) + 0.8;

// The unseen tiles lying on the table beside the board (the full view).
export function StudioUnseen({ tiles, dim, scores, tileColor }: { tiles: string[]; dim: number; scores: Map<string, number>; tileColor: string }) {
  const S = squareSize(dim);
  const k = 0.85;
  const x0 = studioUnseenX(dim);
  return (
    <>
      {tiles.map((l, i) => {
        const [x, y] = unseenAt(i, x0, dim);
        // The tile's group is at its shape's corner (see place), scaled
        // about it.
        return (
          <group key={i} position={[x * S - k * (S / 2 - 0.375 - bevel.size), y * S - k * (S / 2 - 0.125 - bevel.size), -BOARD_THICKNESS / 2]} scale={k}>
            <StudioTile S={S} letter={l} blank={l === "?"} score={scores.get(l) ?? 0} tileColor={tileColor} />
          </group>
        );
      })}
    </>
  );
}

// A tile's group on the board: its shape's corner, so that the tile (the
// shape and the bevel around it) sits centered in its square.
function place(t: Tile, dim: number): [number, number, number] {
  const S = squareSize(dim);
  const offset = (dim * S) / 2 - S / 2;
  return [t.col * S - offset - S / 2 + 0.375 + bevel.size, (dim - 1 - t.row) * S - offset - S / 2 + 0.125 + bevel.size, SURFACE];
}

// The tiles on the board, apart from the play being placed, which changes
// with each key.
const StudioTiles = memo(function StudioTiles({ tiles, last, dim, tileColor }: { tiles: Tile[]; last: Set<number>; dim: number; tileColor: string }) {
  const S = squareSize(dim);
  return (
    <>
      {tiles.map((t) => (
        <group key={t.row * dim + t.col} position={place(t, dim)}>
          <StudioTile S={S} letter={t.letter} score={t.score} blank={t.blank} tileColor={tileColor} highlight={last.has(t.row * dim + t.col) ? "last" : null} />
        </group>
      ))}
    </>
  );
});
