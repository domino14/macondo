import { useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { RoundedBox } from "@react-three/drei";
import * as THREE from "three";
import { FontLoader } from "three/examples/jsm/loaders/FontLoader.js";
import { TextGeometry } from "three/examples/jsm/geometries/TextGeometry.js";
import droidBold from "three/examples/fonts/droid/droid_sans_bold.typeface.json";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { bonusLabel, colors } from "./colors";
import type { View } from "../store";

// Letters are geometry from Droid Sans Bold (every letter of the
// alphabets Macondo plays, accents included), bundled: nothing is fetched
// at run time. One geometry per text and size, shared by every tile.
const font = new FontLoader().parse(droidBold as any);
const glyphs = new Map<string, THREE.BufferGeometry>();
function glyph(text: string, size: number): THREE.BufferGeometry {
  const key = text + "|" + size;
  let g = glyphs.get(key);
  if (!g) {
    g = new TextGeometry(text, { font, size, depth: 0.02, curveSegments: 6 });
    g.center();
    glyphs.set(key, g);
  }
  return g;
}

// Where a square's centre is: the board lies in the xy plane, row 0 at the
// top, facing the camera (+z).
function at(row: number, col: number, dim: number): [number, number] {
  return [col - (dim - 1) / 2, (dim - 1) / 2 - row];
}

const TILE = 0.92;
const TILE_DEPTH = 0.16;

function TileMesh({
  x,
  y,
  letter,
  score,
  blank,
  color,
  opacity = 1,
}: {
  x: number;
  y: number;
  letter: string;
  score: number;
  blank: boolean;
  color: string;
  opacity?: number;
}) {
  const transparent = opacity < 1;
  const size = letter.length > 1 ? 0.36 : 0.56;
  return (
    <group position={[x, y, TILE_DEPTH / 2]}>
      <RoundedBox args={[TILE, TILE, TILE_DEPTH]} radius={0.07} smoothness={3}>
        <meshStandardMaterial color={color} roughness={0.55} transparent={transparent} opacity={opacity} />
      </RoundedBox>
      <mesh geometry={glyph(letter, size)} position={[blank ? 0 : -0.06, 0.02, TILE_DEPTH / 2 + 0.01]}>
        <meshStandardMaterial color={blank ? colors.blankText : colors.tileText} transparent={transparent} opacity={opacity} />
      </mesh>
      {!blank && score > 0 && (
        <mesh geometry={glyph(String(score), 0.2)} position={[0.3, -0.29, TILE_DEPTH / 2 + 0.01]}>
          <meshStandardMaterial color={colors.tileText} transparent={transparent} opacity={opacity} />
        </mesh>
      )}
    </group>
  );
}

function Squares({ bonuses }: { bonuses: string[][] }) {
  const dim = bonuses.length;
  return (
    <group>
      <mesh position={[0, 0, -0.16]}>
        <boxGeometry args={[dim + 0.8, dim + 0.8, 0.3]} />
        <meshStandardMaterial color={colors.frame} roughness={0.8} />
      </mesh>
      {bonuses.map((row, r) =>
        row.map((b, c) => {
          const [x, y] = at(r, c, dim);
          return (
            <group key={r * dim + c} position={[x, y, 0]}>
              <mesh>
                <planeGeometry args={[0.96, 0.96]} />
                <meshStandardMaterial color={colors.bonus[b] ?? colors.square} roughness={0.9} />
              </mesh>
              {b && (
                <mesh geometry={glyph(bonusLabel[b] ?? b, 0.24)} position={[0, 0, 0.005]}>
                  <meshBasicMaterial color={colors.bonusLabel} />
                </mesh>
              )}
            </group>
          );
        }),
      )}
      {bonuses.map((_, i) => {
        const [x, top] = at(0, i, dim);
        const [left, y] = at(i, 0, dim);
        return (
          <group key={"coord" + i}>
            <mesh geometry={glyph(String.fromCharCode(65 + i), 0.26)} position={[x, top + 0.75, 0]}>
              <meshBasicMaterial color={colors.coords} />
            </mesh>
            <mesh geometry={glyph(String(i + 1), 0.26)} position={[left - 0.8, y, 0]}>
              <meshBasicMaterial color={colors.coords} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

function Rack({ rack, dim, scores }: { rack: string; dim: number; scores: Map<string, number> }) {
  const letters = useMemo(() => splitRack(rack), [rack]);
  const y = -(dim / 2 + 1.5);
  return (
    <group>
      <mesh position={[0, y - 0.1, -0.05]}>
        <boxGeometry args={[8.2, 1.3, 0.12]} />
        <meshStandardMaterial color={colors.rack} roughness={0.7} />
      </mesh>
      {letters.map((l, i) => (
        <TileMesh
          key={i}
          x={(i - (letters.length - 1) / 2) * 1.05}
          y={y}
          letter={l === "?" ? "?" : l}
          blank={l === "?"}
          score={scores.get(l) ?? 0}
          color={colors.tile}
        />
      ))}
    </group>
  );
}

// A rack's tiles as written ("AEI?" or with multi-letter tiles in
// brackets, "[CH]AE").
function splitRack(rack: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < rack.length; i++) {
    if (rack[i] === "[") {
      const j = rack.indexOf("]", i);
      out.push(rack.slice(i + 1, j));
      i = j;
    } else out.push(rack[i]);
  }
  return out;
}

// The camera: far away with a narrow field of view for the top-down view,
// which then looks orthographic; nearer, wider and tilted for 3D. The
// change between them animates (a dolly zoom).
function CameraRig({ view, dim }: { view: View; dim: number }) {
  const t = useRef(view === "3d" ? 1 : 0);
  const { camera, size } = useThree();
  useFrame((_, dt) => {
    const goal = view === "3d" ? 1 : 0;
    t.current += (goal - t.current) * Math.min(1, dt * 5);
    if (Math.abs(goal - t.current) < 1e-4) t.current = goal;
    const cam = camera as THREE.PerspectiveCamera;
    const fov = Math.exp(Math.log(2) + (Math.log(38) - Math.log(2)) * t.current);
    const tilt = (32 * Math.PI) / 180 * t.current;
    const halfH = (dim + 3.6) / 2;
    const halfW = (dim + 2.2) / 2;
    const fit = Math.max(halfH, halfW / (size.width / size.height)) * 1.04;
    const d = fit / Math.tan(((fov / 2) * Math.PI) / 180);
    const cy = -0.7;
    cam.fov = fov;
    cam.position.set(0, cy - d * Math.sin(tilt), d * Math.cos(tilt));
    cam.up.set(0, 1, 0);
    cam.lookAt(0, cy, 0);
    cam.near = Math.max(0.1, d - 30);
    cam.far = d + 30;
    cam.updateProjectionMatrix();
  });
  return null;
}

export function Board({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  alphabet,
  view,
}: {
  bonuses: string[][];
  tiles: Tile[];
  last: [number, number][];
  preview: Tile[];
  rack: string;
  alphabet: { letter: string; score: number }[];
  view: View;
}) {
  const dim = bonuses.length;
  const lastSet = useMemo(() => new Set(last.map(([r, c]) => r * dim + c)), [last, dim]);
  const scores = useMemo(() => new Map(alphabet.map((a) => [a.letter, a.score])), [alphabet]);
  return (
    <Canvas camera={{ position: [0, 0, 400], fov: 2 }} dpr={[1, 2]} gl={{ antialias: true }}>
      <color attach="background" args={["#1a1b1e"]} />
      <ambientLight intensity={1.1} />
      <directionalLight position={[6, 10, 24]} intensity={1.6} />
      <CameraRig view={view} dim={dim} />
      <Squares bonuses={bonuses} />
      {tiles.map((t) => {
        const [x, y] = at(t.row, t.col, dim);
        return (
          <TileMesh
            key={t.row * dim + t.col}
            x={x}
            y={y}
            letter={t.letter}
            blank={t.blank}
            score={t.score}
            color={lastSet.has(t.row * dim + t.col) ? colors.tileLast : colors.tile}
          />
        );
      })}
      {preview.map((t) => {
        const [x, y] = at(t.row, t.col, dim);
        return (
          <TileMesh
            key={"p" + (t.row * dim + t.col)}
            x={x}
            y={y}
            letter={t.letter}
            blank={t.blank}
            score={t.score}
            color={colors.preview}
            opacity={0.85}
          />
        );
      })}
      <Rack rack={rack} dim={dim} scores={scores} />
    </Canvas>
  );
}
