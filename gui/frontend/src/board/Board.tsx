import { useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { ClassicLights, ClassicScene } from "./classic";
import { colors } from "./colors";
import { Rack, Squares, TileMesh, at } from "./minimal";
import type { BoardStyle, View } from "../store";

// The camera: far away with a narrow field of view for the top-down view,
// which then looks orthographic; nearer, wider and tilted for 3D. The
// change between them animates (a dolly zoom). One square is one unit in
// both styles, so the framing is the same.
function CameraRig({ view, dim }: { view: View; dim: number }) {
  const t = useRef(view === "3d" ? 1 : 0);
  const { camera, size } = useThree();
  useFrame((_, dt) => {
    const goal = view === "3d" ? 1 : 0;
    t.current += (goal - t.current) * Math.min(1, dt * 5);
    if (Math.abs(goal - t.current) < 1e-4) t.current = goal;
    const cam = camera as THREE.PerspectiveCamera;
    const fov = Math.exp(Math.log(2) + (Math.log(38) - Math.log(2)) * t.current);
    const tilt = ((32 * Math.PI) / 180) * t.current;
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

function MinimalScene({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  scores,
}: {
  bonuses: string[][];
  tiles: Tile[];
  last: Set<number>;
  preview: Tile[];
  rack: string;
  scores: Map<string, number>;
}) {
  const dim = bonuses.length;
  return (
    <>
      <ambientLight intensity={1.1} />
      <directionalLight position={[6, 10, 24]} intensity={1.6} />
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
            color={last.has(t.row * dim + t.col) ? colors.tileLast : colors.tile}
          />
        );
      })}
      {preview.map((t) => {
        const [x, y] = at(t.row, t.col, dim);
        return (
          <TileMesh key={"p" + (t.row * dim + t.col)} x={x} y={y} letter={t.letter} blank={t.blank} score={t.score} color={colors.preview} text={colors.previewText} blankText={colors.previewBlank} />
        );
      })}
      <Rack rack={rack} dim={dim} scores={scores} />
    </>
  );
}

export function Board({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  alphabet,
  view,
  style,
  tileColor,
  boardColor,
}: {
  bonuses: string[][];
  tiles: Tile[];
  last: [number, number][];
  preview: Tile[];
  rack: string;
  alphabet: { letter: string; score: number }[];
  view: View;
  style: BoardStyle;
  tileColor: string;
  boardColor: string;
}) {
  const dim = bonuses.length;
  const lastSet = useMemo(() => new Set(last.map(([r, c]) => r * dim + c)), [last, dim]);
  const scores = useMemo(() => new Map(alphabet.map((a) => [a.letter, a.score])), [alphabet]);
  const props = { bonuses, tiles, last: lastSet, preview, rack, scores };
  return (
    <Canvas camera={{ position: [0, 0, 400], fov: 2 }} dpr={[1, 2]} gl={{ antialias: true }} shadows="soft">
      <color attach="background" args={["#1a1b1e"]} />
      <CameraRig view={view} dim={dim} />
      {style === "classic" ? (
        <>
          <ClassicLights />
          <ClassicScene {...props} tileColor={tileColor} boardColor={boardColor} />
        </>
      ) : (
        <MinimalScene {...props} />
      )}
    </Canvas>
  );
}
