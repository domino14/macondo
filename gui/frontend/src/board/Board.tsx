import { memo, useEffect, useMemo, useRef } from "react";
import { isPhone } from "../phone";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { StudioLights, StudioScene, surface } from "./studio";
import type { Arrow } from "../editor/placement";
import { Clickable } from "./Clickable";
import { colors } from "./colors";
import { Light, Mono, useTint } from "./mono";
import { useScheme } from "./look";
import { type From, draggedFrom, useDrag } from "./drag";
import { Grabbable, Space3D } from "./drag3d";
import { type Mark, ScoreMark3D } from "./ScoreMark";
import { FlatRack, FlatRackButtons, LagoonFloating, LagoonUnseen, Squares, TileMesh, at } from "./lagoon";
import { studioUnseenX } from "./studio";
import { FlatBoard, hasWebGL } from "./FlatBoard";
import { UNSEEN_WIDTH, unseenTiles } from "./unseen";
import type { BoardStyle, View } from "../store";

// The camera: far away with a narrow field of view for the top-down view,
// which then looks orthographic; nearer, wider and tilted for 3D. The
// change between them animates (a dolly zoom). One square is one unit in
// every style, so the framing is the same.
// The board is drawn only when something changes (the canvas's frameloop
// is "demand"): each frame is costly where the web view copies it out
// (WebKitGTK on NVIDIA), and frames drawn for nothing hold up clicks and
// keys. The animation asks for its frames.
// Let loose (free), the camera is the mouse's (FreeCamera), from where
// it was; locked again, it is the rig's. A reset puts a loose camera back
// where the rig had it.
// In the full view, the frame takes in the unseen tiles to the board's
// right too (from its left edge, `from`, to `to`): its middle moves right.
function CameraRig({ view, dim, free, reset, span }: { view: View; dim: number; free: boolean; reset: number; span: { from: number; to: number } | null }) {
  const t = useRef(view === "3d" ? 1 : 0);
  const { camera, size, invalidate } = useThree();
  const controls = useThree((s) => s.controls) as unknown as { target: THREE.Vector3; update: () => void } | null;
  // The last reset the camera was put back for.
  const placed = useRef(reset);
  useEffect(() => invalidate(), [view, free, reset, span?.to, invalidate]);
  useFrame((_, dt) => {
    // Loose, it is put back only when a reset asks.
    if (free && placed.current === reset) return;
    placed.current = reset;
    const goal = view === "3d" ? 1 : 0;
    // A frame after a pause comes long after the last: the step is
    // capped, so that the animation isn't skipped.
    t.current += (goal - t.current) * Math.min(1, Math.min(dt, 1 / 30) * 5);
    if (Math.abs(goal - t.current) < 1e-4) t.current = goal;
    else invalidate();
    const cam = camera as THREE.PerspectiveCamera;
    const fov = Math.exp(Math.log(2) + (Math.log(38) - Math.log(2)) * t.current);
    const tilt = ((32 * Math.PI) / 180) * t.current;
    const halfH = (dim + 3.6) / 2;
    const halfW = span ? (span.to - span.from) / 2 : (dim + (isPhone ? 1.2 : 2.2)) / 2;
    const cx = span ? (span.to + span.from) / 2 : 0;
    const fit = Math.max(halfH, halfW / (size.width / size.height)) * (isPhone ? 1 : 1.04);
    const d = fit / Math.tan(((fov / 2) * Math.PI) / 180);
    const cy = -0.7;
    cam.fov = fov;
    cam.position.set(cx, cy - d * Math.sin(tilt), d * Math.cos(tilt));
    // Loose, up is the board's own (+z), around which the mouse turns it.
    if (free) cam.up.set(0, 0, 1);
    else cam.up.set(0, 1, 0);
    cam.lookAt(cx, cy, 0);
    // Now, not at the render: what's drawn in the page at a point of the
    // scene (the rack's buttons) is placed with it before then.
    cam.updateMatrixWorld();
    // Loose, the camera may come close or go far.
    cam.near = free ? 0.1 : Math.max(0.1, d - 30);
    cam.far = free ? d + 400 : d + 30;
    cam.updateProjectionMatrix();
    if (free && controls) {
      controls.target.set(cx, cy, 0);
      controls.update();
    }
  });
  return null;
}

// The mouse's camera: drag to turn the board around (about its own up,
// the +z it faces) and tilt it, never past level with it; right-drag (or
// shift-drag) to move across it, the wheel to come closer or go away.
function FreeCamera() {
  const { camera } = useThree();
  // Up before the controls are made, which take it then: the board's.
  useMemo(() => camera.up.set(0, 0, 1), [camera]);
  useEffect(() => {
    // From where the rig left it, with room to move.
    const cam = camera as THREE.PerspectiveCamera;
    cam.near = 0.1;
    cam.far += 400;
    cam.updateProjectionMatrix();
  }, [camera]);
  return (
    <OrbitControls
      makeDefault
      target={[0, -0.7, 0]}
      enableDamping={false}
      rotateSpeed={0.6}
      minPolarAngle={0.01}
      maxPolarAngle={1.45}
      minDistance={4}
      maxDistance={400}
    />
  );
}

// The board drawn as a picture: the canvas drawn anew, to be copied at
// once (the canvas draws only when something changes, and keeps no frame
// past it). The board's component keeps it, for captureBoard.
let capture: (() => HTMLCanvasElement) | null = null;

function Snapshot() {
  const { gl, scene, camera } = useThree();
  useEffect(() => {
    capture = () => {
      gl.render(scene, camera);
      return gl.domElement;
    };
    return () => {
      capture = null;
    };
  }, [gl, scene, camera]);
  return null;
}

// captureBoard is the board as it's shown, as a canvas to copy, or null
// if none is shown.
export function captureBoard(): HTMLCanvasElement | null {
  return capture ? capture() : null;
}

// Clicks on the board: an invisible plane over its squares, which says
// which square was clicked.
function Picker({ dim, z, onSquare }: { dim: number; z: number; onSquare: (row: number, col: number) => void }) {
  return (
    <mesh
      position={[0, 0, z + 0.01]}
      onClick={(e) => {
        e.stopPropagation();
        // A drag (the loose camera's) isn't a click on a square.
        if (e.delta > 4) return;
        const col = Math.round(e.point.x + (dim - 1) / 2);
        const row = Math.round((dim - 1) / 2 - e.point.y);
        if (row >= 0 && col >= 0 && row < dim && col < dim) onSquare(row, col);
      }}
      onPointerOver={() => (document.body.style.cursor = "pointer")}
      onPointerOut={() => (document.body.style.cursor = "")}
    >
      <planeGeometry args={[dim, dim]} />
      <meshBasicMaterial transparent opacity={0} depthWrite={false} />
    </mesh>
  );
}

// The arrow typed letters go from: across (right) or down.
function ArrowMark({ arrow, dim, z }: { arrow: Arrow; dim: number; z: number }) {
  const shape = useMemo(() => {
    const s = new THREE.Shape();
    s.moveTo(-0.32, 0.12);
    s.lineTo(0.08, 0.12);
    s.lineTo(0.08, 0.3);
    s.lineTo(0.36, 0);
    s.lineTo(0.08, -0.3);
    s.lineTo(0.08, -0.12);
    s.lineTo(-0.32, -0.12);
    s.closePath();
    return s;
  }, []);
  if (arrow.row >= dim || arrow.col >= dim) return null;
  const [x, y] = at(arrow.row, arrow.col, dim);
  return (
    <mesh position={[x, y, z + 0.02]} rotation={[0, 0, arrow.down ? -Math.PI / 2 : 0]}>
      <shapeGeometry args={[shape]} />
      <meshBasicMaterial color={colors.arrow} />
    </mesh>
  );
}

// The tiles on the board, apart from the play being placed, which changes
// with each key.
const LagoonTiles = memo(function LagoonTiles({ tiles, last, dim }: { tiles: Tile[]; last: Set<number>; dim: number }) {
  const tint = useTint();
  return (
    <>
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
            color={tint(last.has(t.row * dim + t.col) ? colors.tileLast : colors.tile)}
            blankText={tint(colors.blankText)}
          />
        );
      })}
    </>
  );
});

// A sim's heat map over the squares: each square in a color as warm, and
// as opaque, as the share of the rollouts' moves that put a tile there (of
// the most on one square), under the tiles.
export type Heat = { dim: number; counts: number[]; max: number };
const heatRamp = [new THREE.Color("#ffe066"), new THREE.Color("#ff8c1a"), new THREE.Color("#e8222d")];

function heatColor(f: number): THREE.Color {
  const c = new THREE.Color();
  return f < 0.5 ? c.lerpColors(heatRamp[0], heatRamp[1], f * 2) : c.lerpColors(heatRamp[1], heatRamp[2], (f - 0.5) * 2);
}

const HeatOverlay = memo(function HeatOverlay({ heat, z }: { heat: Heat; z: number }) {
  const { dim, counts, max } = heat;
  if (max <= 0) return null;
  return (
    <group>
      {counts.map((n, i) => {
        if (n <= 0) return null;
        const f = n / max;
        const [x, y] = at(Math.floor(i / dim), i % dim, dim);
        return (
          <mesh key={i} position={[x, y, z + 0.015]}>
            <planeGeometry args={[0.96, 0.96]} />
            <meshBasicMaterial color={heatColor(f)} transparent opacity={0.25 + 0.6 * f} depthWrite={false} />
          </mesh>
        );
      })}
    </group>
  );
});

function LagoonScene({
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
  onRack?: () => void;
  onRackTile?: (letter: string, place?: number) => void;
  reply?: Tile[];
  unseen?: string[];
  rackButtons?: boolean;
  onGrab?: (from: From, e: PointerEvent) => void;
  grabPlaced?: boolean;
}) {
  const dim = bonuses.length;
  const from = useDrag((s) => (onGrab && s.drag && "row" in s.drag.from ? s.drag : null));
  return (
    <>
      <ambientLight intensity={1.1} />
      <directionalLight position={[6, 10, 24]} intensity={1.6} />
      <Squares bonuses={bonuses} />
      <LagoonTiles tiles={tiles} last={last} dim={dim} />
      {preview.map((t) => {
        if (draggedFrom(from, t.row, t.col)) return null;
        const [x, y] = at(t.row, t.col, dim);
        return (
          <Grabbable key={"p" + (t.row * dim + t.col)} onGrab={onGrab && grabPlaced ? (e) => onGrab({ row: t.row, col: t.col }, e) : undefined}>
            <TileMesh
              x={x}
              y={y}
              letter={t.letter}
              blank={t.blank}
              score={t.score}
              color={t.blank ? colors.previewBlankTile : colors.preview}
              text={t.blank ? colors.previewBlankText : colors.previewText}
              blankText={colors.previewBlankText}
            />
          </Grabbable>
        );
      })}
      {onGrab && <LagoonFloating dim={dim} occupied={(r, c) => preview.some((t) => t.row === r && t.col === c)} />}
      {reply.map((t) => {
        const [x, y] = at(t.row, t.col, dim);
        return (
          <TileMesh
            key={"r" + (t.row * dim + t.col)}
            x={x}
            y={y}
            letter={t.letter}
            blank={t.blank}
            score={t.score}
            color={t.blank ? colors.replyBlankTile : colors.reply}
            text={colors.replyText}
            blankText={colors.replyBlankText}
          />
        );
      })}
      <Clickable onClick={onRack}>
        <FlatRack rack={rack} faded={rackFaded} dim={dim} scores={scores} onTile={onRackTile} onGrab={onGrab} />
      </Clickable>
      {rackButtons && <FlatRackButtons rack={rack} dim={dim} />}
      <LagoonUnseen tiles={unseen} dim={dim} scores={scores} />
    </>
  );
}

// The board: the 3D scene, or drawn in the page (FlatBoard, Woogles'
// board) in the Woogles style and where the browser has no WebGL.
export function Board(props: Parameters<typeof Board3D>[0]) {
  if (!drawn3D(props.style)) return <FlatBoard {...props} />;
  return <Board3D {...props} />;
}

/** Whether the board is drawn in 3D (and so has a 3D view) in a style. */
export function drawn3D(style: BoardStyle): boolean {
  return style !== "woogles" && hasWebGL();
}

function Board3D({
  bonuses,
  tiles,
  last,
  preview,
  rack,
  rackFaded = 0,
  alphabet,
  view,
  style,
  tileColor,
  boardColor,
  arrow = null,
  onSquare,
  onRack,
  onRackTile,
  heat = null,
  reply = [],
  freeCamera = false,
  cameraReset = 0,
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
  // How many of the rack's last tiles were drawn at random (the record
  // doesn't know them), shown faded.
  rackFaded?: number;
  alphabet: { letter: string; score: number }[];
  view: View;
  style: BoardStyle;
  tileColor: string;
  boardColor: string;
  arrow?: Arrow | null;
  onSquare?: (row: number, col: number) => void;
  // A click on the rack, and on one of its tiles (which, if it does
  // something, is that tile's alone).
  onRack?: () => void;
  onRackTile?: (letter: string, place?: number) => void;
  // A sim's heat map, over the squares; the board is then in grays.
  heat?: Heat | null;
  // A move that follows the one previewed (a sim's reply), on top of it.
  reply?: Tile[];
  // The camera let loose (the mouse moves it), and a count bumped to put
  // it back.
  freeCamera?: boolean;
  cameraReset?: number;
  // The unseen tiles, by letter, laid beside the board (the full view).
  unseen?: Record<string, number | undefined> | null;
  // The rack's buttons (take back, shuffle) at its ends.
  rackButtons?: boolean;
  // A tile pressed that can be dragged (drag.ts): one of the rack's or, if
  // the play shown is being placed (grabPlaced), one of its.
  onGrab?: (from: From, e: PointerEvent) => void;
  grabPlaced?: boolean;
  // The score of the play shown, before its word.
  mark?: Mark | null;
}) {
  const dim = bonuses.length;
  // The page's color mode: the board's background, and the Lagoon and
  // Woogles styles' colors (theme.css's --app-board-bg, as the canvas
  // can't read it).
  const light = useScheme() === "light";
  const z = style === "studio" ? surface(dim) : 0;
  const lastSet = useMemo(() => new Set(last.map(([r, c]) => r * dim + c)), [last, dim]);
  const scores = useMemo(() => new Map(alphabet.map((a) => [a.letter, a.score])), [alphabet]);
  const shownUnseen = useMemo(() => (unseen ? unseenTiles(alphabet, unseen) : []), [alphabet, unseen]);
  const props = { bonuses, tiles, last: lastSet, preview, rack, rackFaded, scores, onRack, onRackTile, reply, unseen: shownUnseen, rackButtons, onGrab, grabPlaced };
  const span = unseen ? { from: -(dim + 2.2) / 2, to: (style === "studio" ? studioUnseenX(dim) : dim / 2 + 1.2) + UNSEEN_WIDTH + 0.6 } : null;
  return (
    <Canvas frameloop="demand" camera={{ position: [0, 0, 400], fov: 2 }} dpr={[1, 2]} gl={{ antialias: true }} shadows="soft">
      <Mono.Provider value={!!heat}>
      <Light.Provider value={light}>
      <color attach="background" args={[light ? "#ffffff" : "#1a1b1e"]} />
      <CameraRig view={view} dim={dim} free={freeCamera} reset={cameraReset} span={span} />
      <Snapshot />
      {freeCamera && <FreeCamera />}
      {style === "studio" ? (
        <>
          <StudioLights />
          <StudioScene {...props} tileColor={tileColor} boardColor={boardColor} flatRack={view === "top"} />
        </>
      ) : (
        <LagoonScene {...props} />
      )}
      {onSquare && <Picker dim={dim} z={z} onSquare={onSquare} />}
      {onGrab && <Space3D dim={dim} z={z} />}
      {mark && <ScoreMark3D mark={mark} dim={dim} z={z} />}
      {arrow && <ArrowMark arrow={arrow} dim={dim} z={z} />}
      {heat && heat.dim === dim && <HeatOverlay heat={heat} z={z} />}
      </Light.Provider>
      </Mono.Provider>
    </Canvas>
  );
}
