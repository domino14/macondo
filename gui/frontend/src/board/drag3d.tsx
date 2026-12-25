// The 3D boards' side of dragging tiles (drag.ts). A tile needs no freedom
// in depth: off the rack it lies in one plane just over the board, under
// the pointer, and over a square it can go to it lies on it; along the
// rack it slides in the rack's own line, whichever rack it is.
import { type ReactNode, useEffect } from "react";
import { type ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { type RackTile, rackDuring, setSpace, useDrag } from "./drag";
import { at } from "./lagoon";

// Where a rack's first and last places are, for Space3D: put at their
// middles.
const FIRST = "rack-first";
const LAST = "rack-last";
export function RackEnds({ last, at: place }: { last: number; at: (i: number) => [number, number, number] }) {
  return (
    <>
      <group name={FIRST} position={place(0)} />
      <group name={LAST} position={place(last)} userData={{ place: last }} />
    </>
  );
}

// The height, in squares, a dragged tile is carried at over the board.
const LIFT = 0.6;

const ray = new THREE.Raycaster();
const hit = new THREE.Vector3();

// The point under the pointer (page coordinates) at a height.
function pointAt(x: number, y: number, z: number, camera: THREE.Camera, canvas: HTMLCanvasElement): THREE.Vector3 | null {
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((x - r.left) / r.width) * 2 - 1, 1 - ((y - r.top) / r.height) * 2), camera);
  return ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -z), hit);
}

// Tells drag.ts where the board (its squares' top at z) and the rack are on
// the page.
export function Space3D({ dim, z }: { dim: number; z: number }) {
  const { camera, gl, scene, get } = useThree();
  useEffect(
    () =>
      setSpace({
        square: (x, y) => {
          const p = pointAt(x, y, z, camera, gl.domElement);
          if (!p) return null;
          const col = Math.round(p.x + (dim - 1) / 2);
          const row = Math.round((dim - 1) / 2 - p.y);
          return row >= 0 && col >= 0 && row < dim && col < dim ? { row, col } : null;
        },
        rack: () => {
          const [first, last] = [scene.getObjectByName(FIRST), scene.getObjectByName(LAST)];
          if (!first || !last) return null;
          const r = gl.domElement.getBoundingClientRect();
          const onPage = (o: THREE.Object3D) => {
            const v = o.getWorldPosition(new THREE.Vector3()).project(camera);
            return { x: r.left + ((v.x + 1) / 2) * r.width, y: r.top + ((1 - v.y) / 2) * r.height };
          };
          const [a, b] = [onPage(first), onPage(last)];
          const n = last.userData.place as number;
          return { origin: a, step: { x: (b.x - a.x) / n, y: (b.y - a.y) / n } };
        },
        hold: (on) => {
          const controls = get().controls as unknown as { enabled: boolean } | null;
          // Let go after the controls have had the pointer's release.
          if (controls) on ? (controls.enabled = false) : setTimeout(() => (controls.enabled = true));
        },
      }),
    [camera, gl, scene, get, dim, z],
  );
  return null;
}

// The rack's tiles as they lie, a tile being dragged among them (or gone).
export function useRackTiles(letters: string[]): RackTile[] {
  const drag = useDrag((s) => s.drag);
  return rackDuring(letters, drag);
}

// The tile dragged, off the rack: where to draw it (its middle, at a height
// over the squares), and whether it's on a square.
export function useFloating(dim: number, z: number, occupied: (row: number, col: number) => boolean) {
  const drag = useDrag((s) => s.drag);
  const { camera, gl } = useThree();
  if (!drag || drag.over?.on === "rack") return null;
  const tile = { letter: drag.letter, blank: drag.blank, score: drag.score };
  if (drag.over) {
    const { row, col } = drag.over;
    const [x, y] = at(row, col, dim);
    return { ...tile, x, y, z: z + (occupied(row, col) ? LIFT / 2 : 0), onSquare: true };
  }
  const p = pointAt(drag.x, drag.y, z + LIFT, camera, gl.domElement);
  return p && { ...tile, x: p.x, y: p.y, z: z + LIFT, onSquare: false };
}

// A tile that can be dragged: pressing it is told to onGrab.
export function Grabbable({ onGrab, children }: { onGrab?: (e: PointerEvent) => void; children: ReactNode }) {
  if (!onGrab) return <>{children}</>;
  return (
    <group
      onPointerDown={(e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation();
        onGrab(e.nativeEvent);
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        document.body.style.cursor = "grab";
      }}
      onPointerOut={() => (document.body.style.cursor = "")}
    >
      {children}
    </group>
  );
}
