import { memo, useMemo } from "react";
import { RoundedBox } from "@react-three/drei";
import * as THREE from "three";
import { Clickable } from "./Clickable";
import { bonusLabel, colors as darkColors, useColors } from "./colors";
import { glyph } from "./glyphs";
import { useTint } from "./mono";
import { choiceMark, splitRack, tileFace } from "../tiles";
import { RackButtons } from "./RackButtons";
import { unseenAt } from "./unseen";
import { normalMaps } from "./textures";
import { useApp } from "../store";
import type { From } from "./drag";
import { Grabbable, RackEnds, useFloating, useRackTiles } from "./drag3d";

// The Lagoon style (it was "minimal"): flat squares, short rounded tiles,
// flat letters.

// Where a square's center is: the board lies in the xy plane, row 0 at the
// top, facing the camera (+z).
export function at(row: number, col: number, dim: number): [number, number] {
  return [col - (dim - 1) / 2, (dim - 1) / 2 - row];
}

const TILE = 0.92;
const TILE_DEPTH = 0.16;

export function TileMesh({
  x,
  y,
  letter,
  score,
  blank,
  color,
  text = darkColors.tileText,
  blankText = darkColors.blankText,
  faded = false,
}: {
  x: number;
  y: number;
  letter: string;
  score: number;
  blank: boolean;
  color: string;
  text?: string;
  blankText?: string;
  // A tile drawn at random (the record doesn't know it): see-through.
  faded?: boolean;
}) {
  // A tile drawn at random is see-through. Both props always (R3F sets a
  // material prop taken away to 0, which hides the tile), and a material
  // made anew when the tile changes (the key): three.js compiles a solid
  // material's shader to ignore opacity, and R3F doesn't recompile it.
  const fade = { transparent: faded, opacity: faded ? 0.6 : 1 };
  const fadeKey = faded ? "faded" : "solid";
  const face = tileFace(letter);
  const size = face.length > 1 ? 0.36 : 0.56;
  // A choice tile played (OMGNums' ± as +) has the choice tile's face in
  // its top corner, opposite the score.
  const mark = choiceMark(letter);
  return (
    <group position={[x, y, TILE_DEPTH / 2]}>
      <RoundedBox args={[TILE, TILE, TILE_DEPTH]} radius={0.07} smoothness={3}>
        <meshStandardMaterial key={fadeKey} color={color} roughness={0.55} {...fade} />
      </RoundedBox>
      <mesh geometry={glyph(face, size)} position={[blank ? 0 : -0.06, 0.02, TILE_DEPTH / 2 + 0.01]}>
        <meshStandardMaterial key={fadeKey} color={blank ? blankText : text} {...fade} />
      </mesh>
      {mark && (
        <mesh geometry={glyph(mark, mark.length > 1 ? 0.22 : 0.36)} position={[-0.3, 0.29, TILE_DEPTH / 2 + 0.01]}>
          <meshStandardMaterial key={fadeKey} color={text} {...fade} />
        </mesh>
      )}
      {!blank && score > 0 && (
        <mesh geometry={glyph(String(score), 0.2)} position={[0.3, -0.29, TILE_DEPTH / 2 + 0.01]}>
          <meshStandardMaterial key={fadeKey} color={text} {...fade} />
        </mesh>
      )}
    </group>
  );
}

export const Squares = memo(function Squares({ bonuses }: { bonuses: string[][] }) {
  const dim = bonuses.length;
  const tint = useTint();
  const colors = useColors();
  const labels = !useApp((s) => s.look.hideLabels);
  return (
    <group>
      <mesh position={[0, 0, -0.16]}>
        <boxGeometry args={[dim + 1, dim + 1, 0.3]} />
        <meshStandardMaterial color={tint(colors.frame)} roughness={0.8} />
      </mesh>
      {bonuses.map((row, r) =>
        row.map((b, c) => {
          const [x, y] = at(r, c, dim);
          return (
            <group key={r * dim + c} position={[x, y, 0]}>
              <mesh>
                <planeGeometry args={[0.96, 0.96]} />
                <meshStandardMaterial color={tint(colors.bonus[b] ?? colors.square)} roughness={0.9} />
              </mesh>
              {b && labels && (
                <mesh geometry={glyph(bonusLabel(b) ?? b, 0.24)} position={[0, 0, 0.005]}>
                  <meshBasicMaterial color={colors.bonusLabelOn[b] ?? colors.bonusLabel} />
                </mesh>
              )}
            </group>
          );
        }),
      )}
      {bonuses.map((_, i) => {
        const [x, top] = at(0, i, dim);
        const [left, y] = at(i, 0, dim);
        const row = glyph(String(i + 1), 0.24);
        return (
          <group key={"coord" + i}>
            <mesh geometry={glyph(String.fromCharCode(65 + i), 0.24)} position={[x, top + 0.75, 0]}>
              <meshBasicMaterial color={colors.coords} />
            </mesh>
            {/* The row numbers are right-aligned, just left of the squares. */}
            <mesh geometry={row} position={[left - 0.56 - row.boundingBox!.max.x, y, 0]}>
              <meshBasicMaterial color={colors.coords} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
});

// The rack seen from above: a wooden tray with a slot for each of the
// seven tiles a rack holds; the slots left empty show how many tiles the
// play being placed takes.
const SLOTS = 7;
const PITCH = 1.05;
const woodGrain = new THREE.Vector2(0.6, 0.6);

// The rack's buttons, either side of it.
export function FlatRackButtons({ rack, dim }: { rack: string; dim: number }) {
  const y = -(dim / 2 + 1.5);
  const x = (Math.max(SLOTS, splitRack(rack).length) * PITCH + 0.75) / 2 + 0.7;
  return <RackButtons left={[-x, y, 0.3]} right={[x, y, 0.3]} />;
}

export function FlatRack({
  rack,
  faded = 0,
  dim,
  scores,
  onTile,
  onGrab,
}: {
  rack: string;
  // How many of the rack's last tiles were drawn at random, shown faded.
  faded?: number;
  dim: number;
  scores: Map<string, number>;
  onTile?: (letter: string, place?: number) => void;
  onGrab?: (from: From, e: PointerEvent) => void;
}) {
  const letters = useMemo(() => splitRack(rack), [rack]);
  const maps = normalMaps();
  const tint = useTint();
  const colors = useColors();
  const y = -(dim / 2 + 1.5);
  const slots = Math.max(SLOTS, letters.length);
  const shown = useRackTiles(letters);
  const x = (i: number) => (i - (slots - 1) / 2) * PITCH;
  return (
    <group position={[0, y, 0]}>
      <RoundedBox args={[slots * PITCH + 0.75, 1.55, 0.26]} radius={0.12} smoothness={4} position={[0, -0.05, -0.13]}>
        <meshStandardMaterial color={tint(colors.rack)} roughness={0.5} normalMap={maps.wood} normalScale={woodGrain} />
      </RoundedBox>
      <RoundedBox args={[slots * PITCH + 0.2, 1.17, 0.06]} radius={0.05} smoothness={3} position={[0, 0, 0]}>
        <meshStandardMaterial color={tint(colors.rackTray)} roughness={0.85} />
      </RoundedBox>
      {Array.from({ length: slots }, (_, i) => (
        <RoundedBox key={"slot" + i} args={[TILE + 0.04, TILE + 0.04, 0.02]} radius={0.06} smoothness={2} position={[x(i), 0, 0.025]}>
          <meshStandardMaterial color={tint(colors.rackSlot)} roughness={0.9} />
        </RoundedBox>
      ))}
      <group position={[0, 0, 0.03]}>
        <RackEnds last={slots - 1} at={(i) => [x(i), 0, 0]} />
        {shown.map(({ letter: l, i, at, held }) => (
          <Clickable key={i ?? "held"} onClick={onTile && (() => onTile(l, i ?? undefined))}>
            <Grabbable onGrab={onGrab && i !== null ? (e) => onGrab({ rack: i }, e) : undefined}>
              <group position={[x(at), 0, held ? 0.2 : 0]}>
                <TileMesh
                  x={0}
                  y={0}
                  letter={l}
                  blank={l === "?"}
                  score={scores.get(l) ?? 0}
                  color={tint(colors.tile)}
                  blankText={tint(colors.blankText)}
                  faded={i !== null && i >= letters.length - faded}
                />
              </group>
            </Grabbable>
          </Clickable>
        ))}
      </group>
    </group>
  );
}

// The tile dragged over the board, as the play's tiles are.
export function LagoonFloating({ dim, occupied }: { dim: number; occupied: (row: number, col: number) => boolean }) {
  const t = useFloating(dim, 0, occupied);
  const colors = darkColors;
  if (!t) return null;
  return (
    <group position={[0, 0, t.z]}>
      <TileMesh
        x={t.x}
        y={t.y}
        letter={t.letter}
        blank={t.blank}
        score={t.score}
        color={t.blank ? colors.previewBlankTile : colors.preview}
        text={t.blank ? colors.previewBlankText : colors.previewText}
        blankText={colors.previewBlankText}
      />
    </group>
  );
}

// The unseen tiles beside the board (the full view), a little smaller.
export function LagoonUnseen({ tiles, dim, scores }: { tiles: string[]; dim: number; scores: Map<string, number> }) {
  const tint = useTint();
  const colors = useColors();
  const x0 = dim / 2 + 1.2;
  return (
    <>
      {tiles.map((l, i) => {
        const [x, y] = unseenAt(i, x0, dim);
        return (
          <group key={i} position={[x, y, 0]} scale={0.85}>
            <TileMesh x={0} y={0} letter={l} blank={l === "?"} score={scores.get(l) ?? 0} color={tint(colors.tile)} blankText={tint(colors.blankText)} />
          </group>
        );
      })}
    </>
  );
}

