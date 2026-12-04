import { useMemo } from "react";
import { RoundedBox } from "@react-three/drei";
import { bonusLabel, colors } from "./colors";
import { glyph } from "./glyphs";

// The minimal style: flat squares, short rounded tiles, flat letters.

// Where a square's centre is: the board lies in the xy plane, row 0 at the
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

export function Squares({ bonuses }: { bonuses: string[][] }) {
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

export function Rack({ rack, dim, scores }: { rack: string; dim: number; scores: Map<string, number> }) {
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
export function splitRack(rack: string): string[] {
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

