import { RoundedBox } from "@react-three/drei";
import { at } from "./lagoon";
import { glyph } from "./glyphs";
import { useScheme } from "./look";

// The score of the play on the board, on the square before its word (left
// of one across, above one down), as on liwords.
export type Mark = { row: number; col: number; score: number };

// liwords' colors for it, in its light and dark modes.
export const markColors = {
  light: { bg: "#e5ffdf", text: "#449e2d" },
  dark: { bg: "#24542d", text: "#b2e49b" },
};

// In the 3D boards: a flat plate on the square.
export function ScoreMark3D({ mark, dim, z }: { mark: Mark; dim: number; z: number }) {
  const { bg, text } = markColors[useScheme()];
  const [x, y] = at(mark.row, mark.col, dim);
  const label = String(mark.score);
  return (
    <group position={[x, y, z + 0.06]}>
      <RoundedBox args={[0.9, 0.72, 0.08]} radius={0.035} smoothness={3}>
        <meshBasicMaterial color={text} />
      </RoundedBox>
      <RoundedBox args={[0.84, 0.66, 0.08]} radius={0.035} smoothness={3} position={[0, 0, 0.01]}>
        <meshBasicMaterial color={bg} />
      </RoundedBox>
      <mesh geometry={glyph(label, label.length > 2 ? 0.27 : 0.36)} position={[0, 0, 0.07]}>
        <meshBasicMaterial color={text} />
      </mesh>
    </group>
  );
}
