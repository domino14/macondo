import { Html } from "@react-three/drei";
import { IconArrowDown, IconArrowsShuffle } from "@tabler/icons-react";
import { useApp } from "../store";
import "./rackButtons.css";

// The buttons either side of the rack, as on liwords: on the left, an
// arrow down that takes back the tiles placed on the board this turn (the
// Down key too); on the right, a shuffle of the rack (the Up key). Drawn
// in the page over the board, at the rack's ends, whatever the view.
// (Html draws them in a React root of their own: plain buttons, not
// Mantine's, whose theme doesn't reach it.)
export function RackButtons({ left, right }: { left: [number, number, number]; right: [number, number, number] }) {
  const canRecall = useApp((s) => s.placed.length > 0 || !!s.selected);
  const { recallTiles, shuffleRack } = useApp.getState();
  return (
    <>
      <Html position={left} center zIndexRange={[100, 0]}>
        <button className="rack-btn" title="Take the tiles back (↓)" disabled={!canRecall} onClick={recallTiles}>
          <IconArrowDown size={18} stroke={2.2} />
        </button>
      </Html>
      <Html position={right} center zIndexRange={[100, 0]}>
        <button className="rack-btn" title="Shuffle the rack (↑)" onClick={shuffleRack}>
          <IconArrowsShuffle size={18} stroke={2.2} />
        </button>
      </Html>
    </>
  );
}
