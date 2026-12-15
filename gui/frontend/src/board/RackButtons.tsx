import { Html } from "@react-three/drei";
import { IconArrowDown, IconArrowsShuffle } from "@tabler/icons-react";
import { useApp } from "../store";
import "./rackButtons.css";

// The buttons either side of the rack, as on liwords: on the left, an
// arrow down that takes back the tiles placed on the board this turn (the
// Down key too); on the right, a shuffle of the rack (the Up key). Plain
// buttons, not Mantine's: the 3D board draws them in a React root of
// their own (Html), which Mantine's theme doesn't reach.
export function RecallButton() {
  // Tiles to take back: those placed, or a move picked.
  const canRecall = useApp((s) => s.placed.length > 0 || !!s.selected);
  const { recallTiles } = useApp.getState();
  return (
    <button
      className="rack-btn"
      title="Take the tiles back (↓)"
      disabled={!canRecall}
      onClick={(e) => {
        e.stopPropagation();
        recallTiles();
      }}
    >
      <IconArrowDown size={22} stroke={2.2} />
    </button>
  );
}

export function ShuffleButton() {
  const { shuffleRack } = useApp.getState();
  return (
    <button
      className="rack-btn"
      title="Shuffle the rack (↑)"
      onClick={(e) => {
        e.stopPropagation();
        shuffleRack();
      }}
    >
      <IconArrowsShuffle size={22} stroke={2.2} />
    </button>
  );
}

// The two in the 3D board, at the rack's ends, whatever the view.
export function RackButtons({ left, right }: { left: [number, number, number]; right: [number, number, number] }) {
  return (
    <>
      <Html position={left} center zIndexRange={[100, 0]}>
        <RecallButton />
      </Html>
      <Html position={right} center zIndexRange={[100, 0]}>
        <ShuffleButton />
      </Html>
    </>
  );
}
