import { Html } from "@react-three/drei";
import { IconArrowDown, IconArrowsShuffle } from "@tabler/icons-react";
import { posKey, useApp } from "../store";
import "./rackButtons.css";

// The buttons either side of the rack, as on liwords: on the left, an
// arrow down that takes back the tiles placed on the board this turn (the
// Down key too); on the right, a shuffle of the rack (the Up key). Plain
// buttons, not Mantine's: the 3D board draws them in a React root of
// their own (Html), which Mantine's theme doesn't reach.
export function RecallButton() {
  // Tiles to take back: those placed, a move picked, or the play recorded
  // here (taken off to see the whole rack it was made from, or put back).
  const recorded = useApp((s) => !s.arrow && s.game?.turns[s.turn]?.kind === "play");
  const lifted = useApp((s) => s.lifted !== null && s.lifted === posKey(s));
  const canRecall = useApp((s) => s.placed.length > 0 || !!s.selected) || recorded;
  const title =
    !useApp.getState().placed.length && !useApp.getState().selected && recorded
      ? lifted
        ? "Put the play back on the board (↓)"
        : "Take the play back, to see the whole rack it was made from (↓)"
      : "Take the tiles back (↓)";
  const { recallTiles } = useApp.getState();
  return (
    <button
      className={lifted ? "rack-btn rack-btn-on" : "rack-btn"}
      title={title}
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
