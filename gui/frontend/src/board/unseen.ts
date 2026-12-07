// The unseen tiles (the bag and the opponent's rack), laid beside the
// board in the full view, as Macondo's render lays them: in the
// alphabet's order, a few to a row, to the right of the board. The board's
// units are its squares.

// How many tiles a row holds, and how far apart they are.
export const UNSEEN_COLS = 7;
export const UNSEEN_PITCH = 0.95;

// The tiles in order: each letter as many times as it's unseen.
export function unseenTiles(alphabet: { letter: string }[], unseen: Record<string, number | undefined>): string[] {
  return alphabet.flatMap((a) => Array.from({ length: unseen[a.letter] ?? 0 }, () => a.letter));
}

// Where the i-th tile's middle goes, from the left edge x0 of the area and
// the top of the board (dim squares tall).
export function unseenAt(i: number, x0: number, dim: number): [number, number] {
  return [x0 + UNSEEN_PITCH / 2 + (i % UNSEEN_COLS) * UNSEEN_PITCH, dim / 2 - UNSEEN_PITCH / 2 - Math.floor(i / UNSEEN_COLS) * UNSEEN_PITCH];
}

// The area's width.
export const UNSEEN_WIDTH = UNSEEN_COLS * UNSEEN_PITCH;
