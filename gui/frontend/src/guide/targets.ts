// The controls the guide's steps point at, each with where to find it
// when it isn't on screen. A component marks its control with
// {...guide("name")}; gui/guide_test.go checks that every name here is
// marked somewhere, so a step can't point at a control that's gone.
import { isWeb } from "../phone";

// The desktop app's header leaves these buttons to the menu where the
// window is too narrow for them (fit.ts); the browser's keeps them.
const orMenu = (item: string) => (isWeb ? "" : `, or ${item} in the menu if the window is too narrow for the button`);

export const targets = {
  load: "The box at the top, beside the app's name",
  "new-game": "The + button at the top",
  "save-gcg": `The floppy disk at the top, once a game is loaded${orMenu("File > Save")}`,
  "download-gcg": "The arrow beside the floppy disk at the top, once a game is loaded",
  library: `The Library button at the top${orMenu("File > Library")}`,
  volunteer: `The Volunteer button at the top${orMenu("Game > Volunteer…")}`,
  settings: "The gear at the top right",
  board: "The board, once a game is loaded",
  "play-bar": "In the right panel, over the moves, while you place a play or pick a move",
  "turn-panel": "On the right, above the moves, while a game is going",
  rack: "In the panel on the right, above the moves, while a game is going",
  note: "In the panel on the right, once a move has been made from the turn shown",
  "other-moves": "Under the rack, in the panel on the right",
  scorecard: "The scorecard, on the left (or on the right in a narrow window)",
  unseen: "Under the scorecard: the tiles you can't see",
  moves: "The moves, on the right",
  simulate: "Above the moves, while the bag holds tiles and the rack is set",
  "search-settings": "The gear above the moves, at the right",
  details: "Above the moves, once a sim has run here",
  pinned: "Above the moves, once you have pinned a play",
  infer: "Above the moves, after the opponent's first move",
  explain: "Above the moves, with 2 or more tiles in the bag",
  "sim-read": "In the Inference panel, once a read has finished",
  "sim-compare": "In the Inference panel, beside Sim with this read",
  peg: "Above the moves, with 1 to 6 tiles in the bag",
  explore: "Above the moves, once a pre-endgame has results",
  endgame: "Above the moves, once the bag is empty",
  analyze: "Beside the scorecard's title",
} as const;

export type Target = keyof typeof targets;

// The attribute that marks a control as the target t.
export function guide(t: Target): { "data-guide": Target } {
  return { "data-guide": t };
}
