// The board's colors: squares by bonus, tiles, and highlights.
export const colors = {
  frame: "#1f4e4a",
  square: "#2f6e67",
  bonus: {
    TWS: "#c2453c",
    DWS: "#d98b86",
    TLS: "#2f6fb0",
    DLS: "#8fbbe0",
    "4WS": "#8b2d6b",
    "4LS": "#4a3d9c",
  } as Record<string, string>,
  bonusLabel: "#f5f2ea",
  tile: "#f2d9a6",
  // The last play's tiles: a darker shade of the tiles', as in Studio.
  tileLast: "#e8c46b",
  tileText: "#2b2118",
  blankText: "#b13a2e",
  preview: "#7c4dff",
  previewText: "#ffffff",
  // A blank being placed: a pale tile, its letter the play's color.
  previewBlankTile: "#d1c4e9",
  previewBlankText: "#4527a0",
  // A move that follows it (a reply in a sim's details), on top of it.
  reply: "#00897b",
  replyText: "#ffffff",
  replyBlankTile: "#b2dfdb",
  replyBlankText: "#00695c",
  arrow: "#ff9800",
  coords: "#a9c7c2",
  rack: "#7a4e2d",
  rackTray: "#4f311b",
  rackSlot: "#3f2614",
};

// Short labels for the bonus squares.
export const bonusLabel: Record<string, string> = {
  TWS: "3W",
  DWS: "2W",
  TLS: "3L",
  DLS: "2L",
  "4WS": "4W",
  "4LS": "4L",
};
