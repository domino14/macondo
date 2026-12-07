// Tiles as the app writes them, as Macondo does: one letter each ("A", a
// blank's "a", "?"), or a tile of several letters in brackets, "[CH]"
// (Spanish and Catalan), the way the alphabet, racks, the unseen tiles and
// plays have it.

// A rack's (or any run of tiles') tiles: "[CH]AE?" is "[CH]", "A", "E",
// "?".
export function splitRack(rack: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < rack.length; i++) {
    const j = rack[i] === "[" ? rack.indexOf("]", i) : -1;
    if (j > i) {
      out.push(rack.slice(i, j + 1));
      i = j;
    } else out.push(rack[i]);
  }
  return out;
}

// A tile's face, as it's drawn: "[CH]" is "CH".
export function tileFace(tile: string): string {
  return tile.length > 1 ? tile.replace(/[[\]]/g, "") : tile;
}
