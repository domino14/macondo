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

// The tiles of `rack` less those of `tiles`, as many of each as it has.
export function without(rack: string, tiles: string): string {
  const out = splitRack(rack);
  for (const t of splitRack(tiles)) {
    const i = out.indexOf(t);
    if (i >= 0) out.splice(i, 1);
  }
  return out.join("");
}

// A rack to show, the tiles the record knows first, then those drawn at
// random (faded): shown is the rack, or what a move leaves of it, full the
// whole rack and drawn its tiles drawn at random. A tile the rack has both
// known and drawn counts as known.
export function knownFirst(shown: string, full: string, drawn: string): { rack: string; faded: number } {
  const known = splitRack(without(full, drawn));
  const k: string[] = [];
  const d: string[] = [];
  for (const t of splitRack(shown)) {
    const i = known.indexOf(t);
    if (i >= 0) {
      known.splice(i, 1);
      k.push(t);
    } else d.push(t);
  }
  return { rack: [...k, ...d].join(""), faded: d.length };
}
