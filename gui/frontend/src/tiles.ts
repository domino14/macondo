// Tiles as the app writes them, as Macondo does: one letter each ("A", a
// blank's "a", "?"), or a tile of several letters, bracketed where it
// could be read as other tiles (Spanish's "[CH]") and bare where it
// can't (Catalan's "QU", "L·L", "NY", as the CGP spec allows), the way
// the alphabet, racks, the unseen tiles and plays have it.

// The game's tiles of several letters written bare (upper case, longest
// first), which a run of tiles is read with; set as a game loads.
let bare: string[] = [];
export function setTileLetters(letters: string[]) {
  bare = letters.filter((l) => l.length > 1 && !l.startsWith("[")).sort((a, b) => b.length - a.length);
}

// A rack's (or any run of tiles') tiles: "[CH]AE?" is "[CH]", "A", "E",
// "?"; in Catalan, "EQUL·L" is "E", "QU", "L·L" (a blank's "qu" too).
export function splitRack(rack: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < rack.length; i++) {
    const j = rack[i] === "[" ? rack.indexOf("]", i) : -1;
    if (j > i) {
      out.push(rack.slice(i, j + 1));
      i = j;
      continue;
    }
    const m = bare.find((t) => rack.slice(i, i + t.length).toUpperCase() === t);
    if (m) {
      out.push(rack.slice(i, i + m.length));
      i += m.length - 1;
    } else out.push(rack[i]);
  }
  return out;
}

// A tile's face, as it's drawn: "[CH]" is "CH", "QU" itself.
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

// Keys for tiles a keyboard doesn't have, used where the key's own
// letter isn't a tile: Catalan's QU on Q, L·L on W, NY on Y and Ç on K,
// and Spanish's CH, LL and RR on 1, 2 and 3, and on K, [ and W: Woogles'
// keys.
const keyTiles: [string, string][] = [
  ["Q", "QU"],
  ["W", "L·L"],
  ["Y", "NY"],
  ["K", "Ç"],
  ["1", "[CH]"],
  ["2", "[LL]"],
  ["3", "[RR]"],
  ["K", "[CH]"],
  ["[", "[LL]"],
  ["W", "[RR]"],
];

// The keys an alphabet types tiles with: key and tile.
export function tileKeys(letters: string[]): [string, string][] {
  return keyTiles.filter(([k, t]) => letters.includes(t) && !letters.includes(k));
}

// The tile a key types (upper case) in an alphabet: its letter, or a tile
// on it.
export function typedTile(key: string, letters: string[]): string {
  const k = key.toUpperCase();
  return tileKeys(letters).find(([kk]) => kk === k)?.[1] ?? k;
}

// What tileKeys says, for people: "1 or K types CH, …".
export function tileKeysNote(letters: string[]): string {
  const by = new Map<string, string[]>();
  for (const [k, t] of tileKeys(letters)) by.set(t, [...(by.get(t) ?? []), k]);
  return [...by].map(([t, ks]) => `${ks.join(" or ")} types ${tileFace(t)}`).join(", ");
}

// tiles in the order of order (a shuffled rack), as far as it has them,
// the rest after.
export function inOrder(tiles: string[], order: string[]): string[] {
  const pool = [...tiles];
  const out: string[] = [];
  for (const t of order) {
    const i = pool.indexOf(t);
    if (i >= 0) {
      out.push(t);
      pool.splice(i, 1);
    }
  }
  return [...out, ...pool];
}
