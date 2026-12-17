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

// The game's tiles drawn as another (OMGNums' ⊕, the choice tile ± played
// as +, drawn +), and those played from another rack tile (⊕ from ±); set
// as a game loads.
type TileInfo = { letter: string; face: string; rack: string };
let faces = new Map<string, string>();
let rackOf = new Map<string, string>();
export function setTileFaces(alphabet: TileInfo[]) {
  faces = new Map(alphabet.filter((a) => a.face).map((a) => [a.letter, a.face]));
  rackOf = new Map(alphabet.filter((a) => a.rack).map((a) => [a.letter, a.rack]));
}

// The rack tile a letter is played from: ± for ⊕, else the letter.
export function rackTile(letter: string): string {
  return rackOf.get(letter) ?? letter;
}

// The face of the choice tile a tile on the board was played from, which
// marks it in a corner: "±" for ⊕ (so it isn't taken for a +), "×÷" for
// ⊗; undefined for any other tile.
export function choiceMark(letter: string): string | undefined {
  const r = rackOf.get(letter);
  return r ? tileFace(r) : undefined;
}

// The tiles played from another, by the tile they're played from: ± has
// ⊕ and ⊖. A tile with some is a choice tile, played as one of them.
export function choicesOf(tile: string): string[] {
  return [...rackOf].filter(([, r]) => r === tile).map(([l]) => l);
}

// Whether a letter has case: a blank played as one is in lower case, and
// one played as a tile without (OMGNums' 5, [13], +) is written after a
// "?" (?5, ?[13]).
const hasCase = (letter: string) => letter.toLowerCase() !== letter.toUpperCase();

// A blank played as letter, as Macondo writes it: "a", "[ch]", "?5".
export function blankAs(letter: string): string {
  return hasCase(letter) ? letter.toLowerCase() : `?${letter}`;
}

// A tile played on the board as written ("A", "a", "?5", "?[13]"): its
// letter (upper case) and whether it's a blank.
export function playedTile(tile: string): { letter: string; blank: boolean } {
  if (tile.length > 1 && tile[0] === "?") return { letter: tile.slice(1), blank: true };
  return { letter: tile.toUpperCase(), blank: tile !== "?" && tile !== tile.toUpperCase() };
}

// The tiles of a play's word as written ("?5+?[13]", "[ch]AT", ".A"):
// "?5", "+", "?[13]"; "[ch]", "A", "T"; ".", "A". A "?" starts a blank
// played as the tile after it.
export function splitPlayed(word: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < word.length; i++) {
    if (word[i] === "?" && i + 1 < word.length) {
      const [t] = splitRack(word.slice(i + 1));
      out.push(`?${t}`);
      i += t.length;
    } else {
      const [t] = splitRack(word.slice(i));
      out.push(t);
      i += t.length - 1;
    }
  }
  return out;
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

// A tile's face, as it's drawn: "[CH]" is "CH", "QU" itself; in OMGNums
// "[13]" is "13", a blank's "?5" is "5", and ⊕ is "+".
export function tileFace(tile: string): string {
  if (tile.length > 1 && tile[0] === "?") tile = tile.slice(1);
  tile = faces.get(tile) ?? tile;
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

// Tiles typed in a text box, upper case; in OMGNums, - is −, * and x
// are × and / is ÷.
export function typedTiles(text: string, omgnums: boolean): string {
  const t = text.toUpperCase();
  return omgnums ? t.replace(/-/g, "−").replace(/[*X]/g, "×").replace(/\//g, "÷") : t;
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
