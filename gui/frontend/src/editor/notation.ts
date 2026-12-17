import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";

// tilesOf is the tiles a play written as the shell writes plays places:
// "8D Q(A)T" (coordinates, then the word; a tile already on the board in
// parentheses; a blank in lower case, or after a "?" for a tile without
// case, "?5"; a tile of several letters in brackets, "[CH]"). None for a
// pass or an exchange, "(Pass)", "(exch ABC)", or what doesn't read.
export function tilesOf(play: string, dim: number, scores: Map<string, number>): Tile[] {
  const m = play.trim().match(/^(\S+)\s+(\S+)$/);
  if (!m || m[1].startsWith("(")) return [];
  const [, coords, word] = m;
  const across = /^\d/.test(coords);
  const c = across ? coords.match(/^(\d+)([A-Z])$/) : coords.match(/^([A-Z])(\d+)$/);
  if (!c) return [];
  let row = Number(across ? c[1] : c[2]) - 1;
  let col = (across ? c[2] : c[1]).charCodeAt(0) - 65;
  const out: Tile[] = [];
  let through = false;
  for (let i = 0; i < word.length; i++) {
    const ch = word[i];
    if (ch === "(") {
      through = true;
      continue;
    }
    if (ch === ")") {
      through = false;
      continue;
    }
    // OMGNums' blank played as a tile without case: ?5, ?[13].
    const q = ch === "?" && i + 1 < word.length;
    if (q) i++;
    let letter = word[i];
    if (letter === "[") {
      const j = word.indexOf("]", i);
      if (j < 0) return [];
      letter = word.slice(i, j + 1);
      i = j;
    }
    if (q) letter = `?${letter}`;
    if (!through) {
      if (row >= dim || col >= dim) return [];
      const blank = q || letter !== letter.toUpperCase();
      out.push({ row, col, letter, blank, score: blank ? 0 : (scores.get(letter.toUpperCase()) ?? 0) });
    }
    if (across) col++;
    else row++;
  }
  return out;
}
