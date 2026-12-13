import type { ReactNode } from "react";
import { Table } from "@mantine/core";

// A move in a table, as two cells: its coordinates, then its word, so the
// coordinates and the words of every row start at the same place. An
// exchange or a pass, which has no coordinates, takes the word's cell.
// A table using it heads them with <MoveHeader />.

// splitMove is a move's text as its coordinates and its word: "8D WORD"
// is ["8D", "WORD"], "(exch ABC)" is ["", "(exch ABC)"].
export function splitMove(text: string): [string, string] {
  const t = text.trim();
  if (t.startsWith("(")) return ["", t];
  const i = t.indexOf(" ");
  if (i < 0) return ["", t];
  return [t.slice(0, i), t.slice(i + 1).trim()];
}

// The two cells; after (badges, icons) follows the word in its cell.
export function MoveCells({ move, bold, after, word }: { move: string; bold?: boolean; after?: ReactNode; word?: (w: string) => ReactNode }) {
  const [coords, w] = splitMove(move);
  return (
    <>
      <Table.Td ff="monospace" pr={0} style={{ whiteSpace: "nowrap" }}>
        {coords}
      </Table.Td>
      <Table.Td ff="monospace" fw={bold ? 700 : undefined} style={{ whiteSpace: "nowrap" }}>
        {word ? word(w) : w}
        {after}
      </Table.Td>
    </>
  );
}

// The heading over a move's two cells.
export function MoveHeader({ label = "Move" }: { label?: string }) {
  return <Table.Th colSpan={2}>{label}</Table.Th>;
}
