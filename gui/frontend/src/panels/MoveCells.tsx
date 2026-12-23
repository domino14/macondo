import { useLayoutEffect, type ReactNode, type RefObject } from "react";
import { Badge, Table, Tooltip } from "@mantine/core";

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
// sticky: they stay at the left while the table scrolls sideways, in a
// table of class stick-move (useStickyMove; rows.css).
export function MoveCells({ move, bold, after, word, sticky }: { move: string; bold?: boolean; after?: ReactNode; word?: (w: string) => ReactNode; sticky?: boolean }) {
  const [coords, w] = splitMove(move);
  return (
    <>
      <Table.Td className={sticky ? "stick stick-coords" : undefined} ff="monospace" pr={0} style={{ whiteSpace: "nowrap" }}>
        {coords}
      </Table.Td>
      <Table.Td className={sticky ? "stick stick-word" : undefined} ff="monospace" fw={bold ? 700 : undefined} style={{ whiteSpace: "nowrap" }}>
        {word ? word(w) : w}
        {after}
      </Table.Td>
    </>
  );
}

// The heading over a move's two cells; sticky as MoveCells'.
export function MoveHeader({ label = "Move", sticky }: { label?: string; sticky?: boolean }) {
  return (
    <Table.Th className={sticky ? "stick stick-coords" : undefined} colSpan={2}>
      {label}
    </Table.Th>
  );
}

// useStickyMove keeps a table's move at its left while it scrolls
// sideways (a phone's: the columns don't fit), when on: its table has the
// class stick-move, its cells sticky (MoveCells, MoveHeader), and a cell
// of class stick-rank before them, if any, too. Each sticks where it
// starts, past those before it: their widths, measured on the first row
// (the offsets would move with the scroll).
export function useStickyMove(table: RefObject<HTMLTableElement | null>, on: boolean) {
  useLayoutEffect(() => {
    const t = table.current;
    const row = t?.tBodies[0]?.rows[0];
    if (!t || !row || !on) return;
    const rank = row.querySelector<HTMLElement>(".stick-rank")?.offsetWidth ?? 0;
    const coords = row.querySelector<HTMLElement>(".stick-coords")?.offsetWidth ?? 0;
    t.style.setProperty("--stick-coords", `${rank}px`);
    t.style.setProperty("--stick-word", `${rank + coords}px`);
  });
}

// The mark on the move the game has at the position listed.
export function PlayedBadge({ phony }: { phony?: boolean }) {
  return (
    <Tooltip label={phony ? "The move played here, which isn't valid" : "The move played here"}>
      <Badge size="xs" variant="light" color="blue" ml={6} tt="none" style={{ fontFamily: "var(--mantine-font-family)", verticalAlign: "middle" }}>
        played
      </Badge>
    </Tooltip>
  );
}

// useKeptRows measures a table's header and rows, for where its rows of
// class sim-pin (those kept in view; rows.css) stop.
export function useKeptRows(table: RefObject<HTMLTableElement | null>) {
  useLayoutEffect(() => {
    const t = table.current;
    const head = t?.tHead?.offsetHeight;
    const r = t?.tBodies[0]?.rows[0]?.offsetHeight;
    if (!t || !head || !r) return;
    t.style.setProperty("--pin-head", `${head}px`);
    t.style.setProperty("--pin-row", `${r}px`);
    // The scroll area's room for its scrollbar, under the rows kept at
    // the bottom, which they'd stop above.
    const view = t.closest(".mantine-ScrollArea-viewport");
    t.style.setProperty("--pin-pad", view ? getComputedStyle(view).paddingBottom : "0px");
  });
}
