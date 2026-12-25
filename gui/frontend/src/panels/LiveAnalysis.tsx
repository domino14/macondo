import { type MouseEvent, useEffect, useState } from "react";
import { Badge, Group, NumberInput, Table, Text } from "@mantine/core";
import type { AnalyzedTurn, GameView, GenMove, LivePlay } from "../../bindings/github.com/domino14/macondo/gui/models";
import { winText } from "../simText";
import { roundNumbers } from "./rounds";
import { MoveCells, MoveHeader } from "./MoveCells";

// A game's analysis as it goes, as the volunteer screen and the game's
// analysis panel show it: the sim's leading plays, and the turns analyzed.

// useNow is the time, every second.
export function useNow(): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  return now;
}

// duration writes a time: 42 s, 3 min 05 s, 2 h 14 min.
export function duration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${String(s % 60).padStart(2, "0")} s`;
  const h = Math.floor(m / 60);
  return `${h} h ${String(m % 60).padStart(2, "0")} min`;
}

export const count = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 0 });

export const searchNames: Record<string, string> = { sim: "Simming", peg: "Solving the pre-endgame", endgame: "Solving the endgame" };
export const mistakeColors: Record<string, string> = { Small: "yellow", Medium: "orange", Large: "red" };

// The sim's leading plays, the move made highlighted; the one the pointer
// is on is told to onHover, and one clicked to onPick (picked: those picked).
export function LivePlays({
  plays,
  onHover,
  onPick,
  picked,
}: {
  plays: LivePlay[];
  onHover: (p: LivePlay | null) => void;
  onPick?: (e: MouseEvent, p: LivePlay) => void;
  picked?: (m: GenMove) => boolean;
}) {
  return (
    <Table fz="xs" verticalSpacing={2} highlightOnHover>
      <Table.Thead>
        <Table.Tr>
          <MoveHeader label="Play" />
          <Table.Th ta="right">Win %</Table.Th>
          <Table.Th ta="right">Equity</Table.Th>
          <Table.Th ta="right">Rollouts</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody onMouseLeave={() => onHover(null)}>
        {plays.map((p) => (
          <Table.Tr
            key={p.move.siu}
            onMouseEnter={() => onHover(p)}
            onClick={onPick && ((e) => onPick(e, p))}
            bg={picked?.(p.move) ? "var(--mantine-color-teal-light)" : p.played ? "var(--mantine-color-blue-light)" : undefined}
            style={onPick ? { cursor: "pointer" } : undefined}
          >
            <MoveCells
              move={p.move.move}
              after={
                p.played && (
                  <Badge ml={4} size="xs" variant="light">
                    played
                  </Badge>
                )
              }
            />
            <Table.Td ta="right">{winText(p.win)}</Table.Td>
            <Table.Td ta="right">{p.equity.toFixed(1)}</Table.Td>
            <Table.Td ta="right">{count(p.iters)}</Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

// What a move cost: "best", or the win % (or points) lost and the
// mistake's size.
export function Cost({ optimal, winLoss, spreadLoss, mistake }: { optimal: boolean; winLoss: number; spreadLoss: number; mistake: string }) {
  if (optimal) {
    return (
      <Text size="xs" c="green">
        best
      </Text>
    );
  }
  return (
    <Group gap={4} justify="flex-end" wrap="nowrap">
      <span>{spreadLoss > 0 ? `${spreadLoss} pts` : `${winLoss.toFixed(1)}%`}</span>
      {mistake && (
        <Badge size="xs" color={mistakeColors[mistake] ?? "gray"} variant="light">
          {mistake}
        </Badge>
      )}
    </Group>
  );
}

// The turns analyzed so far, the latest first; a turn clicked is told to
// onClick.
export function AnalyzedTurns({ turns, game, onClick }: { turns: AnalyzedTurn[]; game: GameView | null; onClick?: (turn: number) => void }) {
  // Numbered as the scorecard's rounds, both players' turns in one.
  const rounds = game ? roundNumbers(game) : [];
  return (
    <Table fz="xs" verticalSpacing={2} highlightOnHover={!!onClick}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>#</Table.Th>
          <MoveHeader label="Played" />
          <MoveHeader label="Best" />
          <Table.Th ta="right">Cost</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {[...turns].reverse().map((t) => (
          <Table.Tr key={t.turn} onClick={onClick ? () => onClick(t.turn) : undefined} style={onClick ? { cursor: "pointer" } : undefined}>
            <Table.Td>{rounds[t.turn] ?? t.turn + 1}</Table.Td>
            <MoveCells move={game?.turns[t.turn]?.move ?? ""} />
            <MoveCells move={t.optimal ? "" : t.best} />
            <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
              <Cost optimal={t.optimal} winLoss={t.winLoss} spreadLoss={t.spreadLoss} mistake={t.mistake} />
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

// How full the bag may be for a sim's rollouts to search the endgames they
// reach, rather than play them out statically; 0 none.
export function LeafBagInput({ value, onChange, disabled, w, size }: { value: number; onChange: (n: number) => void; disabled?: boolean; w?: number; size?: "xs" | "sm" }) {
  return (
    <NumberInput
      size={size}
      w={w}
      label="Solve endgames from"
      description="Tiles in the bag or fewer: rollouts from there solve the endgames they reach (more is slower: about 17 times from 7); 0 solves none"
      rightSection={<Text size="xs" c="dimmed">in the bag</Text>}
      rightSectionWidth={70}
      min={0}
      max={20}
      disabled={disabled}
      value={value}
      onChange={(v) => onChange(typeof v === "number" ? Math.max(0, v) : 0)}
    />
  );
}
