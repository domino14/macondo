// Clocks: the players' times in a game against the computer with a clock
// (GameView.clock, as of when the view was made), counting down here
// between views. Over time shows less than nothing, in red.
import { useEffect, useMemo, useState } from "react";
import { Group, Paper, Text } from "@mantine/core";
import { useApp } from "../store";

// clockText is a time left, in milliseconds, as m:ss (a minus over time).
export function clockText(ms: number): string {
  const over = ms < 0;
  // Counting down: a second shows until it's gone; over, once it's begun.
  const s = over ? Math.floor(-ms / 1000) : Math.ceil(ms / 1000);
  const text = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  return over ? `−${text}` : text;
}

export function Clocks() {
  const game = useApp((s) => s.game);
  const clock = game?.clock ?? null;
  // When the view came: the running time counts from there.
  const since = useMemo(() => performance.now(), [clock]);
  const [now, setNow] = useState(since);
  useEffect(() => {
    if (!clock || clock.running < 0) return;
    const id = setInterval(() => setNow(performance.now()), 200);
    return () => clearInterval(id);
  }, [clock]);
  if (!game || !clock) return null;
  const left = (p: number) => clock.left[p] - (clock.running === p ? Math.max(now - since, 0) : 0);
  return (
    <Paper withBorder p="xs">
      <Group justify="space-around" wrap="nowrap">
        {[0, 1].map((p) => (
          <div key={p} style={{ textAlign: "center", opacity: clock.running === p ? 1 : 0.6 }}>
            <Text size="xs" c="dimmed" truncate>
              {game.players[p] ?? `Player ${p + 1}`}
            </Text>
            <Text fw={clock.running === p ? 700 : 400} c={left(p) < 0 ? "red" : undefined} style={{ fontVariantNumeric: "tabular-nums", fontSize: 22 }}>
              {clockText(left(p))}
            </Text>
          </div>
        ))}
      </Group>
    </Paper>
  );
}
