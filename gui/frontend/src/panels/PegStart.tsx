import { useEffect, useState } from "react";
import { Alert, Badge, Button, Checkbox, Group, Loader, Modal, Radio, ScrollArea, Stack, Text } from "@mantine/core";
import { IconPinFilled } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { GenMove } from "../../bindings/github.com/domino14/macondo/gui/models";
import { posKey, useApp } from "../store";

// From this many tiles in the bag, the pre-endgame button asks which plays
// to solve: every play would take far too long.
export const pegAskFrom = 3;

// How many plays are picked to begin with, from the sim or by equity.
const picked = 5;

type Choice = { move: GenMove; why: string; on: boolean };

// The plays a pre-endgame with several tiles in the bag can be solved for:
// those pinned (always solved), the sim's best (else the best by static
// equity), the first few picked; or every play, not recommended.
export function PegStart({ opened, onClose, onSettings }: { opened: boolean; onClose: () => void; onSettings: () => void }) {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const sim = useApp((s) => s.sim);
  const pinnedAll = useApp((s) => s.pinned);
  const pins = (game && pinnedAll[posKey({ game, turn })]) || [];
  const startPeg = useApp((s) => s.startPeg);
  const [choices, setChoices] = useState<Choice[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  useEffect(() => {
    if (!opened || !game) return;
    setChoices(null);
    setError(null);
    setAll(false);
    const pos = game.positions[turn];
    // The move played here is solved whatever is picked: not listed twice.
    const played = turn < game.turns.length && game.turns[turn].player === pos.onTurn ? game.turns[turn].move.trim() : null;
    const pinned = new Set(pins.map((p) => p.move.siu));
    const fill = (best: GenMove[], why: (i: number) => string) => {
      const out: Choice[] = pins.map((p) => ({ move: p.move, why: "pinned", on: true }));
      let n = 0;
      for (const m of best) {
        if (pinned.has(m.siu) || m.move.trim() === played) continue;
        out.push({ move: m, why: why(n), on: n < picked });
        n++;
      }
      setChoices(out);
    };
    const simHere = sim && sim.line === game.line && sim.turn === turn && !sim.running && (sim.plays?.length ?? 0) > 0 ? sim : null;
    if (simHere)
      fill(
        simHere.plays.slice(0, 15).map((p) => p.move),
        (i) => `sim #${i + 1}`,
      );
    else
      GameService.Moves(turn, 15)
        .then((ms) => fill(ms ?? [], () => "equity"))
        .catch((e) => setError(String(e?.message ?? e)));
  }, [opened]);
  if (!game) return null;
  const pos = game.positions[turn];
  const inBag = pos.inBag;
  // The orders of the bag a play is valued over: at most the unseen
  // tiles (the bag and a full rack) taken inBag at a time.
  let orders = 1;
  for (let i = 0; i < inBag; i++) orders *= inBag + 7 - i;
  const played = turn < game.turns.length && game.turns[turn].player === pos.onTurn ? game.turns[turn].move : null;
  const chosen = (choices ?? []).filter((c) => c.on);
  const toggle = (siu: string) => setChoices((cs) => (cs ?? []).map((c) => (c.move.siu === siu && c.why !== "pinned" ? { ...c, on: !c.on } : c)));
  return (
    <Modal opened={opened} onClose={onClose} title={<Text fw={600}>Pre-endgame: {inBag} tiles in the bag</Text>} size="md">
      <Stack gap="sm">
        <Text size="sm">
          With {inBag} tiles in the bag, each play is valued over up to {orders.toLocaleString()} orders they could be drawn in, an endgame solved for
          each: solving every play takes a very long time. Pick the plays to solve.
        </Text>
        {error && <Alert color="red">{error}</Alert>}
        {!choices && !error && <Loader size="sm" />}
        {choices && (
          <ScrollArea.Autosize mah={260}>
            <Stack gap={4}>
              {played && (
                <Checkbox
                  checked
                  disabled
                  label={
                    <Group gap={6} wrap="nowrap">
                      <Text ff="monospace" size="sm">
                        {played}
                      </Text>
                      <Badge size="xs" variant="light" color="gray">
                        played here: always solved
                      </Badge>
                    </Group>
                  }
                />
              )}
              {choices.map((c) => (
                <Checkbox
                  key={c.move.siu}
                  checked={c.on || all}
                  disabled={all || c.why === "pinned"}
                  onChange={() => toggle(c.move.siu)}
                  label={
                    <Group gap={6} wrap="nowrap">
                      {c.why === "pinned" && <IconPinFilled size={11} color="var(--mantine-color-dimmed)" />}
                      <Text ff="monospace" size="sm">
                        {c.move.move.trim()}
                      </Text>
                      <Text size="xs" c="dimmed">
                        {c.move.score}
                      </Text>
                      <Badge size="xs" variant="light" color={c.why === "pinned" ? "violet" : c.why === "equity" ? "gray" : "teal"}>
                        {c.why}
                      </Badge>
                    </Group>
                  }
                />
              ))}
            </Stack>
          </ScrollArea.Autosize>
        )}
        <Text size="xs" c="dimmed">
          To solve another play, pin it: place it on the board and press Pin, or pin it in the moves list. Pinned plays are always solved, and show up
          here.
        </Text>
        <Radio.Group value={all ? "all" : "picked"} onChange={(v) => setAll(v === "all")}>
          <Stack gap={6}>
            <Radio value="picked" label="The plays checked" />
            <Radio
              value="all"
              label="Every play (not recommended)"
              description={`An exhaustive solve: with ${inBag} tiles in the bag it can take hours, or far longer.`}
            />
          </Stack>
        </Radio.Group>
        <Group justify="space-between">
          <Button variant="subtle" size="xs" onClick={onSettings}>
            Pre-endgame settings
          </Button>
          <Group gap="xs">
            <Button variant="default" size="xs" onClick={onClose}>
              Cancel
            </Button>
            <Button
              size="xs"
              color={all ? "red" : undefined}
              disabled={!all && chosen.length === 0 && !played}
              onClick={() => {
                startPeg({ plays: chosen.map((c) => c.move.siu), all });
                onClose();
              }}
            >
              {all ? "Solve every play" : `Solve ${chosen.length + (played ? 1 : 0)} play${chosen.length + (played ? 1 : 0) === 1 ? "" : "s"}`}
            </Button>
          </Group>
        </Group>
      </Stack>
    </Modal>
  );
}
