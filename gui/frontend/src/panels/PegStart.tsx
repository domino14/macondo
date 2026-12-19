import { useEffect, useRef, useState } from "react";
import { Alert, Badge, Button, Checkbox, Group, Loader, Modal, Radio, ScrollArea, Stack, Text, TextInput } from "@mantine/core";
import { IconPinFilled } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { GenMove } from "../../bindings/github.com/domino14/macondo/gui/models";
import { listDone, posKey, useApp } from "../store";
import { orderProblem } from "./pegSettings";
import type { PegSelection } from "./Peg";

// From this many tiles in the bag, solving every play takes far too long:
// the plays are picked to begin with, and every play is a warned choice.
// With fewer, every play is.
export const pegSlowFrom = 3;

type Choice = { move: GenMove; why: string; on: boolean };

// The plays a pre-endgame can be solved for: the move played here (picked
// to begin with), those pinned (always solved), and the sim's best (else
// the best by static equity), none of them picked to begin with; or every
// play, chosen to begin with when there are few tiles in the bag and
// warned against when there are more (pegSlowFrom). For one play, only one order of the bag can be solved, and
// explained. The settings it opens come back to it, the plays still picked.
export function PegStart({ opened, onClose, onSettings }: { opened: boolean; onClose: () => void; onSettings: (sel: PegSelection) => void }) {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const sim = useApp((s) => s.sim);
  const pinnedAll = useApp((s) => s.pinned);
  const pins = (game && pinnedAll[posKey({ game, turn })]) || [];
  const startPeg = useApp((s) => s.startPeg);
  const [choices, setChoices] = useState<Choice[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const [order, setOrder] = useState("");
  // The move played here is solved unless unchecked.
  const [playedOn, setPlayedOn] = useState(true);
  // Set while the settings it opened are open: back from them, the plays
  // picked are kept.
  const inSettings = useRef(false);
  useEffect(() => {
    if (!opened || !game) return;
    if (inSettings.current) {
      inSettings.current = false;
      return;
    }
    setChoices(null);
    setError(null);
    setAll(game.positions[turn].inBag < pegSlowFrom);
    setOrder("");
    setPlayedOn(true);
    const pos = game.positions[turn];
    // The move played here is solved whatever is picked: not listed twice.
    const played = turn < game.turns.length && game.turns[turn].player === pos.onTurn ? game.turns[turn].move.trim() : null;
    const pinned = new Set(pins.map((p) => p.move.siu));
    const fill = (best: GenMove[], why: (i: number) => string) => {
      const out: Choice[] = pins.map((p) => ({ move: p.move, why: "pinned", on: true }));
      let n = 0;
      for (const m of best) {
        if (pinned.has(m.siu) || m.move.trim() === played) continue;
        out.push({ move: m, why: why(n), on: false });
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
      listDone()
        .then(() => GameService.Moves(turn, 15, false))
        .then((l) => fill(l.moves ?? [], () => "equity"))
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
  // One play to solve (picked, pinned, or played here): one order of the
  // bag can be solved for it alone.
  const solving = chosen.length + (played && playedOn ? 1 : 0);
  const one = !all && solving === 1;
  const ordered = one && order !== "";
  const problem = ordered ? orderProblem(order, pos) : null;
  const slow = inBag >= pegSlowFrom;
  // Checking a play while every play is chosen picks that play alone (and
  // those pinned).
  const pickOnly = (siu: string | null) => {
    setAll(false);
    setPlayedOn(siu === null);
    setChoices((cs) => (cs ?? []).map((c) => (c.why === "pinned" ? c : { ...c, on: c.move.siu === siu })));
  };
  const togglePlayed = () => (all ? pickOnly(null) : setPlayedOn((on) => !on));
  const toggleOne = (siu: string) => (all ? pickOnly(siu) : toggle(siu));
  const toggle = (siu: string) => setChoices((cs) => (cs ?? []).map((c) => (c.move.siu === siu && c.why !== "pinned" ? { ...c, on: !c.on } : c)));
  return (
    <Modal opened={opened} onClose={onClose} title={
        <Text fw={600}>
          Pre-endgame: {inBag} tile{inBag === 1 ? "" : "s"} in the bag
        </Text>
      } size="md">
      <Stack gap="sm">
        <Text size="sm">
          Each play is valued over up to {orders.toLocaleString()} order{orders === 1 ? "" : "s"} the bag could be drawn in, an endgame solved for each
          {slow ? ": solving every play takes a very long time. Pick the plays to solve." : ". Solve every play, or pick the plays to solve."}
        </Text>
        {error && <Alert color="red">{error}</Alert>}
        {!choices && !error && <Loader size="sm" />}
        {choices && (
          <ScrollArea.Autosize mah={260}>
            <Stack gap={4}>
              {played && (
                <Checkbox
                  checked={playedOn || all}
                  onChange={togglePlayed}
                  label={
                    <Group gap={6} wrap="nowrap">
                      <Text ff="monospace" size="sm">
                        {played}
                      </Text>
                      <Badge size="xs" variant="light" color="gray">
                        played here
                      </Badge>
                    </Group>
                  }
                />
              )}
              {choices.map((c) => (
                <Checkbox
                  key={c.move.siu}
                  checked={c.on || all}
                  disabled={c.why === "pinned"}
                  onChange={() => toggleOne(c.move.siu)}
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
        <TextInput
          size="xs"
          label="Only this order of the bag"
          description={
            one
              ? "For the one play picked: the bag's tiles in the order they're drawn. Only that order is solved, and explained"
              : "Pick a single play to solve only one order of the bag"
          }
          placeholder="All orders"
          disabled={!one}
          value={one ? order : ""}
          error={problem}
          onChange={(e) => setOrder(e.currentTarget.value.toUpperCase().replace(/\s/g, ""))}
        />
        <Radio.Group value={all ? "all" : "picked"} onChange={(v) => setAll(v === "all")}>
          <Stack gap={6}>
            <Radio value="picked" label="The plays checked" />
            <Radio
              value="all"
              label={slow ? "Every play (not recommended)" : "Every play"}
              description={slow ? `An exhaustive solve: with ${inBag} tiles in the bag it can take hours, or far longer.` : undefined}
            />
          </Stack>
        </Radio.Group>
        <Group justify="space-between">
          <Button
            variant="subtle"
            size="xs"
            onClick={() => {
              inSettings.current = true;
              onSettings({ every: all, plays: solving, oneOrder: ordered });
            }}
          >
            Pre-endgame settings
          </Button>
          <Group gap="xs">
            <Button variant="default" size="xs" onClick={onClose}>
              Cancel
            </Button>
            <Button
              size="xs"
              color={all && slow ? "red" : undefined}
              disabled={(!all && solving === 0) || !!problem}
              onClick={() => {
                startPeg({ plays: chosen.map((c) => c.move.siu), all, eventuality: ordered ? order : "", skipPlayed: !all && !playedOn });
                onClose();
              }}
            >
              {all
                ? "Solve every play"
                : ordered
                  ? "Solve this order"
                  : `Solve ${solving} play${solving === 1 ? "" : "s"}`}
            </Button>
          </Group>
        </Group>
      </Stack>
    </Modal>
  );
}
