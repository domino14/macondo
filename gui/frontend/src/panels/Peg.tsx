import { useEffect, useState } from "react";
import {
  Badge,
  Button,
  Divider,
  Fieldset,
  Group,
  Loader,
  Modal,
  NumberInput,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Text,
  TextInput,
  Tooltip,
} from "@mantine/core";
import { IconAlertTriangle, IconCircleCheckFilled, IconHelpCircle, IconPinFilled, IconPlayerStopFilled, IconScissors } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { PegSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { EndgameStep, PegEnding, PegExplanation, PegOrderProgress, PegOutcome, PegPlay, PegStep, PegTile, PegUpdate, Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { clickMove, playMove, usePicks } from "../picks";
import { useApp } from "../store";
import { VirtualRows } from "./VirtualRows";
import { splitRack, tileFace } from "../tiles";

// The pre-endgame: with a few tiles in the bag, each play valued over every
// order the bag's tiles could come out in, the endgame each leads to
// solved. Its answer is each play's wins over those orders, and, for each
// order, how it ends. The later turns are played in one of two ways
// (PegSettings.model, pegAssumes). Pessimistic: the player solving plays
// their best, the opponent replies as if they knew the order, so an order is
// a sure win, a sure draw or one they can lose. Practical: both sides solve
// the pre-endgame from what they can see, so an order is won, drawn, lost,
// or hangs on which of a player's equally good plays is made. Clicking an
// order explains how it plays out.

// What each way of playing the pre-endgame's later turns assumes of the
// opponent, as its settings say it (and the analysis's settings).
export const pegModelHelp = {
  practical:
    "Practical: they solve the pre-endgame from what they can see, as you do at each of your turns; among plays they find equally good, each is as likely",
  pessimistic: "Pessimistic: they know the bag and your rack, and reply as badly for you as they can, so the wins are sure wins",
};

const tileChoices = (most: number, all: string) => [
  ...Array.from({ length: most + 1 }, (_, n) => ({ value: String(n), label: String(n) })),
  { value: "-1", label: all },
];

// What a pre-endgame about to start solves, as the play picker has it:
// every play, or the plays picked (how many), one order of the bag or all.
// The settings opened from the picker grey out those it won't use.
export type PegSelection = { every: boolean; plays: number; oneOrder: boolean };

// Why a setting isn't used by the search `sel` describes; null if it is (or
// there's no selection, as from the gear).
function unused(sel: PegSelection | null | undefined) {
  const one = !!sel && !sel.every && sel.plays === 1;
  return {
    maxTilesLeft: sel && !sel.every ? "Only for every play: the plays you picked are solved whatever they leave in the bag" : null,
    id: sel?.oneOrder ? "With one order of the bag there are no plays to rank between passes, so it solves the full depth in one pass" : null,
    tiebreak: one ? "It tells apart plays with as many wins, and you're solving one" : null,
    cutoff: one ? "It stops plays that can't beat another, and you're solving one" : null,
    skipLoss: sel?.oneOrder ? "With one order of the bag, whether it can lose is its result" : null,
    maxTime: sel?.oneOrder ? "One order of the bag is solved to the end, to explain it" : null,
  };
}

// A setting's description, or why the search won't use it.
const why = (description: string, reason: string | null) => (reason ? `Not used here: ${reason}.` : description);

export function PegSettingsModal({ opened, onClose, selection }: { opened: boolean; onClose: () => void; selection?: PegSelection | null }) {
  const saved = useApp((s) => s.pegSettings);
  const setPegSettings = useApp((s) => s.setPegSettings);
  const [st, setSt] = useState<PegSettings>(saved);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
  }, [opened, saved]);
  const set = (p: Partial<PegSettings>) => setSt(new PegSettings({ ...st, ...p }));
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");
  const off = unused(selection);
  return (
    <Modal opened={opened} onClose={onClose} title="Pre-endgame settings" size="lg" centered>
      <SimpleGrid cols={2} spacing="md">
        <Fieldset legend="The search">
          <Stack gap="xs">
            <NumberInput
              label="Endgame depth"
              description="Plies of each endgame it solves; past them, the game is played out greedily"
              min={1}
              max={25}
              value={st.plies}
              onChange={(v) => set({ plies: num(v) })}
            />
            <Select
              label="How the opponent plays"
              description={practical(st.model) ? pegModelHelp.practical : pegModelHelp.pessimistic}
              data={[
                { value: "pessimistic", label: "Pessimistic: knowing the bag" },
                { value: "practical", label: "Practical: not knowing it" },
              ]}
              value={practical(st.model) ? "practical" : "pessimistic"}
              onChange={(v) => v !== null && set({ model: v })}
              allowDeselect={false}
            />
            <Select
              label="Plays that leave tiles in the bag"
              description={why(
                "When solving every play: those leaving at most this many tiles in the bag. Each one left makes the search much slower",
                off.maxTilesLeft,
              )}
              disabled={!!off.maxTilesLeft}
              data={tileChoices(5, "Any number (slow)")}
              value={String(st.maxTilesLeft)}
              onChange={(v) => v !== null && set({ maxTilesLeft: Number(v) })}
              allowDeselect={false}
            />
            <Select
              label="Later turns with tiles in the bag"
              description={why(
                "After a play that leaves tiles, how many more of your turns before the bag empties are solved; past them, only plays that empty it",
                practical(st.model) ? "The practical way solves every later turn" : null,
              )}
              disabled={practical(st.model)}
              data={tileChoices(3, "All (slow)")}
              value={String(st.nested)}
              onChange={(v) => v !== null && set({ nested: Number(v) })}
              allowDeselect={false}
            />
            <Switch
              label={practical(st.model) ? "Skip passes in later turns" : "Skip your passes in later turns"}
              description={
                practical(st.model)
                  ? "In later turns, either of you tries a pass only right after the other's. Several times faster when plays leave tiles in the bag; it can miss a pass that wins"
                  : "In those later turns, try your pass only right after your opponent's. Faster when plays leave tiles in the bag; it can miss a pass that wins"
              }
              checked={st.skipDeepPass}
              onChange={(e) => set({ skipDeepPass: e.currentTarget.checked })}
            />
            <Switch
              label="Iterative deepening"
              description={why(
                "Solve the whole pre-endgame at 1 ply, then 2, up to the depth: each pass ranks the plays for the next one's cutoffs, and a search stopped early answers with the last pass it finished. Off, it makes one pass at the full depth. Not used for one order of the bag",
                off.id,
              )}
              disabled={!!off.id}
              checked={!st.noID}
              onChange={(e) => set({ noID: !e.currentTarget.checked })}
            />
            <Switch
              label="Deepen each endgame"
              description="Solve each endgame inside at 1 ply, then 2, up to the depth, rather than at the depth alone (as Macondo always did). The same results; it can be faster or slower"
              checked={st.endgameID}
              onChange={(e) => set({ endgameID: e.currentTarget.checked })}
            />
            <Switch
              label="Spread tiebreak"
              description={why("Between plays with as many wins, solve their endgames for the best spread (slower)", off.tiebreak)}
              disabled={!!off.tiebreak}
              checked={!st.noTiebreak}
              onChange={(e) => set({ noTiebreak: !e.currentTarget.checked })}
            />
            <Switch
              label="Stop plays that can't be best"
              description={why(
                "Much faster, when solving several plays. The plays it doesn't stop get the same results as without it; those it stops are marked cut off",
                off.cutoff,
              )}
              disabled={!!off.cutoff}
              checked={st.cutoff}
              onChange={(e) => set({ cutoff: e.currentTarget.checked })}
            />
            <Switch
              label="Stop a play at the first order it can lose"
              description={why("Faster, when all you want are the plays that can't lose", off.skipLoss)}
              disabled={!!off.skipLoss}
              checked={st.skipLoss}
              onChange={(e) => set({ skipLoss: e.currentTarget.checked })}
            />
          </Stack>
        </Fieldset>
        <Stack gap="md">
          <Fieldset legend="This search">
            <Stack gap="xs">
              <TextInput
                label="The opponent's tiles"
                description="Tiles you know are on their rack, for this search"
                placeholder="None known"
                value={st.oppRack}
                onChange={(e) => set({ oppRack: e.currentTarget.value.toUpperCase() })}
              />
            </Stack>
          </Fieldset>
          <Fieldset legend="When to stop">
            <Stack gap="xs">
              <NumberInput
                label="Time limit"
                description={why("Seconds: it answers with what it solved. Not used for one order of the bag", off.maxTime)}
                placeholder="None"
                min={0}
                disabled={!!off.maxTime}
                value={blank(st.maxTime)}
                onChange={(v) => set({ maxTime: num(v) })}
              />
            </Stack>
          </Fieldset>
        </Stack>
      </SimpleGrid>
      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(new PegSettings({ ...useApp.getState().defaults.peg, oppRack: st.oppRack }))}>
          Restore defaults
        </Button>
        <Group gap="xs">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setPegSettings(st);
              onClose();
            }}
          >
            Save
          </Button>
        </Group>
      </Group>
    </Modal>
  );
}

export const practical = (model: string) => model === "practical";

// A count of orders, or of points: whole, or, the practical way's, to a
// tenth.
export const tally = (n: number) => (Math.round(n * 10) / 10).toLocaleString();

export const pct = (p: PegPlay, n: number) => (n > 0 ? (100 * p.points) / n : 0);
// A spread, signed: +12, +0 (a tie), -7.
const signed = (n: number) => (n >= 0 ? `+${n}` : `${n}`);

// What a share of the search's work is called.
const units: Record<string, string> = {
  plays: "plays",
  orderings: "orders of the bag",
  replies: "replies",
  racks: "opponent's racks",
};

// How far through its depth a running search is: "412 of 720 orders of the
// bag (57%)", or the tiebreak's; "" before the engine says.
function pegShare(peg: Pick<PegUpdate, "done" | "total" | "unit" | "stage">) {
  if (!peg.total) return "";
  const share = `${peg.done.toLocaleString()} of ${peg.total.toLocaleString()} ${units[peg.unit] ?? peg.unit} (${Math.floor((100 * peg.done) / peg.total)}%)`;
  return peg.stage === "tiebreak" ? `tiebreak: ${share}` : share;
}

// How the search stands, in a light bar: running (blue: the depth and how
// far through it, the best play so far, endgames solved, time), done
// (green), stopped, or failed.
export function PegStatus({ peg }: { peg: PegUpdate }) {
  const secs = peg.ms / 1000;
  const facts = [peg.endgames > 0 ? `${peg.endgames.toLocaleString()} endgames` : "", secs > 0 ? `${secs.toFixed(0)} s` : ""]
    .filter(Boolean)
    .join(" · ");
  let color: string, icon: React.ReactNode, text: string;
  if (peg.error) {
    [color, icon, text] = ["red", <IconAlertTriangle size={14} />, `The search failed: ${peg.error}`];
  } else if (peg.running) {
    const searching = peg.searching || peg.depth + 1;
    const share = pegShare(peg);
    const at = peg.searching || peg.best ? `Solving depth ${searching} of ${peg.plies}${share ? `: ${share}` : ""}` : "Solving…";
    [color, icon, text] = [
      "blue",
      <Loader size={12} color="blue" />,
      `${at}${peg.best ? ` · best at depth ${peg.depth}: ${peg.best} (${tally(peg.points)} ${practical(peg.model) ? "wins" : "sure wins"})` : ""}${facts ? ` · ${facts}` : ""}`,
    ];
  } else if (!peg.plays?.length) {
    [color, icon, text] = ["gray", <IconPlayerStopFilled size={12} />, "Stopped before it solved a play"];
  } else if (peg.status === "done") {
    [color, icon, text] = [
      "green",
      <IconCircleCheckFilled size={14} />,
      `Solved: ${peg.orderings.toLocaleString()} orders of the bag, endgames ${peg.depth} plies deep${facts ? ` · ${facts}` : ""}`,
    ];
  } else {
    [color, icon, text] = [
      "yellow",
      <IconPlayerStopFilled size={12} />,
      `${peg.status === "movetime" ? "Out of time" : "Stopped"} at depth ${peg.depth} of ${peg.plies}: what it solved so far${facts ? ` · ${facts}` : ""}`,
    ];
  }
  return (
    <Group
      gap={6}
      wrap="nowrap"
      px={8}
      py={4}
      style={{ borderRadius: 6, background: `var(--mantine-color-${color}-light)`, color: `var(--mantine-color-${color}-light-color)` }}
    >
      <span style={{ display: "flex", flexShrink: 0 }}>{icon}</span>
      <Text size="xs" c="inherit">
        {text}
      </Text>
    </Group>
  );
}

// The plays shown while the search runs are a depth's before the last.
export function PrelimNote({ peg }: { peg: PegUpdate }) {
  return (
    <Text size="xs" c="dimmed">
      Results at depth {peg.depth} of {peg.plies}, while depth {peg.depth + 1} is solved: they can change.
    </Text>
  );
}

// The columns of the pre-endgame's plays, header and rows alike.
const pegColumns = "minmax(0, 1fr) 46px 42px 46px";
const pegRow = 26;

export function PegView({ peg }: { peg: PegUpdate }) {
  const selected = useApp((s) => s.selected);
  const exploreOpen = useApp((s) => s.exploreOpen);
  const picks = usePicks();
  const { openExplore } = useApp.getState();
  const plays = peg.plays ?? [];
  // Every play, however many, best first: the list draws those in view.
  // The user's pinned plays sit at their rank, shown beside them, and stay
  // in view at the top or bottom of the list when scrolled past.
  const at = selected ? plays.findIndex((p) => p.move.siu === selected.siu) : -1;
  const row = (p: PegPlay, rank: number) => {
    const n = p.wins + p.draws + p.losses;
    const on = picks.some((m) => m.siu === p.move.siu);
    const pin = p.pinned;
    return (
      <div
        key={p.move.siu}
        className={"vrow" + (on ? " on" : "") + (pin ? " pin" : "")}
        style={{ gridTemplateColumns: pegColumns, height: pegRow, opacity: p.cut ? 0.55 : 1 }}
        onClick={(e) => {
          // The panel, open, shows the play picked.
          if (clickMove(e, p.move) && exploreOpen) openExplore(p.move.siu);
        }}
        onDoubleClick={(e) => playMove(e, p.move)}
      >
        <span className="mono" style={{ fontWeight: p.move.bingo ? 700 : undefined }}>
          {pin && <span className="rank" title={`Its rank: #${rank + 1} of ${plays.length}`}>#{rank + 1}</span>}
          {p.pinned && <IconPinFilled size={11} color="var(--mantine-color-dimmed)" />}
          {p.move.move.trim()}
          <span className="dim">{p.move.score}</span>
        </span>
        {p.cut ? (
          <span className="note" title="Stopped once it couldn't be the best play">
            <IconScissors size={12} />
            cut off
          </span>
        ) : n === 0 ? (
          <span className="note dim" title="It leaves more tiles in the bag than the pre-endgame settings solve plays for">
            not solved
          </span>
        ) : (
          <>
            <span className="r">
              {tally(p.points)}
              <span className="dim">/{tally(n)}</span>
            </span>
            <span className="r">{pct(p, n).toFixed(1)}</span>
            <span className="r">{p.hasSpread ? (p.spread > 0 ? "+" : "") + p.spread.toFixed(1) : ""}</span>
          </>
        )}
      </div>
    );
  };
  return (
    <>
      <Group gap={6} wrap="nowrap">
        <PegMode model={peg.model} />
        <div style={{ flex: 1, minWidth: 0 }}>
          <PegStatus peg={peg} />
        </div>
      </Group>
      {peg.prelim && <PrelimNote peg={peg} />}
      {plays.length > 0 && (
        <>
          <div className="vrows-head">
            <div className="vrow" style={{ gridTemplateColumns: pegColumns, height: pegRow }}>
              <span>Play</span>
              <Tooltip label={pegWins(peg.model)} multiline maw={360}>
                <span className="r">Wins</span>
              </Tooltip>
              <Tooltip label={`The ${practical(peg.model) ? "" : "sure "}wins' share of the orders`}>
                <span className="r">%</span>
              </Tooltip>
              <Tooltip label="The average final spread over the orders, for plays the tiebreak solved for spread">
                <span className="r">Spread</span>
              </Tooltip>
            </div>
          </div>
          <VirtualRows items={plays} rowHeight={pegRow} scrollTo={at} style={{ flex: 1 }} keep={(p) => p.pinned} row={row} />
          <Text size="xs" c="dimmed" mt={4}>
            {plays.length} plays. Click a play to show it on the board; double-click it to play it. Explore, above, for the orders of the bag each play{" "}
            {practical(peg.model) ? "wins and loses" : "is sure to win and can lose"}.
          </Text>
        </>
      )}
    </>
  );
}

// The results of a play for an order of the bag, best first. The
// pessimistic ones assume the player solving plays their best from here,
// without knowing the order, and that the opponent replies as if they knew
// it (pegAssumes): a sure win wins whatever the reply, a sure draw at least
// ties, and "can lose" means a reply beats them, not that they must lose.
// The practical ones are how the order ends when both play their best from
// what they can see, or that it hangs on which of their equally good plays
// they make.
export type Result = { key: string; label: string; one: string; color: string };
const sureResults: Result[] = [
  { key: "win", label: "Sure wins", one: "Sure win", color: "green" },
  { key: "draw", label: "Sure draws", one: "Sure draw", color: "yellow" },
  { key: "loss", label: "Can lose", one: "Can lose", color: "red" },
];
const practicalResults: Result[] = [
  { key: "win", label: "Won", one: "Won", color: "green" },
  { key: "draw", label: "Drawn", one: "Drawn", color: "yellow" },
  { key: "mixed", label: "Depends on a tie", one: "Depends", color: "grape" },
  { key: "loss", label: "Lost", one: "Lost", color: "red" },
];
export const resultsOf = (model: string) => (practical(model) ? practicalResults : sureResults);

// What the wins' column counts.
export const pegWins = (model: string) =>
  `${
    practical(model)
      ? "Orders of the bag the play wins, a draw counting half, and one that hangs on which of a player's equally good plays is made counting as often as it's won."
      : "Orders of the bag the play is sure to win, a sure draw counting half."
  } ${pegAssumes("you", "your opponent", model)}`;

// What the results assume, for `me` (the player solving) and `them`.
export function pegAssumes(me: string, them: string, model: string) {
  const you = me === "you";
  if (practical(model))
    return `This assumes ${me} and ${them} each make the play that wins the most orders of the tiles they can't see, all equally likely to them, at every turn from here; of plays they find equally good, they make each as often. Neither reads anything into the other's plays.`;
  const plays = you ? "play your" : "plays their";
  return `This assumes ${me} ${plays} best at every turn from here, not knowing the order of the bag, and that ${them} replies as if they knew it. A sure win or a sure draw holds only if ${me} ${plays} best; "can lose" means ${them} has a reply that beats ${me} even then, not that ${me} must lose.`;
}

// The way a pre-endgame plays the later turns, named, with what it
// means in short on hover.
export function PegMode({ model }: { model: string }) {
  const tip = practical(model)
    ? "Practical: neither side knows the order of the bag. At every turn from here, each makes the play that wins the most orders of the tiles they can't see, and of plays equally good, each as often. Each order is won, drawn, lost, or hangs on which of those equally good plays is made."
    : "Pessimistic: you play your best without knowing the order of the bag, and your opponent replies as if they knew it. A sure win wins whatever they reply; an order you can lose is one where some reply beats you.";
  return (
    <Tooltip label={tip} multiline maw={360}>
      <Badge size="sm" variant="light" color="gray" rightSection={<IconHelpCircle size={12} />} style={{ cursor: "help", flexShrink: 0 }}>
        {practical(model) ? "Practical" : "Pessimistic"}
      </Badge>
    </Tooltip>
  );
}

// A record of sure wins, sure draws and orders it can lose, as
// "5 sure wins · 1 sure draw · 2 can lose" (practical: "5 won · 1 drawn ·
// 2 lost"), leaving out the zeros.
export function pegRecord(wins: number, draws: number, losses: number, model: string, sep = " · ") {
  if (practical(model))
    return [
      [wins, "won"],
      [draws, "drawn"],
      [losses, "lost"],
    ]
      .filter(([n]) => (n as number) > 0.05)
      .map(([n, w]) => `${tally(n as number)} ${w}`)
      .join(sep);
  return [
    wins ? `${wins} sure win${wins === 1 ? "" : "s"}` : "",
    draws ? `${draws} sure draw${draws === 1 ? "" : "s"}` : "",
    losses ? `${losses} can lose` : "",
  ]
    .filter(Boolean)
    .join(sep);
}

// A small tile, as on the rack.
export function Mini({ t, tone }: { t: string; tone?: string }) {
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        minWidth: 15,
        padding: "0 2px",
        boxSizing: "border-box",
        height: 17,
        borderRadius: 3,
        fontFamily: "monospace",
        fontWeight: 700,
        fontSize: 11,
        background: tone ?? "var(--mantine-color-default)",
        border: "1px solid var(--mantine-color-default-border)",
      }}
    >
      {tileFace(t)}
    </span>
  );
}

// tileList writes tiles as a list: E; E and T; E, T, and S ([CH] as CH).
export function tileList(tiles: string[]): string {
  const ts = tiles.map(tileFace);
  if (ts.length <= 2) return ts.join(" and ");
  return `${ts.slice(0, -1).join(", ")}, and ${ts[ts.length - 1]}`;
}

// leaving says what a draw leaves in the bag: E; E and T, to be drawn in
// that order.
export function leaving(ts: string[]): string {
  return `leaving ${tileList(ts)} in the bag${ts.length > 1 ? ", to be drawn in that order" : ""}`;
}

// A chance, as a percentage.
export const share = (p: number) => `${Math.round(100 * p)}%`;

// An order of the bag: the tiles the play draws boxed, then those it leaves,
// in the order they'd be drawn. Without onClick, it's only shown.
export function Order({ o, color, on, onClick }: { o: PegOutcome; color: string; on: boolean; onClick?: () => void }) {
  const ours = splitRack(o.ours);
  const then = splitRack(o.then);
  const tip =
    (ours.length ? `You draw ${tileList(ours)}${ours.length === 2 ? " (in either order)" : ours.length > 2 ? " (in any order)" : ""}` : "You draw nothing") +
    (then.length ? `, ${leaving(then)}` : "") +
    (o.count > 1 ? `. ${o.count} orderings: the bag holds more than one of a tile, or tiles nobody draws.` : ".") +
    (o.result === "mixed" ? ` You win it ${share(o.win)} of the time${o.tie > 0 ? ` and draw it ${share(o.tie)}` : ""}.` : "");
  // A plain title, not a Tooltip: there can be thousands of these.
  return (
    <span
      title={tip}
      onClick={onClick}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 3,
        padding: "2px 4px",
        borderRadius: 5,
        cursor: onClick ? "pointer" : undefined,
        border: `1px solid var(--mantine-color-${color}-${on ? "filled" : "light"})`,
        background: on ? `var(--mantine-color-${color}-light)` : undefined,
      }}
    >
      {ours.length > 0 && (
        <span
          style={{
            display: "inline-flex",
            gap: 1,
            padding: 2,
            borderRadius: 4,
            border: "1.5px solid var(--mantine-color-violet-filled)",
            background: "var(--mantine-color-violet-light)",
          }}
        >
          {ours.map((t, i) => (
            <Mini key={i} t={t} />
          ))}
        </span>
      )}
      {then.map((t, i) => (
        <Mini key={i} t={t} />
      ))}
      {o.count > 1 && (
        <Text span size="xs" c="dimmed">
          ×{o.count}
        </Text>
      )}
      {o.result === "mixed" && (
        <Text span size="xs" c="dimmed">
          {share(o.win + o.tie / 2)}
        </Text>
      )}
    </span>
  );
}

// How the play does by each tile it draws: the orders in which it draws
// one won, drawn and lost. With onPick, clicking a tile picks it (again:
// none), to show only the orders that draw it.
export function ByTile({ play, model, picked, onPick }: { play: { tiles: PegTile[] }; model: string; picked?: string | null; onPick?: (t: string | null) => void }) {
  return (
    <div>
      <Text size="xs" fw={700} c="dimmed" mb={2}>
        By the tile you draw
      </Text>
      <Group gap={10}>
        {play.tiles.map((t) => {
          const n = t.wins + t.draws + t.losses;
          const record = pegRecord(t.wins, t.draws, t.losses, model, ", ");
          const color = t.losses === 0 && t.draws === 0 ? "green" : t.wins === 0 && t.draws === 0 ? "red" : "yellow";
          return (
            <Tooltip
              key={t.tile}
              label={`Of the ${tally(n)} orders in which you draw ${t.tile === "?" ? "a blank" : `a ${tileFace(t.tile)}`}: ${record}${onPick ? (picked === t.tile ? ". Click to show every order." : ". Click to show only these.") : ""}`}
            >
              <Group
                gap={3}
                wrap="nowrap"
                onClick={onPick ? () => onPick(picked === t.tile ? null : t.tile) : undefined}
                style={{
                  cursor: onPick ? "pointer" : undefined,
                  padding: "1px 3px",
                  borderRadius: 4,
                  outline: picked === t.tile ? "1.5px solid var(--mantine-color-violet-filled)" : undefined,
                  opacity: picked && picked !== t.tile ? 0.45 : 1,
                }}
              >
                <Mini t={t.tile} tone={`var(--mantine-color-${color}-light)`} />
                <Text size="xs">{n ? `${Math.round((100 * (t.wins + t.draws / 2)) / n)}%` : ""}</Text>
              </Group>
            </Tooltip>
          );
        })}
      </Group>
    </div>
  );
}

// How an order's solve stands: how far through its replies, the endgames
// solved and the time; then the endgame that decides it.
function orderProgress(p?: PegOrderProgress): string {
  if (!p) return "Solving this order…";
  const secs = `${(p.ms / 1000).toFixed(0)} s`;
  if (p.endgame) return ["Solving the endgame after it", p.nodes > 0 ? `${p.nodes.toLocaleString()} positions` : "", secs].filter(Boolean).join(" · ");
  const share = pegShare(p);
  return [share ? `Solving this order: ${share}` : "Solving this order…", p.endgames > 0 ? `${p.endgames.toLocaleString()} endgames` : "", secs].filter(Boolean).join(" · ");
}

// A move of an explanation, with whose it is, to show on the board.
// before: the move it follows on (its place in the list), if that isn't the
// one before it.
type Shown = { label: string; step: PegStep | EndgameStep; searched?: boolean; before?: number };

// How one order of the bag plays out for the play: what each side holds and
// draws, the opponent's reply that decides it, our later turns, and (when
// the play empties the bag) the endgame. Clicking a move shows the moves up
// to it on the board.
export function Explanation({
  play,
  draw,
  x,
  error,
  progress,
}: {
  play: PegPlay;
  draw: string;
  x: PegExplanation | null;
  error: string | null;
  progress?: PegOrderProgress;
}) {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const showLine = useApp((s) => s.showLine);
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => () => showLine(null), []);
  useEffect(() => {
    setShown(null);
    showLine(null);
  }, [draw]);
  const pos = game.positions[turn];
  const me = game.players[pos.onTurn] ?? "You";
  const them = game.players[1 - pos.onTurn] ?? "The opponent";
  if (error)
    return (
      <Text size="sm" c="red">
        {error}
      </Text>
    );
  if (!x)
    return (
      <Group gap={6}>
        <Loader size={12} />
        <Text size="sm" c="dimmed">
          {orderProgress(progress)}
        </Text>
        <Button size="compact-xs" variant="subtle" color="red" onClick={() => GameService.StopPeg()}>
          Stop
        </Button>
      </Group>
    );
  // The moves, in order, to show on the board up to one.
  const moves: Shown[] = [{ label: "play", step: x.play }];
  // A practical order's turns branch: each choice follows the one that led
  // to its turn.
  (x.turns ?? []).forEach((t, i) =>
    (t.choices ?? []).forEach((c, j) =>
      moves.push({
        label: `turn ${i} ${j}`,
        step: c.step,
        before: t.from?.length === 2 ? moves.findIndex((m) => m.label === `turn ${t.from![0]} ${t.from![1]}`) : 0,
      }),
    ),
  );
  if (x.reply) moves.push({ label: "reply", step: x.reply });
  (x.later ?? []).forEach((l) => {
    moves.push({ label: `later ${l.depth}`, step: l.best });
    if (l.reply) moves.push({ label: `later reply ${l.depth}`, step: l.reply });
  });
  (x.endgame?.steps ?? []).forEach((s, i) => moves.push({ label: `endgame ${i}`, step: s, searched: s.searched }));
  // The moves up to one, itself included, by their places in the list.
  const path = (k: number): number[] => {
    const b = moves[k]?.before ?? k - 1;
    return k < 0 ? [] : [...path(b), k];
  };
  const onPath = new Set(shown === null ? [] : path(shown));
  const toggle = (k: number) => {
    const off = shown === k;
    setShown(off ? null : k);
    if (off) return showLine(null);
    const mine: Tile[] = [];
    const theirs: Tile[] = [];
    path(k).forEach((i) => (moves[i].step.player === 0 ? mine : theirs).push(...(moves[i].step.move.tiles ?? [])));
    showLine({ mine, theirs });
  };
  const idx = (label: string) => moves.findIndex((m) => m.label === label);
  const Move = ({ label }: { label: string }) => {
    const k = idx(label);
    const m = moves[k];
    return (
      <Text
        span
        ff="monospace"
        fw={700}
        onClick={() => toggle(k)}
        style={{
          cursor: "pointer",
          borderRadius: 3,
          padding: "0 2px",
          background: onPath.has(k) ? (m.step.player === 0 ? "var(--mantine-color-violet-light)" : "var(--mantine-color-teal-light)") : undefined,
        }}
      >
        {m.step.move.move.trim()}
      </Text>
    );
  };
  const rack = (r: string) => (
    <Text span ff="monospace">
      {r || "nothing"}
    </Text>
  );
  const model = x.practical ? "practical" : "pessimistic";
  // How it ends for us: "wins", or, where it hangs on which of a player's
  // equally good plays is made, "wins 50%, loses 50%".
  const chances = (win: number, tie: number, loss: number) =>
    win > 0.9999
      ? "wins"
      : loss > 0.9999
        ? "loses"
        : tie > 0.9999
          ? "draws"
          : [win > 0 ? `wins ${share(win)}` : "", tie > 0 ? `draws ${share(tie)}` : "", loss > 0 ? `loses ${share(loss)}` : ""].filter(Boolean).join(", ");
  // What the bag holds at a turn, in drawing order.
  const bagNow = (bag: string) =>
    splitRack(bag).length === 1 ? (
      <>1 tile is in the bag: {rack(bag)}</>
    ) : (
      <>
        {splitRack(bag).length} tiles are in the bag, to be drawn in this order: {rack(bag)}
      </>
    );
  // What the player on turn doesn't know: which of the tiles they haven't
  // seen are in the bag, and which their opponent holds.
  const unknown = (bag: string, unseen: string, other: string) => {
    const n = splitRack(bag).length;
    return (
      <>
        They don't know which {n === 1 ? "one" : n} of the tiles they haven't seen, {rack(unseen)}, {n === 1 ? "is" : "are"} in the bag
        {n > 1 ? " (or in what order)" : ""} and which {other} holds.
      </>
    );
  };
  const tone = (win: number, tie: number, loss: number) => (win > 0.9999 ? "green" : loss > 0.9999 ? "red" : tie > 0.9999 ? "yellow" : "grape");
  // A turn with tiles in the bag, and below each of its plays the turn
  // that follows it.
  const turnAt = (i: number): React.ReactNode => {
    const t = x.turns![i];
    const who = t.player === 0 ? me : them;
    const other = t.player === 0 ? them : me;
    const listed = t.choices ?? [];
    const pc = ((100 * t.points) / t.total).toFixed(1);
    return (
      <Stack key={`turn ${i}`} gap={2} pl={10} style={{ borderLeft: "2px solid var(--mantine-color-default-border)" }}>
        <Text size="sm">
          <b>{who}'s turn.</b> They hold {rack(t.rack)}; {bagNow(t.bag)}. {unknown(t.bag, t.unseen, other)} Of the {tally(t.total)} possibilities, all equally
          likely to them,{" "}
          {t.tied > 1
            ? `${t.tied} plays tie for the most wins, ${tally(t.points)} (${pc}%), so they're as likely to make any of them${t.tied > listed.length ? `; the first ${listed.length} are shown` : ""}:`
            : `their best play wins ${tally(t.points)} (${pc}%):`}
        </Text>
        {listed.map((c, j) => {
          const next = x.turns!.findIndex((u) => u.from?.length === 2 && u.from[0] === i && u.from[1] === j);
          return (
            <Stack key={j} gap={2} pl={10}>
              <Text size="sm">
                {who} plays <Move label={`turn ${i} ${j}`} /> for {c.step.move.score}.
              </Text>
              <Group gap={6}>
                <Text size="sm">Result, with the bag as it really is:</Text>
                <Badge size="sm" variant="light" color={tone(c.win, c.draw, c.loss)}>
                  {me} {chances(c.win, c.draw, c.loss)}
                </Badge>
                {c.ends && <EndgameAfter turn={i} choice={j} me={me} them={them} />}
              </Group>
              {next >= 0 && turnAt(next)}
            </Stack>
          );
        })}
      </Stack>
    );
  };
  const verdict = (r: string) => (x.practical ? `${me} ${chances(x.win, x.tie, x.loss)}` : r === "win" ? `A sure win for ${me}` : r === "draw" ? `A sure draw for ${me}` : r === "loss" ? `${me} can lose` : r);
  const color = (r: string) => (r === "win" ? "green" : r === "draw" ? "yellow" : "red");
  return (
    <Stack gap={6}>
      <Group gap={6}>
        <Text size="sm" fw={700}>
          The bag, in drawing order:
        </Text>
        <Group gap={1}>
          {splitRack(draw).map((t, i) => (
            <Mini key={i} t={t} />
          ))}
        </Group>
        <Badge size="sm" variant="light" color={x.practical ? tone(x.win, x.tie, x.loss) : color(x.result)}>
          {verdict(x.result)}
        </Badge>
      </Group>
      <Text size="xs" c="dimmed">
        {pegAssumes(me, them, model)}
      </Text>
      <Text size="sm">
        1. {me} plays <Move label="play" />, holding {rack(x.rack)}; {them} holds {rack(x.oppRack)}.
      </Text>
      <Text size="sm">
        2. {me} draws and now holds {rack(x.drawn)}
        {x.bagAfter ? `, ${leaving(splitRack(x.bagAfter))}` : ", emptying the bag"}.
      </Text>
      {x.reply ? (
        <Text size="sm">
          3. {them} plays <Move label="reply" /> for {x.reply.move.score}, which {x.result === "draw" ? `holds ${me} to a tie` : `beats ${me}`} (the first such
          reply found, of {x.tried} tried). {them} then holds {rack(x.oppRackThen)}
          {x.bagThen ? <>, and the bag {rack(x.bagThen)}</> : ", and the bag is empty"}.
        </Text>
      ) : x.tried > 0 ? (
        <Text size="sm">
          3. None of {them}'s {x.tried} replies {x.result === "win" ? `stops ${me} from winning` : "changes the result"}.
        </Text>
      ) : null}
      {(x.turns?.length ?? 0) > 0 && turnAt(0)}
      {(x.later ?? []).map((l) => {
        // A later turn of ours with tiles still in the bag: we can't see
        // which of the unseen tiles are in it, so the play is the best over
        // every bag we can't rule out (each box one, the actual one solid),
        // and the eventuality's result is its result for the actual bag.
        const ords = l.orderings ?? [];
        const total = ords.reduce((n, o) => n + o.count, 0);
        const tally = (r: string) => ords.filter((o) => o.result === r).reduce((n, o) => n + o.count, 0);
        const wins = tally("win");
        const draws = tally("draw");
        const n = splitRack(l.bag).length;
        const play = l.best.move.move.trim();
        const actual = ords.find((o) => o.actual)?.result ?? l.verdict;
        const record =
          wins === total
              ? `a sure win in all ${total}`
            : wins === 0 && draws === 0
              ? `one that can lose in all ${total}`
              : `a sure win in ${wins}${draws > 0 ? ` and a sure draw in ${draws}` : ""}`;
        const verb = (r: string) => (r === "win" ? `${me} is sure to win` : r === "draw" ? `${me} is sure of a draw` : r === "loss" ? `${me} can lose` : r);
        const holds = (bag: string) => {
          const ts = splitRack(bag).map(tileFace);
          return ts.length === 1 ? `the ${ts[0]}` : `${ts.join(" then ")}, drawn in that order`;
        };
        return (
          <Stack key={l.depth} gap={2} pl={10}>
            <Text size="sm">
              <b>{me}'s turn.</b> They hold {rack(l.rack)} and {them} holds {rack(l.oppRack)}; {bagNow(l.bag)}. {unknown(l.bag, l.unseen, them)} Of the {total}{" "}
              possibilities, all equally likely to them, their best play is {record}:
            </Text>
            <Text size="sm" pl={10}>
              {me} plays <Move label={`later ${l.depth}`} /> for {l.best.move.score}. With the bag as it really is, {verb(actual)}.
            </Text>
            <Text size="xs" c="dimmed" pl={10}>
              Each possibility (solid: the bag as it really is; hover for how it goes):
            </Text>
            <Group gap={4} pl={10}>
              {ords.map((o, i) => (
                <Tooltip
                  key={i}
                  label={
                    o.actual
                      ? `What the bag actually holds${n > 1 ? ", in drawing order" : ""}: after ${play}, ${verb(o.result)}`
                      : `If the bag held ${holds(o.bag)}${o.count > 1 ? ` (${o.count} of the ${total} possibilities)` : ""}: after ${play}, ${verb(o.result)}`
                  }
                >
                  <Group gap={1} p={2} style={{ borderRadius: 4, border: `1px ${o.actual ? "solid" : "dashed"} var(--mantine-color-${color(o.result)}-filled)` }}>
                    {splitRack(o.bag).map((t, j) => (
                      <Mini key={j} t={t} />
                    ))}
                  </Group>
                </Tooltip>
              ))}
            </Group>
            {l.reply && (
              <Text size="sm">
                {them} plays <Move label={`later reply ${l.depth}`} /> for {l.reply.move.score}.
              </Text>
            )}
          </Stack>
        );
      })}
      {x.endgame && (
        <>
          <Text size="sm">
            {x.later?.length ? "" : `${x.endgameFirst === 0 ? 4 : 3}. `}The endgame, {x.endgameFirst === 0 ? me : them} to move: {me} ends {signed(x.endSpread)}. It's solved{" "}
            {x.endgame.depth} plies deep, as the pre-endgame solved it
            {x.endgame.steps.some((s) => !s.searched) ? "; the faded moves are played out past that depth" : ""}.
          </Text>
          <Group gap={6} pl={10}>
            {x.endgame.steps.map((s, i) => (
              <Group key={i} gap={2} wrap="nowrap" style={{ opacity: s.searched ? 1 : 0.55 }}>
                <Text size="sm" c="dimmed">
                  {s.player === 0 ? me : them}
                </Text>
                <Text size="sm">
                  <Move label={`endgame ${i}`} />
                </Text>
                <Text size="sm" c="dimmed">
                  {s.move.score}
                </Text>
              </Group>
            ))}
          </Group>
        </>
      )}
      {x.final && x.final.length === 2 && (
        <Group gap={6}>
          <Text size="sm" fw={700}>
            Final score
          </Text>
          <Text size="sm">
            {me} {x.final[0]}, {them} {x.final[1]}
          </Text>
          <Badge size="sm" variant="light" color={x.final[0] > x.final[1] ? "green" : x.final[0] === x.final[1] ? "yellow" : "red"}>
            {signed(x.final[0] - x.final[1])}
          </Badge>
        </Group>
      )}
      <Divider />
      <Text size="sm" c="dimmed">
        Click a move to see the moves up to it on the board ({me}'s in purple, {them}'s in teal).
      </Text>
    </Stack>
  );
}

// The endgame after a play that empties the bag, in a practical order:
// solved when asked for.
function EndgameAfter({ turn, choice, me, them }: { turn: number; choice: number; me: string; them: string }) {
  const [end, setEnd] = useState<PegEnding | null>(null);
  const [note, setNote] = useState<string | null>(null);
  if (!end)
    return (
      <Button
        size="compact-xs"
        variant="subtle"
        loading={note === "…"}
        onClick={() => {
          setNote("…");
          GameService.PegEndgame(turn, choice)
            .then((e) => {
              setEnd(e);
              setNote(null);
            })
            .catch((e) => setNote(String(e?.message ?? e)));
        }}
      >
        {note && note !== "…" ? note : "Click to solve the endgame"}
      </Button>
    );
  return (
    <Text size="xs" c="dimmed" w="100%">
      The endgame: {(end.endgame?.steps ?? []).map((s) => `${s.player === 0 ? me : them} ${s.move.move.trim()} ${s.move.score}`).join(" · ")}
      {end.endgame?.steps?.length ? " · " : ""}
      {me} ends {signed(end.endSpread)}
      {end.final?.length === 2 ? ` (final score ${end.final[0]}–${end.final[1]})` : ""}
    </Text>
  );
}

// The user's pinned plays' results in the pre-endgame shown, for the pin
// list: its rank and wins, or that it wasn't solved.
export function pegRank(peg: PegUpdate | null, siu: string): string | null {
  if (!peg || peg.running) return null;
  const plays = peg.plays ?? [];
  const k = plays.findIndex((p) => p.move.siu === siu);
  if (k < 0) return "Not in the last pre-endgame: solve it again to include it";
  const p = plays[k];
  if (p.cut) return `#${k + 1} of ${plays.length} · cut off`;
  const n = p.wins + p.draws + p.losses;
  return `#${k + 1} of ${plays.length} · ${tally(p.points)}/${tally(n)} ${practical(peg.model) ? "wins" : "sure wins"} (${pct(p, n).toFixed(1)}%)`;
}

export function usePegShown(): PegUpdate | null {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const peg = useApp((s) => s.peg);
  if (!game || !peg || peg.line !== game.line || peg.turn !== turn) return null;
  return peg;
}

