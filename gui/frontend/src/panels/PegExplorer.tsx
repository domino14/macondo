import { useEffect, useState } from "react";
import { drawerSize } from "../phone";
import { useBeside } from "./beside";
import { ActionIcon, Badge, Button, Divider, Drawer, Group, ScrollArea, SegmentedControl, Stack, Switch, Text, Tooltip } from "@mantine/core";
import { IconArrowLeft, IconChevronLeft, IconChevronRight, IconPinFilled, IconScissors } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { Result } from "./Peg";
import type { PegOutcome, PegPlay, PegUpdate } from "../../bindings/github.com/domino14/macondo/gui/models";
import { PlayCard } from "./PlayCard";
import { useApp } from "../store";
import { VirtualRows, useGrowing } from "./VirtualRows";
import { splitRack, tileFace } from "../tiles";
import { ByTile, Explanation, Order, PegMode, PegStatus, PrelimNote, pct, pegRecord, pegWins, practical, resultsOf, tally, usePegShown } from "./Peg";

// The pre-endgame's panel beside the board, opened with Explore: the plays
// on top, the play picked below with the orders of the bag it wins, draws
// and loses, and, for an order clicked, how it plays out.

// orderKey is an order as the panel names it: the tiles the play draws in
// brackets, then those it leaves in the bag.
const orderKey = (o: PegOutcome) => (o.ours ? `[${o.ours}]` : "") + o.then;

// A play's orders in the order the panel lists (and steps through) them:
// losses, those that hang on a tie, draws, then wins, each by its tiles.
export function ordered(play: { outcomes: PegOutcome[] }): PegOutcome[] {
  const rank = { loss: 0, mixed: 1, draw: 2, win: 3 } as Record<string, number>;
  return [...(play.outcomes ?? [])].sort((a, b) => (rank[a.result] ?? 4) - (rank[b.result] ?? 4) || orderKey(a).localeCompare(orderKey(b)));
}

// A play's wins, draws and losses as a thin bar.
function Record({ p, w }: { p: PegPlay; w: number | string }) {
  const n = p.wins + p.draws + p.losses;
  if (!n) return null;
  const part = (k: number, color: string) =>
    k > 0 ? <div style={{ flex: k, background: `var(--mantine-color-${color}-filled)`, minWidth: 2 }} /> : null;
  return (
    <div style={{ display: "flex", gap: 1, width: w, height: 6, borderRadius: 3, overflow: "hidden", flexShrink: 0 }}>
      {part(p.wins, "green")}
      {part(p.draws, "yellow")}
      {part(p.losses, "red")}
    </div>
  );
}

export function PegExplorer() {
  const open = useApp((s) => s.exploreOpen);
  const playSiu = useApp((s) => s.explorePlay);
  const ev = useApp((s) => s.eventuality);
  const game = useApp((s) => s.game);
  const pegSettings = useApp((s) => s.pegSettings);
  const { closeExplore, closeEventuality } = useApp.getState();
  const peg = usePegShown();
  const plays = peg?.plays ?? [];
  const play = plays.find((p) => p.move.siu === playSiu) ?? plays[0];
  // A pre-endgame's plays, or one order explained without it.
  const shown = open && !!game && ((!!peg && plays.length > 0) || !!ev?.direct);
  // The way the later turns are played: the search's, or, for one order
  // explained without it, its explanation's (the settings' while it runs).
  const model = ev?.direct ? (ev.x ? (ev.x.practical ? "practical" : "pessimistic") : pegSettings.model) : (peg?.model ?? pegSettings.model);
  useBeside("peg", shown, 520);
  return (
    <Drawer
      opened={shown}
      onClose={closeExplore}
      position="right"
      size={drawerSize(520)}
      withOverlay={false}
      lockScroll={false}
      title={
        <Group gap={6} wrap="nowrap">
          <Text
            fw={700}
            onClick={ev ? closeEventuality : undefined}
            style={ev ? { cursor: "pointer", textDecoration: "underline", textDecorationStyle: "dotted" } : undefined}
          >
            Pre-endgame
          </Text>
          {ev && (
            <>
              {ev.play.move.move.trim() && (
                <>
                  <Text c="dimmed">›</Text>
                  <Text ff="monospace" fw={700}>
                    {ev.play.move.move.trim()}
                  </Text>
                </>
              )}
              <Text c="dimmed">›</Text>
              <Text ff="monospace" fw={700}>
                {(() => {
                  const o = (ev.play.outcomes ?? []).find((o) => o.draw === ev.draw);
                  return o ? orderKey(o) : ev.draw;
                })()}
              </Text>
            </>
          )}
          <PegMode model={model} />
        </Group>
      }
      styles={{
        inner: { top: 56, height: "calc(100% - 56px)" },
        content: { height: "100%" },
        body: { height: "calc(100% - 60px)", display: "flex", flexDirection: "column", gap: 8 },
      }}
    >
      {/* It covers the right panel: the play picked here, to submit. */}
      {shown && <PlayCard />}
      {shown && (ev ? <OrderView /> : peg && <Plays peg={peg} play={play} />)}
    </Drawer>
  );
}

// The columns of the plays' list, header and rows alike.
const exploreColumns = "minmax(0, 1fr) 76px 200px";
const exploreRow = 26;

// The plays, and below them the one picked.
function Plays({ peg, play }: { peg: PegUpdate; play: PegPlay | undefined }) {
  const { openExplore, select } = useApp.getState();
  const [cut, setCut] = useState(false);
  const plays = peg.plays ?? [];
  const nCut = plays.filter((p) => p.cut).length;
  const listed = cut ? plays : plays.filter((p) => !p.cut || p.move.siu === play?.move.siu);
  // The user's pinned plays sit at their rank, shown beside them, and
  // stay in view at the top or bottom of the list when scrolled past.
  const ranks = new Map(plays.map((p, i) => [p.move.siu, i]));
  const row = (p: PegPlay) => {
    const n = p.wins + p.draws + p.losses;
    const on = p.move.siu === play?.move.siu;
    const pin = p.pinned;
    const rank = ranks.get(p.move.siu) ?? 0;
    return (
      <div
        key={p.move.siu}
        className={"vrow" + (on ? " on" : "") + (pin ? " pin" : "")}
        style={{ gridTemplateColumns: exploreColumns, height: exploreRow, opacity: p.cut ? 0.55 : 1 }}
        onClick={() => {
          openExplore(p.move.siu);
          select(p.move);
        }}
      >
        <span className="mono" style={{ fontWeight: p.move.bingo ? 700 : undefined }}>
          {pin && <span className="rank" title={`Its rank: #${rank + 1} of ${plays.length}`}>#{rank + 1}</span>}
          {p.pinned && <IconPinFilled size={11} color="var(--mantine-color-dimmed)" />}
          {p.move.move.trim()}
          <span className="dim">{p.move.score}</span>
        </span>
        {p.cut ? (
          <span className="note">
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
            <Record p={p} w={90} />
          </>
        )}
      </div>
    );
  };
  return (
    <>
      <PegStatus peg={peg} />
      {peg.prelim && <PrelimNote peg={peg} />}
      <Stack gap={4} style={{ flex: "0 0 36%", minHeight: 120 }}>
        {nCut > 0 && (
          <Switch
            size="xs"
            checked={cut}
            onChange={(e) => setCut(e.currentTarget.checked)}
            label={`Show the ${nCut} play${nCut === 1 ? "" : "s"} cut off (stopped once they couldn't be best)`}
          />
        )}
        <div className="vrows-head">
          <div className="vrow" style={{ gridTemplateColumns: exploreColumns, height: exploreRow }}>
            <span>Play</span>
            <Tooltip label={pegWins(peg.model)} multiline maw={360}>
              <span className="r">{practical(peg.model) ? "Wins" : "Sure wins"}</span>
            </Tooltip>
            <span>{practical(peg.model) ? "Won · drawn · lost" : "Sure win · sure draw · can lose"}</span>
          </div>
        </div>
        <VirtualRows items={listed} rowHeight={exploreRow} scrollTo={listed.findIndex((p) => p.move.siu === play?.move.siu)} style={{ flex: 1 }} keep={(p) => p.pinned} row={row} />
      </Stack>
      {/* Whose results are below, in view however they're scrolled: a pinned
          play kept at the list's edge, right above them, can be another. */}
      <Divider
        labelPosition="left"
        label={
          play && (
            <Text size="xs">
              Results of #{(ranks.get(play.move.siu) ?? 0) + 1},{" "}
              <Text span size="xs" ff="monospace" fw={700}>
                {play.move.move.trim()}
              </Text>
            </Text>
          )
        }
      />
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        {play && <PlayView key={play.move.siu} play={play} inBag={peg.inBag} model={peg.model} prelim={peg.prelim} />}
      </ScrollArea>
    </>
  );
}

// One play: its record, how it does by the tile it draws, and its orders
// of the bag by result (losses first), which can be grouped by what the
// play draws or by what it leaves in the bag; clicking one explains it.
function PlayView({ play, inBag, model, prelim }: { play: PegPlay; inBag: number; model: string; prelim: boolean }) {
  const explainOrder = useApp((s) => s.explainOrder);
  const [tile, setTile] = useState<string | null>(null);
  const [group, setGroup] = useState<"all" | "ours" | "then">("all");
  const outcomes = play.outcomes ?? [];
  const n = play.wins + play.draws + play.losses;
  const draws = outcomes[0]?.ours.length ?? 0;
  const canGroup = outcomes.some((o) => o.ours) && outcomes.some((o) => o.then);
  useEffect(() => {
    if (!canGroup) setGroup("all");
  }, [canGroup]);
  const picked = tile ? outcomes.filter((o) => splitRack(o.ours).includes(tile)) : outcomes;
  const record = pegRecord(play.wins, play.draws, play.losses, model);
  return (
    <Stack gap="sm" pr="sm">
      <Group gap={8} align="baseline">
        <Text ff="monospace" fw={700} size="lg">
          {play.move.move.trim()}
        </Text>
        <Text size="sm" c="dimmed">
          {play.move.score} points{play.move.leave ? ` · keeps ${play.move.leave}` : ""}
        </Text>
      </Group>
      {!play.cut && n === 0 ? (
        <Text size="sm" c="dimmed">
          Not solved: it leaves more tiles in the bag than the pre-endgame settings allow (Plays that leave tiles in the bag).
        </Text>
      ) : play.cut ? (
        <Text size="sm" c="dimmed">
          Cut off: it was stopped once it could lose more orders than another play ends up losing, so only some of its orders were solved. Turn the cutoff off in
          the pre-endgame settings to solve it whole.
        </Text>
      ) : (
        <>
          <Group gap="sm" wrap="nowrap">
            <Record p={play} w={160} />
            <Text size="sm">
              <b>
                {tally(play.points)}/{tally(n)}
              </b>{" "}
              ({pct(play, n).toFixed(1)}%) · {record}
              {play.hasSpread ? ` · spread ${play.spread > 0 ? "+" : ""}${play.spread.toFixed(1)}` : ""}
            </Text>
          </Group>
          {!prelim && <ExportResults siu={play.move.siu} />}
          {prelim && (
            <Text size="sm" c="dimmed">
              Its orders of the bag, and how each plays out, come when the solve finishes.
            </Text>
          )}
          {(play.tiles?.length ?? 0) > 0 && <ByTile play={play} model={model} picked={tile} onPick={setTile} />}
          <Text size="xs" c="dimmed" display={prelim ? "none" : undefined}>
            Each is an order the bag's {inBag} tile{inBag === 1 ? "" : "s"} could be drawn in, read left to right.{" "}
            {draws > 0 ? (
              <>
                <Text span size="xs" c="violet">
                  Boxed
                </Text>
                : the {draws === 1 ? "tile" : `${draws} tiles`} this play draws{draws === 2 ? ", in either order" : draws > 2 ? ", in any order" : ""}
                {draws < inBag ? "; after them, the tiles it leaves in the bag, in the order they'd be drawn" : ""}.
              </>
            ) : (
              "This play draws nothing: the tiles are drawn in this order on later turns."
            )}{" "}
            Click one to see how it plays out, beside the board.
          </Text>
          {canGroup && (
            <Group gap={6}>
              <Text size="xs" c="dimmed">
                Group by
              </Text>
              <SegmentedControl
                size="xs"
                value={group}
                onChange={(v) => setGroup(v as "all" | "ours" | "then")}
                data={[
                  { value: "all", label: "Nothing" },
                  { value: "ours", label: "What you draw" },
                  { value: "then", label: "What stays in the bag" },
                ]}
              />
            </Group>
          )}
          {tile && (
            <Text size="xs">
              Only the orders in which you draw {tile === "?" ? "a blank" : `a ${tileFace(tile)}`}.{" "}
              <Text span size="xs" c="blue" style={{ cursor: "pointer" }} onClick={() => setTile(null)}>
                Show all
              </Text>
            </Text>
          )}
          {[...resultsOf(model)]
            .reverse()
            .map((r) => (
              <ResultOrders
                key={r.key}
                r={r}
                outcomes={ordered({ ...play, outcomes: picked } as PegPlay).filter((o) => o.result === r.key)}
                group={group}
                onOrder={(o) => explainOrder(play, o)}
              />
            ))}
        </>
      )}
    </Stack>
  );
}

// Saves the pre-endgame's results in full: every play's orders of the bag,
// and how each of this play's plays out, to check or to share.
function ExportResults({ siu }: { siu: string }) {
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  return (
    <Group gap={6}>
      <Tooltip label="Save every play's orders of the bag, and how each of this play's plays out, to a JSON file. It can take a minute" multiline maw={300}>
        <Button
          size="compact-xs"
          variant="default"
          loading={busy}
          onClick={() => {
            setBusy(true);
            setNote(null);
            GameService.ExportPeg(siu)
              .then((path) => setNote(path ? `Saved to ${path}` : null))
              .catch((e) => setNote(String(e?.message ?? e)))
              .finally(() => setBusy(false));
          }}
        >
          Export results
        </Button>
      </Tooltip>
      {busy && (
        <Button size="compact-xs" variant="subtle" color="red" onClick={() => GameService.StopPeg()}>
          Stop
        </Button>
      )}
      {note && (
        <Text size="xs" c="dimmed">
          {note}
        </Text>
      )}
    </Group>
  );
}

// A result's orders of the bag (sure wins, say), grouped as asked. There
// can be thousands: they're drawn a few hundred at a time, as they're
// scrolled to. Without onOrder, they're only shown.
export function ResultOrders({
  r,
  outcomes,
  group,
  onOrder,
}: {
  r: Result;
  outcomes: PegOutcome[];
  group: "all" | "ours" | "then";
  onOrder?: (o: PegOutcome) => void;
}) {
  const [n, more] = useGrowing<HTMLDivElement>(outcomes.length, 300, outcomes);
  if (!outcomes.length) return null;
  const count = outcomes.reduce((a, o) => a + o.count, 0);
  const groups = new Map<string, PegOutcome[]>();
  for (const o of outcomes.slice(0, n)) {
    const k = group === "ours" ? o.ours : group === "then" ? o.then : "";
    groups.set(k, [...(groups.get(k) ?? []), o]);
  }
  return (
    <Stack gap={4}>
      <Group gap={6}>
        <Badge color={r.color} variant="light" size="sm">
          {r.label} {count}
        </Badge>
      </Group>
      {[...groups.entries()].map(([k, os]) => (
        <Group key={k} gap={6} align="flex-start" wrap="nowrap">
          {group !== "all" && (
            <Text size="xs" c="dimmed" w={96} style={{ flexShrink: 0, paddingTop: 3 }}>
              {group === "ours" ? `You draw ${k || "nothing"}` : k ? `${k} stays in the bag` : "Nothing stays"}
            </Text>
          )}
          <Group gap={4}>
            {os.map((o) => (
              <Order key={o.draw} o={o} color={r.color} on={false} onClick={onOrder && (() => onOrder(o))} />
            ))}
          </Group>
        </Group>
      ))}
      {n < outcomes.length && <div ref={more} style={{ height: 1 }} />}
    </Stack>
  );
}

// An order explained: back to the play, the play's other orders one by
// one, and how this one plays out (only that, explained on its own).
function OrderView() {
  const ev = useApp((s) => s.eventuality)!;
  const { closeEventuality, explainOrder } = useApp.getState();
  if (ev.direct)
    return (
      <>
        <Group gap={6} justify="space-between" wrap="nowrap">
          <Text size="xs" c="dimmed">
            Only this order of the bag, solved on its own
          </Text>
          {ev.x && (
            <Badge size="sm" variant="light" color={resultsOf("practical").find((r) => r.key === ev.x!.result)?.color}>
              {resultsOf(ev.x.practical ? "practical" : "").find((r) => r.key === ev.x!.result)?.one ?? ev.x.result}
            </Badge>
          )}
        </Group>
        <ScrollArea style={{ flex: 1, minHeight: 0 }}>
          <Explanation key={ev.draw} play={ev.play} draw={ev.draw} x={ev.x} error={ev.error} progress={ev.progress} />
        </ScrollArea>
      </>
    );
  const list = ordered(ev.play);
  const k = list.findIndex((o) => o.draw === ev.draw);
  const o = list[k];
  const color = o ? resultsOf("practical").find((r) => r.key === o.result)?.color : undefined;
  return (
    <>
      <Group gap={6} justify="space-between" wrap="nowrap">
        <Button size="compact-xs" variant="default" leftSection={<IconArrowLeft size={12} />} onClick={closeEventuality}>
          All orders
        </Button>
        <Group gap={4} wrap="nowrap">
          {o && (
            <Badge size="sm" variant="light" color={color}>
              {o.result === "mixed" ? "depends" : o.result}
            </Badge>
          )}
          <Tooltip label="The play's order before this one">
            <ActionIcon size="sm" variant="default" disabled={k <= 0} onClick={() => explainOrder(ev.play, list[k - 1])} aria-label="Previous order">
              <IconChevronLeft size={14} />
            </ActionIcon>
          </Tooltip>
          <Text size="xs" c="dimmed" w={56} ta="center">
            {k + 1} of {list.length}
          </Text>
          <Tooltip label="The play's order after this one">
            <ActionIcon
              size="sm"
              variant="default"
              disabled={k < 0 || k >= list.length - 1}
              onClick={() => explainOrder(ev.play, list[k + 1])}
              aria-label="Next order"
            >
              <IconChevronRight size={14} />
            </ActionIcon>
          </Tooltip>
        </Group>
      </Group>
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        <Explanation key={ev.play.move.siu + ev.draw} play={ev.play} draw={ev.draw} x={ev.x} error={ev.error} progress={ev.progress} />
      </ScrollArea>
    </>
  );
}
