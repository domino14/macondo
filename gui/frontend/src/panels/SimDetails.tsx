import { useEffect, useMemo, useState } from "react";
import { drawerSize, isPhone } from "../phone";
import { useBeside } from "./beside";
import { ActionIcon, Alert, Badge, Button, Drawer, Group, Loader, NumberInput, Paper, ScrollArea, SegmentedControl, Select, Stack, Switch, Table, Tabs, Text, Tooltip, UnstyledButton } from "@mantine/core";
import { IconArrowDown, IconArrowUp, IconChevronUp, IconEye, IconX } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { ScoreCount, SimPlay, SimUpdate, TileChance } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { FollowupFamily, LaneStats, PlayStats } from "../../bindings/github.com/domino14/macondo/simstats/models";
import { tilesOf } from "../editor/notation";
import { tileFace } from "../tiles";
import { type Pin, posKey, useApp } from "../store";
import { exactDetail, winText } from "../simText";
import { ReadStatus, ReadTabs } from "./Inference";
import { MoveCells } from "./MoveCells";

// A sim's details, beside the board: a play's rollouts by ply, every
// play's at a ply, what follows the play (the opponent's replies, the
// player's next moves), where those moves go (a heat map on the board
// itself, and the rows and columns), what they score, and the tiles the
// opponent may hold. The plies come with the sim's reports, as it runs; the rest the
// engine keeps from the sim once it stops (until its next search).

const z99 = 2.576;

export function SimDetails() {
  const details = useApp((s) => s.details);
  const sim = useApp((s) => s.sim);
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  const { openDetails, stopSim, commitMove } = useApp.getState();
  const [tab, setTab] = useState<string | null>("plies");
  // Opened at a tab (the moves' note of the read opens it at the read).
  useEffect(() => {
    if (details?.tab) setTab(details.tab);
  }, [details]);
  const shown = sim && game && sim.line === game.line && sim.turn === turn ? sim : null;
  const play = shown?.plays.find((p) => p.move.siu === details?.play) ?? shown?.plays[0];
  const opened = !!details && !!shown;
  const pinned = useApp((s) => s.pinned[posKey(s)]) ?? [];
  // On a phone the drawer covers the board: "Show on board" hides it
  // (still mounted, so what it draws on the board, a heat map or a reply,
  // stays) behind a bar at the bottom, which brings it back.
  const [onBoard, setOnBoard] = useState(false);
  useEffect(() => {
    if (!opened) setOnBoard(false);
  }, [opened]);

  useBeside("details", opened && !onBoard, 520);
  return (
    <>
      {opened && onBoard && play && <BoardBar play={play} onBack={() => setOnBoard(false)} onClose={() => openDetails(null)} />}
      <Drawer
        opened={opened && !onBoard}
        keepMounted={opened}
        onClose={() => openDetails(null)}
        position="right"
        size={drawerSize(520)}
        withOverlay={false}
        lockScroll={false}
        title={
          <Group gap="sm" wrap="nowrap">
            <Text fw={700}>Sim details</Text>
            {isPhone && (
              <Button size="compact-xs" variant="light" leftSection={<IconEye size={14} />} onClick={() => setOnBoard(true)}>
                Show on board
              </Button>
            )}
          </Group>
        }
        // Below the app's header, which stays in reach.
        styles={{
          inner: { top: 56, height: "calc(100% - 56px)" },
          content: { height: "100%" },
          body: { height: "calc(100% - 60px)", display: "flex", flexDirection: "column" },
        }}
      >
        {shown && play && (
          <Stack gap="sm" style={{ flex: 1, minHeight: 0 }}>
            <Group gap="xs" wrap="nowrap">
              <Select
                aria-label="Play"
                data={playOptions(shown, pinned)}
                value={play.move.siu}
                onChange={(v) => v && openDetails(v)}
                allowDeselect={false}
                searchable
                maxDropdownHeight={300}
                style={{ flex: 1, minWidth: 0 }}
              />
              {/* It covers the right panel: the play picked here, to submit. */}
              <Tooltip label="Make this play (Enter)" openDelay={400}>
                <Button onClick={() => commitMove(play.move)} disabled={!!busy}>
                  Submit
                </Button>
              </Tooltip>
            </Group>
            <Group gap="xs">
              {play.exact ? (
                <Tooltip multiline w={320} label={exactDetail(play)}>
                  <Badge variant="light" color="teal">
                    {winText(play.win)}% to win · exact
                  </Badge>
                </Tooltip>
              ) : (
                <Badge variant="light">
                  {winText(play.win)}% to win ±{(z99 * play.winSE).toFixed(1)}
                </Badge>
              )}
              <Badge variant="light" color="gray">
                equity {play.equity.toFixed(1)}
                {play.exact ? "" : ` ±${(z99 * play.equitySE).toFixed(1)}`}
              </Badge>
              <Badge variant="light" color="gray">
                {play.iters.toLocaleString()} rollouts
              </Badge>
              <Badge variant="light" color="gray">
                leave {play.move.leave || "–"}
              </Badge>
              {play.endgames > 0 && (
                <Tooltip
                  multiline
                  w={280}
                  label={
                    play.exact
                      ? `Every one of the play's ${play.endgames.toLocaleString()} rollouts met one of its solved endgames and followed its line; the play's win % is its endgames' own.`
                      : `${play.endgames.toLocaleString()} of the play's rollouts reached an empty bag and were scored by solving the endgame rather than played on; this player won ${play.endgameWin.toFixed(1)}% of them.`
                  }
                >
                  <Badge variant="light" color="grape">
                    {play.endgames.toLocaleString()} endgames solved · {play.endgameWin.toFixed(1)}% won
                  </Badge>
                </Tooltip>
              )}
              {play.rolloutMs > 0 && (
                <Tooltip label="The time the play's rollouts took, added up over the threads">
                  <Badge variant="light" color="gray">
                    {seconds(play.rolloutMs)} of rollouts
                  </Badge>
                </Tooltip>
              )}
            </Group>
            {shown.running && (
              <Alert p="xs" color="blue">
                <Group justify="space-between" wrap="nowrap">
                  <Text size="xs">The sim is running: the plies update as it goes; the replies and heat maps come once it stops.</Text>
                  <Button size="compact-xs" color="red" onClick={stopSim}>
                    Stop
                  </Button>
                </Group>
              </Alert>
            )}
            <Tabs
              value={tab === "read" && !shown.read ? "plies" : tab}
              onChange={setTab}
              keepMounted={false}
              style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}
              styles={{ tab: { paddingInline: 9 } }}
            >
              <Tabs.List>
                <Tabs.Tab value="plies">By ply</Tabs.Tab>
                <Tabs.Tab value="compare">All plays</Tabs.Tab>
                <Tabs.Tab value="replies">Replies</Tabs.Tab>
                <Tabs.Tab value="heat">Heat map</Tabs.Tab>
                <Tabs.Tab value="scores">Scores</Tabs.Tab>
                <Tabs.Tab value="lanes">Lanes</Tabs.Tab>
                <Tabs.Tab value="tiles">Tiles</Tabs.Tab>
                {shown.read && <Tabs.Tab value="read">Read</Tabs.Tab>}
              </Tabs.List>
              <div style={{ flex: 1, minHeight: 0, paddingTop: 8 }}>
                <Tabs.Panel value="plies" h="100%">
                  <ByPly play={play} />
                </Tabs.Panel>
                <Tabs.Panel value="compare" h="100%">
                  <Compare sim={shown} current={play.move.siu} />
                </Tabs.Panel>
                <Tabs.Panel value="replies" h="100%">
                  <Replies sim={shown} play={play} />
                </Tabs.Panel>
                <Tabs.Panel value="heat" h="100%">
                  <HeatMap sim={shown} play={play} />
                </Tabs.Panel>
                <Tabs.Panel value="scores" h="100%">
                  <Scores sim={shown} play={play} />
                </Tabs.Panel>
                <Tabs.Panel value="lanes" h="100%">
                  <Lanes sim={shown} play={play} />
                </Tabs.Panel>
                <Tabs.Panel value="tiles" h="100%">
                  <Tiles sim={shown} />
                </Tabs.Panel>
                <Tabs.Panel value="read" h="100%">
                  <Read sim={shown} />
                </Tabs.Panel>
              </div>
            </Tabs>
          </Stack>
        )}
      </Drawer>
    </>
  );
}

// The bar a phone shows in the drawer's place while the board is shown:
// what the board shows (the heat map's subject, the reply over the play,
// or the play), back to the details, and close them.
function BoardBar({ play, onBack, onClose }: { play: SimPlay; onBack: () => void; onClose: () => void }) {
  const heat = useApp((s) => s.heat);
  const heatLabel = useApp((s) => s.heatLabel);
  const reply = useApp((s) => s.reply);
  const what = heat && heatLabel ? heatLabel : reply ? `${reply.play.trim()} after ${play.move.move.trim()}` : play.move.move.trim();
  return (
    <Paper
      shadow="md"
      withBorder
      radius={0}
      style={{ position: "fixed", left: 0, right: 0, bottom: 0, zIndex: 300, paddingBottom: "env(safe-area-inset-bottom)" }}
    >
      <Group gap={0} wrap="nowrap">
        <UnstyledButton onClick={onBack} p="sm" style={{ flex: 1, minWidth: 0 }} aria-label="Back to the sim details">
          <Group gap="xs" wrap="nowrap">
            <IconChevronUp size={18} style={{ flexShrink: 0 }} />
            <Text size="sm" truncate>
              {what}
            </Text>
          </Group>
        </UnstyledButton>
        <ActionIcon variant="subtle" color="gray" size="lg" mr="xs" onClick={onClose} aria-label="Close the sim details">
          <IconX size={18} />
        </ActionIcon>
      </Group>
    </Paper>
  );
}

// The plays to pick from: the user's pinned ones first, then the sim's,
// by win %.
function playOptions(sim: SimUpdate, pinned: Pin[]) {
  const label = (p: SimPlay) => `${p.move.move.trim()} · ${winText(p.win)}% · ${p.equity.toFixed(1)}`;
  const mine = new Set(pinned.map((p) => p.move.siu));
  const yours = sim.plays.filter((p) => mine.has(p.move.siu));
  const rest = sim.plays.filter((p) => !mine.has(p.move.siu));
  if (!yours.length) return rest.map((p) => ({ value: p.move.siu, label: label(p) }));
  return [
    { group: "Your plays", items: yours.map((p) => ({ value: p.move.siu, label: label(p) })) },
    { group: "The sim's plays", items: rest.map((p) => ({ value: p.move.siu, label: label(p) })) },
  ];
}

// Whose move a ply after the play is: the opponent's first.
const who = (ply: number) => (ply % 2 === 0 ? "Opponent" : "You");

function ByPly({ play }: { play: SimPlay }) {
  // How many rollouts reached each ply, if the engine says, and how many of
  // them along an endgame search's line (the bag having emptied).
  const reached = (play.plies ?? []).some((p) => p.iters > 0);
  const searched = (play.plies ?? []).some((p) => p.searched > 0);
  return (
    <ScrollArea h="100%">
      <Table verticalSpacing={4} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Ply</Table.Th>
            <Table.Th>Whose</Table.Th>
            <Table.Th ta="right">Mean</Table.Th>
            <Table.Th ta="right">SD</Table.Th>
            <Table.Th ta="right">Bingo %</Table.Th>
            {reached && <Table.Th ta="right">Rollouts</Table.Th>}
            {searched && (
              <Table.Th ta="right">
                <Tooltip
                  multiline
                  w={280}
                  label="Of the rollouts at the ply, the share whose move there was the endgame solver's: once the bag emptied, the rollout went on with the line the solver found"
                >
                  <span>Endgame</span>
                </Tooltip>
              </Table.Th>
            )}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {(play.plies ?? []).map((p, i) => (
            <Table.Tr key={i}>
              <Table.Td c="dimmed">{i + 1}</Table.Td>
              <Table.Td>{who(i)}</Table.Td>
              <Table.Td ta="right">{p.score.toFixed(2)}</Table.Td>
              <Table.Td ta="right">{p.stdev.toFixed(2)}</Table.Td>
              <Table.Td ta="right">{p.bingo.toFixed(2)}</Table.Td>
              {reached && <Table.Td ta="right">{p.iters.toLocaleString()}</Table.Td>}
              {searched && (
                <Table.Td ta="right" c={p.searched > 0 ? "grape" : "dimmed"}>
                  {p.iters > 0 && p.searched > 0 ? `${Math.round((100 * p.searched) / p.iters)}%` : "–"}
                </Table.Td>
              )}
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      <Text size="xs" c="dimmed" mt="xs">
        What the rollouts' moves scored at each ply after the play, the opponent's reply first, and how often they were bingos
        {reached ? "; and how many rollouts reached the ply (fewer once some end early, at the game's end)" : ""}
        {searched
          ? ". Once a rollout empties the bag, the endgame is solved and scores it; its moves after that are the ones the solver found, a line that wins (or the best try where none does), not necessarily the highest scoring"
          : ""}
        .
      </Text>
    </ScrollArea>
  );
}

// The columns All plays sorts by: each a play's number (undefined where it
// has none, at the ply shown: those go last), and which way is better for
// the player on turn, the way a first click sorts.
type SortKey = "win" | "mean" | "stdev" | "bingo" | "iters";
const sortCols: { key: SortKey; label: string; value: (p: SimPlay, k: number) => number | undefined; better: (k: number) => "desc" | "asc" }[] = [
  { key: "win", label: "Win %", value: (p) => (p.iters > 0 || p.exact ? p.win : undefined), better: () => "desc" },
  // Their points: fewer is better for you.
  { key: "mean", label: "Mean", value: (p, k) => p.plies?.[k]?.score, better: (k) => (who(k) === "You" ? "desc" : "asc") },
  { key: "stdev", label: "Std. dev.", value: (p, k) => p.plies?.[k]?.stdev, better: () => "desc" },
  { key: "bingo", label: "Bingo %", value: (p, k) => p.plies?.[k]?.bingo, better: (k) => (who(k) === "You" ? "desc" : "asc") },
  { key: "iters", label: "Rollouts", value: (p) => p.iters, better: () => "desc" },
];

// closePlays are the sim's plays with a win % within so many points of the
// highest (those not simmed have none). A win % already counts the
// opponent's replies, so among plays this close their points and bingos
// are a tie-breaker, not a better measure.
function closePlays(plays: SimPlay[], points: number): SimPlay[] {
  const simmed = plays.filter((p) => p.iters > 0 || p.exact);
  const best = Math.max(...simmed.map((p) => p.win));
  return simmed.filter((p) => best - p.win <= points + 1e-9);
}

// Every play of the sim at a ply after it, a row each, or only those close
// to the best; sorted by a column clicked (again: the other way), the
// sim's order with Play. Clicked, a play is the one the details are of.
function Compare({ sim, current }: { sim: SimUpdate; current: string }) {
  const openDetails = useApp((s) => s.openDetails);
  const plies = sim.plays[0]?.plies?.length ?? 0;
  const [ply, setPly] = useState("0");
  const k = Math.min(Number(ply), Math.max(plies - 1, 0));
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" } | null>(null);
  const [near, setNear] = useState(false);
  const [points, setPoints] = useState<number | string>(1);
  const within = Number(points) || 0;
  const plays = useMemo(() => (near ? closePlays(sim.plays, within) : sim.plays), [sim.plays, near, within]);
  const rows = useMemo(() => {
    if (!sort) return plays;
    const col = sortCols.find((c) => c.key === sort.key)!;
    const sign = sort.dir === "asc" ? 1 : -1;
    // Stable: ties keep the sim's order.
    return plays
      .map((p, i) => ({ p, i, v: col.value(p, k) }))
      .sort((a, b) => {
        if (a.v === undefined || b.v === undefined) return a.v === b.v ? a.i - b.i : a.v === undefined ? 1 : -1;
        return a.v === b.v ? a.i - b.i : sign * (a.v - b.v);
      })
      .map((r) => r.p);
  }, [plays, sort, k]);
  const click = (key: SortKey) => {
    const col = sortCols.find((c) => c.key === key)!;
    if (sort?.key !== key) setSort({ key, dir: col.better(k) });
    else setSort({ key, dir: sort.dir === "asc" ? "desc" : "asc" });
  };
  const arrow = (key: SortKey) => (sort?.key === key ? sort.dir === "asc" ? <IconArrowUp size={12} /> : <IconArrowDown size={12} /> : null);
  return (
    <Stack h="100%" gap="xs">
      <SegmentedControl
        size="xs"
        value={String(k)}
        onChange={setPly}
        data={Array.from({ length: plies }, (_, i) => ({ value: String(i), label: `${i + 1} · ${who(i) === "You" ? "you" : "opp"}` }))}
      />
      <Group gap="xs">
        <Switch size="xs" label="Only plays within" checked={near} onChange={(e) => setNear(e.currentTarget.checked)} />
        <NumberInput
          aria-label="Points of win % from the best"
          size="xs"
          w={64}
          min={0}
          max={100}
          step={0.5}
          decimalScale={1}
          value={points}
          onChange={(v) => {
            setPoints(v);
            setNear(true);
          }}
        />
        <Text size="xs">% of the best win %</Text>
        {near && (
          <Text size="xs" c="dimmed">
            {plays.length.toLocaleString()} of {sim.plays.length.toLocaleString()}
          </Text>
        )}
      </Group>
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        <Table stickyHeader highlightOnHover verticalSpacing={4} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th colSpan={2} style={{ cursor: "pointer" }} onClick={() => setSort(null)}>
                <Tooltip label="The sim's order" openDelay={400}>
                  <span>Play</span>
                </Tooltip>
              </Table.Th>
              {sortCols.map((c) => (
                <Table.Th key={c.key} ta="right" style={{ cursor: "pointer", userSelect: "none" }} onClick={() => click(c.key)}>
                  <Group gap={2} justify="flex-end" wrap="nowrap">
                    {arrow(c.key)}
                    {c.label}
                  </Group>
                </Table.Th>
              ))}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {rows.map((p) => {
              const pl = p.plies?.[k];
              return (
                <Table.Tr
                  key={p.move.siu}
                  onClick={() => openDetails(p.move.siu)}
                  bg={p.move.siu === current ? "var(--mantine-color-teal-light)" : undefined}
                  style={{ cursor: "pointer" }}
                >
                  <MoveCells move={p.move.move} />
                  <Table.Td ta="right">{winText(p.win)}</Table.Td>
                  <Table.Td ta="right">{pl ? pl.score.toFixed(2) : ""}</Table.Td>
                  <Table.Td ta="right">{pl ? pl.stdev.toFixed(2) : ""}</Table.Td>
                  <Table.Td ta="right">{pl ? pl.bingo.toFixed(2) : ""}</Table.Td>
                  <Table.Td ta="right">{p.iters.toLocaleString()}</Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </ScrollArea>
      <Text size="xs" c="dimmed">
        Click a column to sort by it, again for the other way; the first click puts what's best for you on top (on the opponent's plies, their
        fewest points and bingos). Play: the sim's order.
        {near ? " Win % already counts their replies, so use the other columns to choose between plays this close; plays with few rollouts are less certain." : ""}
      </Text>
    </Stack>
  );
}

// A query of the engine's results of the sim, once it's stopped: loading,
// its answer, or why there's none.
function useSimResult<T>(sim: SimUpdate, key: string, f: () => Promise<T | null>): { data: T | null; error: string | null; loading: boolean } {
  const [state, setState] = useState<{ data: T | null; error: string | null; loading: boolean }>({ data: null, error: null, loading: false });
  useEffect(() => {
    if (sim.running) {
      setState({ data: null, error: null, loading: false });
      return;
    }
    let live = true;
    let retry: ReturnType<typeof setTimeout> | undefined;
    setState({ data: null, error: null, loading: true });
    // The engine answers one query at a time: one asked while another is
    // answered (the other ply's, asked just before) is asked again.
    const ask = (tries: number) =>
      f()
        .then((data) => live && setState({ data, error: null, loading: false }))
        .catch((e) => {
          if (!live) return;
          const error = e instanceof Error ? e.message : String(e);
          if (tries > 0 && error.includes("engine is busy")) retry = setTimeout(() => ask(tries - 1), 250);
          else setState({ data: null, error, loading: false });
        });
    ask(20);
    return () => {
      live = false;
      clearTimeout(retry);
    };
  }, [sim.id, sim.running, key]);
  return state;
}

function Waiting({ sim, loading, error }: { sim: SimUpdate; loading: boolean; error: string | null }) {
  if (sim.running) {
    return (
      <Text size="sm" c="dimmed">
        These come once the sim stops.
      </Text>
    );
  }
  if (loading) return <Loader size="sm" />;
  if (error) {
    return (
      <Text size="sm" c="red">
        {error}
      </Text>
    );
  }
  return null;
}

// How much of a ply's moves were an endgame search's (the rollouts having
// emptied the bag), for the tabs that show its moves.
function SearchedNote({ play, ply }: { play: SimPlay; ply: number }) {
  const p = play.plies?.[ply];
  if (!p || !p.searched || !p.iters) return null;
  const pct = Math.round((100 * p.searched) / p.iters);
  return (
    <Text size="xs" c="grape">
      {pct === 100 ? "All" : `${pct}%`} of the {ply === 0 ? "replies" : "moves"} here are an endgame solver's: the bag had
      emptied, and the rollout went on with the line the solver found.
    </Text>
  );
}

function Replies({ sim, play }: { sim: SimUpdate; play: SimPlay }) {
  const [bingos, setBingos] = useState(false);
  const { data, error, loading } = useSimResult<PlayStats>(sim, play.move.siu, () => GameService.SimPlayStats(play.move.siu));
  if (!data) return <Waiting sim={sim} loading={loading} error={error} />;
  const theirs = (families: (FollowupFamily | null)[] | null) => (families ?? []).filter((f) => !bingos || f?.bingo);
  // A list starts short again for another play, or with only the bingos.
  const list = `${sim.id} ${play.move.siu} ${bingos}`;
  return (
    <ScrollArea h="100%">
      <Stack gap="md">
        <Text size="xs" c="dimmed">
          Click a move to see it on the board, on top of the play.
        </Text>
        <SearchedNote play={play} ply={0} />
        <Switch
          size="xs"
          label="Only their bingos"
          description="Those the sim's rollouts played. Others may be possible: a longer sim finds more."
          checked={bingos}
          onChange={(e) => setBingos(e.currentTarget.checked)}
        />
        <Families
          key={`likeliest ${list}`}
          title={bingos ? "Their likeliest bingos" : "Their likeliest replies"}
          note={`${data.total_opp_replies.toLocaleString()} replies; ${data.opp_bingo_pct.toFixed(1)}% bingos`}
          families={theirs(data.opp_replies)}
        />
        <Families key={`best ${list}`} title={bingos ? "Their best-scoring bingos" : "Their best-scoring replies"} first={10} families={theirs(data.opp_top_scoring)} />
        <Families
          key={`yours ${sim.id} ${play.move.siu}`}
          title="Your likeliest next moves"
          note={`${data.total_our_followups.toLocaleString()} moves; ${data.our_bingo_pct.toFixed(1)}% bingos; the tiles a move needs drawn to the leave ${data.leave || "(none)"}`}
          families={data.our_followups ?? []}
          draws
        />
      </Stack>
    </ScrollArea>
  );
}

// How many more moves Load more shows.
const moreRows = 25;

// A list of moves, the first few (first) until more are asked for.
function Families({ title, note, families, draws, first = 15 }: { title: string; note?: string; families: (FollowupFamily | null)[]; draws?: boolean; first?: number }) {
  const [rows, setRows] = useState(first);
  const all = families.flatMap((f) => (f ? [f] : []));
  const game = useApp((s) => s.game)!;
  const reply = useApp((s) => s.reply);
  const showReply = useApp((s) => s.showReply);
  const scores = new Map(game.alphabet.map((a) => [a.letter, a.score]));
  // A family of blank ways shows its likeliest way.
  const shown = (f: FollowupFamily) => f.ways?.[0]?.play ?? f.play;
  return (
    <div>
      <Text size="sm" fw={700}>
        {title}
      </Text>
      {note && (
        <Text size="xs" c="dimmed">
          {note}
        </Text>
      )}
      <Table highlightOnHover verticalSpacing={2} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Move</Table.Th>
            <Table.Th ta="right">Share</Table.Th>
            <Table.Th ta="right">Score</Table.Th>
            {draws && <Table.Th>Needs</Table.Th>}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {all.slice(0, rows).map((f, i) => (
            <Table.Tr
              key={i}
              onClick={() => {
                const p = shown(f);
                showReply(reply?.play === p ? null : { play: p, tiles: tilesOf(p, game.dim, scores) });
              }}
              bg={reply?.play === shown(f) ? "var(--mantine-color-teal-light)" : undefined}
              style={{ cursor: "pointer" }}
            >
              <Table.Td ff="monospace" fw={f.bingo ? 700 : undefined}>
                {f.play.trim()}
              </Table.Td>
              <Table.Td ta="right">{f.pct.toFixed(1)}%</Table.Td>
              <Table.Td ta="right">{f.min_score === f.max_score ? f.min_score : `${f.min_score}–${f.max_score}`}</Table.Td>
              {draws && (
                <Table.Td ff="monospace" c="dimmed">
                  {(f.needed_draws ?? []).map((d) => d || "nothing").join(" or ")}
                </Table.Td>
              )}
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      {all.length === 0 && (
        <Text size="xs" c="dimmed">
          None came up in the sim.
        </Text>
      )}
      {all.length > rows && (
        <Button size="compact-xs" variant="subtle" mt={4} onClick={() => setRows(rows + moreRows)}>
          Load more ({(all.length - rows).toLocaleString()} left)
        </Button>
      )}
    </div>
  );
}

// The heat map is drawn on the board; here, whose moves, and its scale.
function HeatMap({ sim, play }: { sim: SimUpdate; play: SimPlay }) {
  const setHeat = useApp((s) => s.setHeat);
  const [ply, setPly] = useState("0");
  const { data, error, loading } = useSimResult(sim, `${play.move.siu} ${ply}`, () => GameService.SimHeatmap(play.move.siu, Number(ply)));
  useEffect(() => {
    setHeat(data, `Heat map: where the rollouts' ${ply === "0" ? "replies to" : "next moves after"} ${play.move.move.trim()} put tiles`);
    return () => setHeat(null);
  }, [data]);
  const total = data ? data.counts.reduce((a, b) => a + b, 0) : 0;
  const hottest = data
    ? data.counts
        .map((n, i) => ({ n, i }))
        .filter((x) => x.n > 0)
        .sort((a, b) => b.n - a.n)
        .slice(0, 8)
    : [];
  return (
    <Stack gap="sm">
      <SegmentedControl
        size="xs"
        value={ply}
        onChange={setPly}
        data={[
          { value: "0", label: "Their reply" },
          { value: "1", label: "Your next move" },
        ]}
      />
      {!data ? (
        <Waiting sim={sim} loading={loading} error={error} />
      ) : (
        <>
          <Text size="xs" c="dimmed">
            Where the rollouts' {ply === "0" ? "replies" : "next moves of yours"} put tiles, on the board: the warmer and more opaque a square, the
            more often.
          </Text>
          <SearchedNote play={play} ply={Number(ply)} />
          <div style={{ height: 10, borderRadius: 5, background: "linear-gradient(90deg, rgba(255,224,102,0.35), #ff8c1a, #e8222d)" }} />
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              seldom
            </Text>
            <Text size="xs" c="dimmed">
              most: {data.max.toLocaleString()} times
            </Text>
          </Group>
          <Text size="sm" fw={700}>
            The busiest squares
          </Text>
          <Table verticalSpacing={2} fz="sm">
            <Table.Tbody>
              {hottest.map(({ n, i }) => (
                <Table.Tr key={i}>
                  <Table.Td ff="monospace">
                    {String.fromCharCode(65 + (i % data.dim))}
                    {Math.floor(i / data.dim) + 1}
                  </Table.Td>
                  <Table.Td ta="right">{n.toLocaleString()}</Table.Td>
                  <Table.Td ta="right" c="dimmed">
                    {total ? ((100 * n) / total).toFixed(1) : 0}% of tiles
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </>
      )}
    </Stack>
  );
}

// seconds writes a time in ms: 850 ms, 4.2 s, 3 min 05 s.
function seconds(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  const s = Math.round(ms / 1000);
  return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}

// Whose moves a tab shows: the opponent's replies (ply 0) or the
// player's next moves (1).
function PlyPicker({ ply, setPly }: { ply: string; setPly: (p: string) => void }) {
  return (
    <SegmentedControl
      size="xs"
      value={ply}
      onChange={setPly}
      data={[
        { value: "0", label: "Their reply" },
        { value: "1", label: "Your next move" },
      ]}
    />
  );
}

// A reply that scores this much or more is a big one (simstats'
// BigReplyScore): what an open board costs.
const bigScore = 50;

// What the moves at a ply scored: a histogram of their scores in bins,
// with the mean, the median, the share of big ones and of bingos.
function Scores({ sim, play }: { sim: SimUpdate; play: SimPlay }) {
  const [ply, setPly] = useState("0");
  const { data, error, loading } = useSimResult<ScoreCount[]>(sim, `${play.move.siu} ${ply}`, () => GameService.SimScores(play.move.siu, Number(ply)));
  const total = (data ?? []).reduce((n, c) => n + c.count, 0);
  let mean = 0,
    median = 0,
    big = 0;
  if (data && total) {
    let seen = 0;
    for (const c of data) {
      mean += (c.score * c.count) / total;
      if (seen < total / 2 && seen + c.count >= total / 2) median = c.score;
      seen += c.count;
      if (c.score >= bigScore) big += c.count;
    }
  }
  const bingo = play.plies?.[Number(ply)]?.bingo ?? 0;
  return (
    <ScrollArea h="100%">
      <Stack gap="sm">
        <PlyPicker ply={ply} setPly={setPly} />
        {!data ? (
          <Waiting sim={sim} loading={loading} error={error} />
        ) : !total ? (
          <Text size="sm" c="dimmed">
            No moves at this ply.
          </Text>
        ) : (
          <>
            <Text size="xs" c="dimmed">
              What the rollouts' {ply === "0" ? "replies" : "next moves of yours"} scored, {total.toLocaleString()} of them (passes and exchanges at 0).
            </Text>
            <SearchedNote play={play} ply={Number(ply)} />
            <Histogram counts={data} total={total} />
            <Group gap="xs">
              <Badge variant="light" color="gray">
                mean {mean.toFixed(1)}
              </Badge>
              <Badge variant="light" color="gray">
                median {median}
              </Badge>
              <Tooltip label={`How often a ${ply === "0" ? "reply" : "move"} scored ${bigScore} or more`}>
                <Badge variant="light" color="gray">
                  {bigScore}+ {((100 * big) / total).toFixed(1)}%
                </Badge>
              </Tooltip>
              <Badge variant="light" color="gray">
                bingos {bingo.toFixed(1)}%
              </Badge>
            </Group>
          </>
        )}
      </Stack>
    </ScrollArea>
  );
}

// A histogram of scores: columns of the share of moves in each bin of
// points (5 wide, or 10 past 150), a line at the big score, the bin's
// numbers on hover.
function Histogram({ counts, total }: { counts: ScoreCount[]; total: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const top = counts[counts.length - 1]?.score ?? 0;
  const width = top > 150 ? 10 : 5;
  const n = Math.floor(top / width) + 1;
  const bins = Array.from({ length: n }, () => 0);
  for (const c of counts) bins[Math.floor(c.score / width)] += c.count;
  const most = Math.max(...bins);
  // The chart's room: the plot, and margins for the axes' labels.
  const W = 460,
    H = 170,
    left = 34,
    bottom = 20,
    plotW = W - left - 6,
    plotH = H - bottom - 8;
  const slot = plotW / n;
  const barW = Math.min(24, Math.max(slot - 2, 1));
  const y = (v: number) => 8 + plotH - (plotH * v) / most;
  // Gridlines at round shares of the moves.
  const pctMost = (100 * most) / total;
  const step = [1, 2, 5, 10, 20, 25, 50].find((s) => pctMost / s <= 4) ?? 50;
  const ticks = Array.from({ length: Math.floor(pctMost / step) }, (_, i) => (i + 1) * step);
  const xStep = top > 150 ? 50 : top > 60 ? 20 : 10;
  const xTicks = Array.from({ length: Math.floor(top / xStep) + 1 }, (_, i) => i * xStep);
  const x = (score: number) => left + (score / width) * slot;
  const h = hover !== null ? { from: hover * width, to: hover * width + width - 1, n: bins[hover] } : null;
  return (
    <div style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="The scores' histogram" onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => {
          const ty = y((t / 100) * total);
          return (
            <g key={t}>
              <line x1={left} x2={W - 6} y1={ty} y2={ty} stroke="var(--app-line)" strokeWidth={1} />
              <text x={left - 4} y={ty + 3} textAnchor="end" fontSize={10} fill="var(--mantine-color-dimmed)">
                {t}%
              </text>
            </g>
          );
        })}
        <line x1={left} x2={W - 6} y1={8 + plotH} y2={8 + plotH} stroke="var(--app-line-strong)" strokeWidth={1} />
        {xTicks.map((t) => (
          <text key={t} x={x(t)} y={H - 6} textAnchor="middle" fontSize={10} fill="var(--mantine-color-dimmed)">
            {t}
          </text>
        ))}
        {bins.map((v, i) => {
          if (!v) return null;
          const bx = left + i * slot + (slot - barW) / 2;
          const by = y(v);
          const bh = 8 + plotH - by;
          const r = Math.min(4, barW / 2, bh);
          // Rounded at the data's end, square at the baseline.
          const d = `M${bx},${8 + plotH} V${by + r} Q${bx},${by} ${bx + r},${by} H${bx + barW - r} Q${bx + barW},${by} ${bx + barW},${by + r} V${8 + plotH} Z`;
          return <path key={i} d={d} fill="var(--mantine-color-blue-5)" opacity={hover === null || hover === i ? 1 : 0.55} />;
        })}
        {top >= bigScore && (
          <g>
            <line x1={x(bigScore)} x2={x(bigScore)} y1={8} y2={8 + plotH} stroke="var(--mantine-color-dimmed)" strokeWidth={1} opacity={0.6} />
            <text x={x(bigScore) + 3} y={16} fontSize={10} fill="var(--mantine-color-dimmed)">
              {bigScore}+
            </text>
          </g>
        )}
        {/* Hover targets: each bin's whole slot, taller than its column. */}
        {bins.map((_, i) => (
          <rect key={i} x={left + i * slot} y={8} width={slot} height={plotH} fill="transparent" onMouseEnter={() => setHover(i)} />
        ))}
      </svg>
      {h && (
        <Text size="xs" style={{ position: "absolute", top: 0, right: 8, pointerEvents: "none" }}>
          {h.from}–{h.to} points: {h.n.toLocaleString()} ({((100 * h.n) / total).toFixed(1)}%)
        </Text>
      )}
    </div>
  );
}

// The rows and columns the moves at a ply were made in, most first: how
// often, what they scored, their bingos, the best of them (clicked, shown
// on the board). The lanes the play itself puts tiles in are marked.
function Lanes({ sim, play }: { sim: SimUpdate; play: SimPlay }) {
  const [ply, setPly] = useState("0");
  const game = useApp((s) => s.game)!;
  const reply = useApp((s) => s.reply);
  const showReply = useApp((s) => s.showReply);
  const scores = new Map(game.alphabet.map((a) => [a.letter, a.score]));
  const { data, error, loading } = useSimResult<LaneStats>(sim, `${play.move.siu} ${ply}`, () => GameService.SimLanes(play.move.siu, Number(ply)));
  const fp = data?.footprint;
  const own = (vertical: boolean, index: number) =>
    !!fp && (vertical === fp.vertical ? index === fp.index : index >= fp.start && index <= fp.end);
  const lanes = (data?.lanes ?? []).flatMap((l) => (l ? [l] : []));
  const most = Math.max(1, ...lanes.map((l) => l.pct));
  const pct = (n: number) => (data && data.total ? ((100 * n) / data.total).toFixed(1) : "0");
  return (
    <ScrollArea h="100%">
      <Stack gap="sm">
        <PlyPicker ply={ply} setPly={setPly} />
        {!data ? (
          <Waiting sim={sim} loading={loading} error={error} />
        ) : (
          <>
            <Text size="xs" c="dimmed">
              Where the rollouts' {ply === "0" ? "replies" : "next moves of yours"} were made, by the row or column of their word: of{" "}
              {data.total.toLocaleString()}, {pct(data.placements)}% played two tiles or more (below), {pct(data.single_tile)}% one tile, {pct(data.scoreless)}%
              passed or exchanged; {data.big_pct.toFixed(1)}% scored {bigScore} or more. A dot marks the lanes the play itself puts tiles in. Click a lane
              to see its best move on the board.
            </Text>
            <SearchedNote play={play} ply={Number(ply)} />
            <Table highlightOnHover verticalSpacing={2} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Lane</Table.Th>
                  <Table.Th>Share</Table.Th>
                  <Table.Th ta="right">Mean</Table.Th>
                  <Table.Th ta="right">Best</Table.Th>
                  <Table.Th ta="right">Bingos</Table.Th>
                  <Table.Th>Its best move</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {lanes.slice(0, 20).map((l) => (
                  <Table.Tr
                    key={l.label}
                    onClick={() => l.best_play && showReply(reply?.play === l.best_play ? null : { play: l.best_play, tiles: tilesOf(l.best_play, game.dim, scores) })}
                    bg={reply?.play === l.best_play ? "var(--mantine-color-teal-light)" : undefined}
                    style={{ cursor: l.best_play ? "pointer" : undefined }}
                  >
                    <Table.Td>
                      <Group gap={4} wrap="nowrap">
                        {l.label}
                        {own(l.vertical, l.index) && (
                          <Tooltip label="The play puts tiles in this lane">
                            <span style={{ width: 8, height: 8, borderRadius: 4, flexShrink: 0, background: "var(--mantine-color-teal-5)" }} />
                          </Tooltip>
                        )}
                      </Group>
                    </Table.Td>
                    <Table.Td>
                      <Group gap={6} wrap="nowrap">
                        <div style={{ width: 60, height: 8, background: "var(--app-raised)", borderRadius: 4 }}>
                          <div style={{ width: `${(60 * l.pct) / most}px`, height: 8, background: "var(--mantine-color-blue-5)", borderRadius: 4 }} />
                        </div>
                        <Text size="sm" span>
                          {l.pct.toFixed(1)}%
                        </Text>
                      </Group>
                    </Table.Td>
                    <Table.Td ta="right">{l.mean_score.toFixed(1)}</Table.Td>
                    <Table.Td ta="right">{l.max_score}</Table.Td>
                    <Table.Td ta="right">{l.bingo_count ? l.bingo_count.toLocaleString() : ""}</Table.Td>
                    <Table.Td ff="monospace">{l.best_play}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </>
        )}
      </Stack>
    </ScrollArea>
  );
}

// What the sim read of the opponent's leave before it dealt their racks, as
// the Inference panel shows a read.
function Read({ sim }: { sim: SimUpdate }) {
  const { data, error, loading } = useSimResult(sim, "read", () => GameService.SimRead());
  if (!data) return <Waiting sim={sim} loading={loading} error={error} />;
  return (
    <Stack gap="sm" h="100%">
      <ReadStatus r={data} />
      {(data.read?.kept ?? 0) > 0 && <ReadTabs r={data} ranks={GameService.SimReadRanks} look={GameService.SimReadLeave} />}
    </Stack>
  );
}

// The tiles on the opponent's rack, over the racks the sim drew for them:
// the chance they hold one at least, and how many on average.
function Tiles({ sim }: { sim: SimUpdate }) {
  const [order, setOrder] = useState("abc");
  const { data, error, loading } = useSimResult<[TileChance[], number]>(sim, "tiles", () => GameService.SimTiles());
  const tiles = [...(data?.[0] ?? [])];
  if (order === "chance") tiles.sort((a, b) => b.chance - a.chance);
  return (
    <ScrollArea h="100%">
      <Stack gap="sm">
        {!data ? (
          <Waiting sim={sim} loading={loading} error={error} />
        ) : !data[1] ? (
          <Text size="sm" c="dimmed">
            The sim drew no racks for the opponent.
          </Text>
        ) : (
          <>
            {/* Whether their racks came from a read, as the moves' note
                says: the odds are the read's, or a random draw's. */}
            <Alert p="xs" color={sim.read ? "teal" : "gray"} icon={<IconEye size={16} />}>
              <Text size="xs">
                {sim.read ? (
                  <>
                    <b>With a read.</b> Their racks were dealt from the read of their last play: these are the read's odds of what they hold.
                  </>
                ) : (
                  <>
                    <b>Without a read.</b> Their racks were dealt at random from the unseen tiles: these are the plain odds of a draw, nothing about
                    this opponent. Sim with a read (its settings) for odds that weigh what they kept.
                  </>
                )}
              </Text>
            </Alert>
            <Text size="xs" c="dimmed">
              Over the {data[1].toLocaleString()} racks the sim drew for them: a sample, so close to the odds, not exact. Tiles they're known to hold (a
              phony taken off) are on every rack.
            </Text>
            <SegmentedControl
              size="xs"
              w={220}
              value={order}
              onChange={setOrder}
              data={[
                { value: "abc", label: "A–Z" },
                { value: "chance", label: "Likeliest first" },
              ]}
            />
            <Table verticalSpacing={2} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Tile</Table.Th>
                  <Table.Th>Chance of one at least</Table.Th>
                  <Table.Th ta="right">On average</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {tiles.map((t) => (
                  <Table.Tr key={t.letter}>
                    <Table.Td ff="monospace" fw={700}>
                      {tileFace(t.letter)}
                    </Table.Td>
                    <Table.Td>
                      <Group gap={6} wrap="nowrap">
                        <div style={{ width: 120, height: 8, background: "var(--app-raised)", borderRadius: 4 }}>
                          <div style={{ width: `${1.2 * t.chance}px`, height: 8, background: "var(--mantine-color-blue-5)", borderRadius: 4 }} />
                        </div>
                        <Text size="sm" span>
                          {t.chance.toFixed(1)}%
                        </Text>
                      </Group>
                    </Table.Td>
                    <Table.Td ta="right">{t.expected.toFixed(2)}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </>
        )}
      </Stack>
    </ScrollArea>
  );
}
