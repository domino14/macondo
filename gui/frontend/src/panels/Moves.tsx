import { useEffect, useRef, useState } from "react";
import { useHotkeys } from "@mantine/hooks";
import type { CSSProperties } from "react";
import { ActionIcon, Anchor, Box, Button, Checkbox, CloseButton, Group, Loader, Menu, ScrollArea, SegmentedControl, Stack, Table, Text, Tooltip } from "@mantine/core";
import {
  IconAlertTriangle,
  IconBrain,
  IconChartBar,
  IconCircleCheckFilled,
  IconEqual,
  IconEye,
  IconListSearch,
  IconPinFilled,
  IconPlayerPlayFilled,
  IconPlayerStopFilled,
  IconSettings,
  IconSparkles,
  IconTopologyRing2,
} from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { GenMove, NetValue, PegUpdate, SimPlay, SimUpdate } from "../../bindings/github.com/domino14/macondo/gui/models";
import { clickMove, playMove, usePicks } from "../picks";
import { posKey, useApp } from "../store";
import { useScrollTop } from "../scrollTop";
import { guide } from "../guide/targets";
import { EndgameSettingsModal, EndgameView } from "./Endgame";
import { ExplainSettingsModal, useExplainGate } from "./Explain";
import { PegSettingsModal, PegView, pegRank, usePegShown } from "./Peg";
import type { PegSelection } from "./Peg";
import { PegStart } from "./PegStart";
import { BaseWinCell, CompareNote, DeltaCell, baselineView, changes } from "./SimCompare";
import { SimSettingsModal } from "./SimSettingsModal";
import { splitRack } from "../tiles";
import { useGrowing } from "./VirtualRows";
import { LeavesNotice } from "./LeavesNotice";
import { MoveCells, MoveHeader, PlayedBadge, useKeptRows, useStickyMove } from "./MoveCells";
import { exactDetail, rankNote, rankingTip, winText } from "../simText";
import { isPhone, isWeb } from "../phone";
import { searchAllowed, searchesAt } from "../limits";

// The pre-endgame is offered with at most this many tiles in the bag (past
// that it is very slow), and before a sim with at most pegFirst.
const pegMaxBag = 6;
const pegFirst = 2;

// The position's moves: the engine's, best first by static equity, or a
// sim's plays, best first by win %, as it goes (an update a second).
// Clicking one shows it on the board, to submit there (or with Enter);
// double-clicking one plays it; Ctrl-clicking picks several, to pin. The
// gear sets how sims run. A game's owner may allow only some searches, or
// none away from one position (GameView.limits): the panel offers only those.
export function Moves() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const moves = useApp((s) => s.moves);
  const movesTurn = useApp((s) => s.movesTurn);
  const sim = useApp((s) => s.sim);
  const eg = useApp((s) => s.endgame);
  const busy = useApp((s) => s.busy);
  const selected = useApp((s) => s.selected);
  const { genMoves, startSim, stopSim, openDetails, startEndgame, stopEndgame, openInfer, startInfer, stopPeg, showSearch } = useApp.getState();
  const infer = useApp((s) => s.infer);
  const peg = useApp((s) => s.peg);
  const searchShown = useApp((s) => s.searchShown);
  const explain = useApp((s) => s.explain);
  const analyzing = useApp((s) => !!s.analysis?.running);
  const [settings, setSettings] = useState<"sim" | "endgame" | "peg" | "explain" | null>(null);
  // The pre-endgame asks which plays to solve first: a slow search, worth
  // a look before it starts.
  const [pegStart, setPegStart] = useState(false);
  // The pre-endgame's settings were opened from the play picker, which
  // they go back to when closed.
  const [pegBack, setPegBack] = useState(false);
  // What the picker had selected, for the settings opened from it.
  const [pegSelection, setPegSelection] = useState<PegSelection | null>(null);
  const pos = game.positions[turn];
  const may = (kind: string) => searchAllowed(game, kind);
  const notHere = searchesAt(game, turn);
  // With the bag empty, the endgame's searched instead of simmed; with a
  // few tiles in it, the pre-endgame can be solved too (first, with one or
  // two).
  // OMGNums has no endgame, pre-endgame or read search yet: it sims, the
  // bag empty too.
  const solves = game.variant !== "omgnums";
  const endgame = solves && pos.playing && pos.inBag === 0;
  const pegOK = solves && pos.playing && pos.inBag > 0 && pos.inBag <= pegMaxBag;
  const pegPromoted = pegOK && pos.inBag <= pegFirst;
  const simHere = !endgame && sim && sim.line === game.line && sim.turn === turn ? sim : null;
  const pegHere = usePegShown();
  const pegShownNow = pegOK && pegHere && (!simHere || searchShown === "peg") ? pegHere : null;
  const shown = pegShownNow ? null : simHere;
  const egShown = endgame && eg && eg.line === game.line && eg.turn === turn ? eg : null;
  const auto = useApp((s) => s.autoMoves);
  const listing = useApp((s) => s.listing);
  const starting = useApp((s) => s.starting > 0);
  const movesFailed = useApp((s) => s.movesFailed);
  const running = !!sim?.running || !!eg?.running || !!infer?.running || !!peg?.running;
  const simButton = (primary: boolean) =>
    may("sim") && (
      <Tooltip label={canSearch ? "Sim the best plays (Ctrl+M)" : "Set the rack of the player on turn to sim"}>
        <Button
          {...guide("simulate")}
          size="compact-xs"
          variant={primary ? "filled" : "default"}
          leftSection={<IconPlayerPlayFilled size={12} />}
          onClick={() => startSim()}
          disabled={!canSearch}
        >
          Simulate
        </Button>
      </Tooltip>
    );
  const pegButton = (primary: boolean) =>
    may("peg") && (
      <Tooltip
        label={
          canSearch
            ? `${pos.inBag} tile${pos.inBag === 1 ? "" : "s"} in the bag: pick the plays to solve over every order ${pos.inBag === 1 ? "it" : "they"} could be drawn in`
            : "Set the rack of the player on turn to solve"
        }
      >
        <Button
          {...guide("peg")}
          size="compact-xs"
          variant={primary ? "filled" : "default"}
          leftSection={<IconTopologyRing2 size={12} />}
          onClick={() => setPegStart(true)}
          disabled={!canSearch}
        >
          Pre-endgame
        </Button>
      </Tooltip>
    );
  // The engine is the game's analysis's while it runs.
  const canSearch = !!pos.rack && pos.playing && !analyzing && !notHere;
  // Auto lists the moves here by itself, where Generate moves would be
  // offered; not while the engine's at something else, and not again where
  // it failed. One list at a time: gone on from meanwhile, the next is the
  // position's shown then, not every one's passed on the way. Never in a
  // game with limits: a game's owner may count a list as help (a hint
  // against the computer, gui/bot.go), so a list there is only asked for.
  const toList = auto && !game.limits && canSearch && !running && !starting && busy === null && !movesFailed && !egShown && !pegShownNow && !shown && movesTurn !== turn;
  useEffect(() => {
    if (toList && !listing) useApp.getState().listMoves();
  }, [toList, listing, game, turn]);
  // A language model explains the sim's best play, with two tiles or more
  // in the bag; the explanation of the position, if there is one, is
  // opened again rather than paid for again.
  // Not in the browser: no key there (an explain service on Woogles is to
  // come).
  const explainOK = solves && !isWeb && pos.playing && pos.inBag >= 2 && may("explain");
  const explainHere = explain && explain.line === game.line && explain.turn === turn ? explain : null;
  // Asking a model costs money: confirmed first.
  const [askExplain, explainGate] = useExplainGate();
  const explainButton = (
    <>
      <Tooltip
        label={
          !canSearch
            ? "Set the rack of the player on turn to explain"
            : explainHere && (explainHere.running || explainHere.stage === "done")
              ? "Show the explanation"
              : simHere && !simHere.running && simHere.plays.length
                ? "Have a language model explain why the sim's best play is best"
                : "Sim, then have a language model explain why the best play is best"
        }
      >
        <Button
          {...guide("explain")}
          size="compact-xs"
          variant="default"
          leftSection={explainHere?.running ? <Loader size={10} /> : <IconSparkles size={12} />}
          onClick={() => (explainHere && (explainHere.running || explainHere.stage === "done") ? useApp.getState().openExplain(true) : askExplain())}
          disabled={!canSearch || (running && !explainHere?.running)}
        >
          Explain
        </Button>
      </Tooltip>
      {explainGate}
    </>
  );

  // Quackle's keys: Ctrl+G generates the moves, Ctrl+T makes the best of
  // them. Ctrl+M (the Control key on a Mac too: ⌘M minimizes) sims, or
  // with the bag empty solves the endgame; or stops the search running.
  useHotkeys([
    ["mod+g", () => canSearch && may("moves") && !running && genMoves()],
    ["mod+t", () => canSearch && may("moves") && !running && useApp.getState().commitTop()],
    [
      "ctrl+m",
      () => {
        if (running) (eg?.running ? stopEndgame : peg?.running ? stopPeg : infer?.running ? useApp.getState().stopInfer : stopSim)();
        else if (canSearch && may(endgame ? "endgame" : "sim")) (endgame ? startEndgame() : startSim());
      },
    ],
  ]);

  if (notHere) {
    return (
      <Stack {...guide("moves")} h="100%" gap={4}>
        <Text size="xs" fw={700} c="dimmed" tt="uppercase" style={{ letterSpacing: 0.5, lineHeight: "22px" }}>
          Moves
        </Text>
        <Text size="sm" c="dimmed" ta="center" mt="sm">
          {notHere}
        </Text>
      </Stack>
    );
  }

  return (
    <Stack {...guide("moves")} h="100%" gap={4}>
      {/* The buttons wrap to another row when the panel is narrow; the
          settings stay at the right, on the first row. */}
      <Group justify="space-between" wrap="nowrap" align="flex-start" gap={6}>
        <Text size="xs" fw={700} c="dimmed" tt="uppercase" style={{ letterSpacing: 0.5, flexShrink: 0, lineHeight: "22px" }}>
          Moves
        </Text>
        {!game.limits && (
          <Tooltip label="List the best moves by static equity at every turn you go to" refProp="rootRef">
            <Checkbox
              size="xs"
              label="Auto"
              checked={auto}
              onChange={(e) => {
                useApp.getState().setAutoMoves(e.currentTarget.checked);
                // The keys that go from turn to turn don't work from an input.
                e.currentTarget.blur();
              }}
              styles={{ root: { flexShrink: 0 }, body: { alignItems: "center", height: 22 }, label: { paddingInlineStart: 5 } }}
            />
          </Tooltip>
        )}
        <Group gap={6} justify="flex-end" style={{ flex: 1, minWidth: 0, rowGap: 4 }}>
          {running ? (
            <Button
              size="compact-xs"
              color="red"
              leftSection={<IconPlayerStopFilled size={12} />}
              onClick={eg?.running ? stopEndgame : peg?.running ? stopPeg : infer?.running ? useApp.getState().stopInfer : stopSim}
            >
              Stop
            </Button>
          ) : endgame ? (
            may("endgame") && (
              <Tooltip label={canSearch ? "The bag is empty: solve the endgame to its end (Ctrl+M)" : "Set the rack of the player on turn to solve"}>
                <Button {...guide("endgame")} size="compact-xs" leftSection={<IconPlayerPlayFilled size={12} />} onClick={startEndgame} disabled={!canSearch}>
                  Solve endgame
                </Button>
              </Tooltip>
            )
          ) : pegPromoted ? (
            <>
              {pegButton(true)}
              {simButton(false)}
            </>
          ) : pegOK ? (
            <>
              {simButton(true)}
              {pegButton(false)}
            </>
          ) : (
            simButton(true)
          )}
          {shown && (
            <Tooltip label="Each play by ply, the replies, the heat map">
              <Button
                {...guide("details")}
                size="compact-xs"
                variant="default"
                leftSection={<IconChartBar size={12} />}
                onClick={() => openDetails(shown.plays.find((p) => p.move.move === selected?.move)?.move.siu ?? shown.plays[0]?.move.siu ?? null)}
                disabled={!shown.plays.length}
              >
                Details
              </Button>
            </Tooltip>
          )}
          {pegShownNow && (pegShownNow.plays?.length ?? 0) > 0 && (
            <Tooltip label="The pre-endgame's results in a bigger panel: each play's orders of the bag, and how each plays out">
              <Button
                {...guide("explore")}
                size="compact-xs"
                variant="light"
                leftSection={<IconListSearch size={12} />}
                onClick={() => {
                  const plays = pegShownNow.plays ?? [];
                  // The play picked, else the one played here (pinned in the
                  // list, it would be taken for the one shown), else the best.
                  const played = game.turns[turn]?.move;
                  const p =
                    plays.find((p) => p.move.siu === selected?.siu) ??
                    plays.find((p) => played !== undefined && normalize(p.move.move) === normalize(played)) ??
                    plays[0];
                  useApp.getState().openExplore(p.move.siu);
                  useApp.getState().select(p.move);
                }}
              >
                Explore
              </Button>
            </Tooltip>
          )}
          {solves && !endgame && (turn > 0 || !!game.startMove) && pos.playing && may("infer") && (
            <Tooltip label="Read what the opponent kept from their last play">
              <Button
                {...guide("infer")}
                size="compact-xs"
                variant="default"
                leftSection={<IconEye size={12} />}
                onClick={async () => {
                  // The read of this position as it stands, if there is one;
                  // else a new one.
                  if (await GameService.InferFresh(turn)) openInfer(true);
                  else startInfer();
                }}
                disabled={running}
              >
                Infer
              </Button>
            </Tooltip>
          )}
          {!endgame && explainOK && explainButton}
        </Group>
        <Box {...guide("search-settings")} style={{ flexShrink: 0 }}>
          {!endgame ? (
            <Menu position="bottom-end" withinPortal>
              <Menu.Target>
                <ActionIcon size="sm" variant="default" aria-label="Settings">
                  <IconSettings size={14} />
                </ActionIcon>
              </Menu.Target>
              <Menu.Dropdown>
                {pegPromoted && may("peg") && <Menu.Item onClick={() => setSettings("peg")}>Pre-endgame settings</Menu.Item>}
                {may("sim") && <Menu.Item onClick={() => setSettings("sim")}>Simulation settings</Menu.Item>}
                {pegOK && !pegPromoted && may("peg") && <Menu.Item onClick={() => setSettings("peg")}>Pre-endgame settings</Menu.Item>}
                {!isWeb && may("explain") && <Menu.Item onClick={() => setSettings("explain")}>Explanation settings</Menu.Item>}
              </Menu.Dropdown>
            </Menu>
          ) : (
            may("endgame") && (
              <Tooltip label={endgame ? "Endgame settings" : "Simulation settings"}>
                <ActionIcon
                  size="sm"
                  variant="default"
                  onClick={() => setSettings(endgame ? "endgame" : "sim")}
                  aria-label={endgame ? "Endgame settings" : "Simulation settings"}
                >
                  <IconSettings size={14} />
                </ActionIcon>
              </Tooltip>
            )
          )}
        </Box>
      </Group>
      <EndgameSettingsModal opened={settings === "endgame"} onClose={() => setSettings(null)} />
      <SimSettingsModal opened={settings === "sim"} onClose={() => setSettings(null)} />
      <PegSettingsModal
        opened={settings === "peg"}
        selection={pegBack ? pegSelection : null}
        onClose={() => {
          setSettings(null);
          if (pegBack) {
            setPegBack(false);
            setPegStart(true);
          }
        }}
      />
      <PegStart
        opened={pegStart}
        onClose={() => setPegStart(false)}
        onSettings={(sel) => {
          setPegStart(false);
          setPegSelection(sel);
          setPegBack(true);
          setSettings("peg");
        }}
      />
      <ExplainSettingsModal opened={settings === "explain"} onClose={() => setSettings(null)} />
      {!endgame && <LeavesNotice />}
      {pegOK && simHere && pegHere && (
        <SegmentedControl
          size="xs"
          value={pegShownNow ? "peg" : "sim"}
          onChange={(v) => showSearch(v as "sim" | "peg")}
          data={[
            { value: "peg", label: "Pre-endgame" },
            { value: "sim", label: "Sim" },
          ]}
        />
      )}
      {!endgame && <Pinned peg={pegShownNow} />}
      {egShown ? (
        <EndgameView eg={egShown} />
      ) : pegShownNow ? (
        <PegView peg={pegShownNow} />
      ) : shown ? (
        <SimTable sim={shown} />
      ) : movesTurn === turn ? (
        <MoveTable moves={moves} />
      ) : toList ? (
        // Mostly too quick to see: the loader comes late, not to flash at
        // every turn.
        <Stack align="center" mt="sm" className="late">
          <Loader size="sm" />
        </Stack>
      ) : (
        <Stack align="center" mt="sm" gap="xs">
          {may("moves") && (
            <Button onClick={genMoves} loading={busy !== null} disabled={!canSearch || running}>
              Generate moves
            </Button>
          )}
          <Text size="sm" c="dimmed" ta="center">
            {running
              ? "The engine is busy with another position."
              : pos.rack
                ? `For ${game.players[pos.onTurn]}'s ${pos.rack}${pos.drawn ? ` (${splitRack(pos.drawn).length} of them drawn at random)` : ""}`
                : pos.held && game.viewer != null
                  ? `Shown as ${game.players[game.viewer]} saw it: ${game.players[pos.onTurn]}'s rack is hidden.`
                  : "The record doesn't say this player's rack."}
          </Text>
        </Stack>
      )}
    </Stack>
  );
}

// The engine's moves; where the rack is only partly known, those of its
// known tiles alone (the rest are drawn at random), said above them. The
// move played here is marked, and kept in view as the sim table's is, with
// its rank; one that ranks below those listed comes after them.
function MoveTable({ moves }: { moves: GenMove[] }) {
  const picks = usePicks();
  const from = useApp((s) => s.movesFrom);
  const listedPlay = useApp((s) => s.movesPlayed);
  const now = useApp((s) => s.game!.turns[s.turn]?.move);
  const net = useNet();
  const n = splitRack(from).length;
  // Still the move played here: another line may have another.
  const played = listedPlay && now !== undefined && normalize(now) === normalize(listedPlay.move.move) ? listedPlay : null;
  const below = played && !moves.some((m) => m.siu === played.move.siu) ? played.move : null;
  const rows = below ? [...moves, below] : moves;
  // A phone scrolls the table sideways, its move kept at the left.
  const table = useRef<HTMLTableElement>(null);
  useKeptRows(table);
  useStickyMove(table, isPhone);
  const viewport = useScrollTop<HTMLDivElement>(useApp(posKey));
  return (
    <ScrollArea viewportRef={viewport} style={{ flex: 1, minHeight: 0 }} offsetScrollbars>
      {from && (
        <Text size="xs" c="dimmed" mb={4}>
          Plays from the {n === 1 ? "tile" : `${n} tiles`} known ({from}); set the whole rack for every play.
        </Text>
      )}
      <Table ref={table} className={isPhone ? "stick-move" : undefined} stickyHeader highlightOnHover verticalSpacing={4} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
        <Table.Thead>
          <Table.Tr>
            {played && <Table.Th className={isPhone ? "stick stick-rank" : undefined} pr={0} />}
            <MoveHeader sticky={isPhone} />
            <Table.Th>Leave</Table.Th>
            <Table.Th ta="right">Score</Table.Th>
            <Table.Th ta="right">Equity</Table.Th>
            {net && <NetHeader net={net.net} />}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {rows.map((m, i) => {
            const on = picks.some((x) => x.siu === m.siu);
            const top = m.siu === played?.move.siu;
            return (
              <Table.Tr
                key={i}
                onClick={(e) => clickMove(e, m)}
                onDoubleClick={(e) => playMove(e, m)}
                className={[top && "sim-pin", on && "on"].filter(Boolean).join(" ") || undefined}
                bg={on ? "var(--mantine-color-teal-light)" : undefined}
                style={top ? ({ cursor: "pointer", "--pin-above": 0, "--pin-below": 0 } as CSSProperties) : { cursor: "pointer" }}
              >
                {played && (
                  <Table.Td className={isPhone ? "stick stick-rank" : undefined} pr={0}>
                    {top && (
                      <span className="sim-rank" title={played.rank ? `Its rank by static equity: #${played.rank}` : "Not one of the position's valid moves"}>
                        {played.rank ? `#${played.rank}` : "–"}
                      </span>
                    )}
                  </Table.Td>
                )}
                <MoveCells move={m.move} bold={m.bingo} sticky={isPhone} after={top && <PlayedBadge phony={!played.rank} />} />
                <Table.Td ff="monospace">{m.leave}</Table.Td>
                <Table.Td ta="right">{m.score}</Table.Td>
                <Table.Td ta="right">{m.equity.toFixed(1)}</Table.Td>
                {net && <NetCell v={net.values[m.siu]} />}
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
      <Group justify="center" my="xs" gap="xs">
        <Text size="xs" c="dimmed">
          {moves.length} best by static equity
        </Text>
        <NetButton sius={rows.map((m) => m.siu)} />
      </Group>
    </ScrollArea>
  );
}

// The 99% confidence interval's half-width in standard errors.
const z99 = 2.576;

// What the sim searches after its first round of rollouts: every endgame
// of the plays that empty the bag still in the running (all with the same
// number of endgames).
function enumText(sim: SimUpdate): string {
  const per = sim.enumPerPlay;
  const plays = per > 0 ? Math.round(sim.enumJobs / per) : 0;
  const of = sim.enumEmptying;
  const endgames = `${per.toLocaleString()} endgame${per === 1 ? "" : "s"}${plays > 1 ? " each" : ""}`;
  let which: string;
  if (plays === 0) which = "the plays that empty the bag";
  else if (of > plays)
    which = `the ${plays === 1 ? "one" : plays.toLocaleString()} of ${of.toLocaleString()} plays that empty the bag still in the running, ${endgames}`;
  else if (plays === 1) which = `the one play that empties the bag, ${endgames}`;
  else which = `the ${plays.toLocaleString()} plays that empty the bag, ${endgames}`;
  return `Solving every endgame of ${which} · ${sim.enumSearched.toLocaleString()} of ${sim.enumJobs.toLocaleString()} solved`;
}

// Whether the sim is searching the endgames of the plays that empty the
// bag (its rollouts waiting).
function enumerating(sim: SimUpdate): boolean {
  return sim.running && sim.enumRunning;
}

function SimTable({ sim: whole }: { sim: SimUpdate }) {
  // A sim comparing with no read shows the sim without it while that
  // runs, then the sim with the read, each play's change beside it.
  const sim = whole.phase === "baseline" && whole.baseline ? baselineView(whole) : whole;
  const ch = changes(whole);
  const cmp = ch.size > 0;
  // Sorted by the change with the read, biggest gain first, or by rank.
  const [byDelta, setByDelta] = useState(false);
  const picks = usePicks();
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const played = game.turns[turn]?.move;
  const pins = useApp((s) => s.pinned[posKey(s)]) ?? [];
  const net = useNet();
  // Drawn a hundred rows at a time, as they're scrolled to: a sim of
  // many plays redraws them every second.
  const [n, more] = useGrowing<HTMLTableRowElement>(sim.plays.length, 100);
  const told = (c?: { kind: string }) => (c && (c.kind === "up" || c.kind === "down") ? 1 : 0);
  const order =
    cmp && byDelta
      ? [...sim.plays].sort((a, b) => {
          const ca = ch.get(a.move.siu);
          const cb = ch.get(b.move.siu);
          return told(cb) - told(ca) || (cb?.d ?? -Infinity) - (ca?.d ?? -Infinity);
        })
      : sim.plays;
  // The user's pinned plays and the one played here sit at their rank,
  // and stay in view: below the rows shown they keep to the bottom of the
  // list, above them to the top (under the header), stacked in rank
  // order. Those not drawn yet follow the rows drawn, at the bottom.
  const pinned = (m: GenMove) => pins.some((x) => x.move.siu === m.siu);
  const isPlayed = (m: GenMove) => played !== undefined && normalize(m.move) === normalize(played);
  const kept = order.filter((p) => pinned(p.move) || isPlayed(p.move));
  const slot = new Map(kept.map((p, j) => [p.move.siu, j]));
  const drawn = order.slice(0, n);
  const late = kept.filter((p) => !drawn.includes(p));
  const ranks = new Map(sim.plays.map((p, i) => [p.move.siu, i]));
  const table = useRef<HTMLTableElement>(null);
  useKeptRows(table);
  // A phone scrolls the table sideways, its move kept at the left.
  useStickyMove(table, isPhone);
  // Another position's sim starts at its top.
  const viewport = useScrollTop<HTMLDivElement>(useApp(posKey));
  const row = (p: SimPlay, rank: number) => {
    const m = p.move;
    const on = picks.some((x) => x.siu === m.siu);
    const j = slot.get(m.siu);
    const top = j !== undefined;
    return (
      <Table.Tr
        key={m.move}
        onClick={(e) => clickMove(e, m)}
        onDoubleClick={(e) => playMove(e, m)}
        className={[top && "sim-pin", on && "on"].filter(Boolean).join(" ") || undefined}
        bg={on ? "var(--mantine-color-teal-light)" : undefined}
        style={top ? ({ cursor: "pointer", "--pin-above": j, "--pin-below": kept.length - 1 - j } as CSSProperties) : { cursor: "pointer" }}
      >
        {kept.length > 0 && (
          <Table.Td className={isPhone ? "stick stick-rank" : undefined} pr={0}>
            {top && (
              <span className="sim-rank" title={`Its rank: #${rank + 1} of ${sim.plays.length}`}>
                #{rank + 1}
              </span>
            )}
          </Table.Td>
        )}
        <MoveCells
          move={m.move}
          bold={m.bingo}
          sticky={isPhone}
          after={
            <>
              {isPlayed(m) && <PlayedBadge />}
              {pinned(m) && <IconPinFilled size={11} color="var(--mantine-color-dimmed)" style={{ marginLeft: 4 }} />}
              {p.matched && (
                <Tooltip label="Simmed as much as the leader, on the same luck">
                  <IconEqual size={12} color="var(--mantine-color-teal-5)" style={{ marginLeft: 4 }} />
                </Tooltip>
              )}
            </>
          }
        />
        <Table.Td ff="monospace">{m.leave}</Table.Td>
        <Table.Td ta="right">{m.score}</Table.Td>
        <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
          {p.exact ? (
            // The whole cell: the number is what's explained.
            <Tooltip multiline w={320} label={exactDetail(p)}>
              <span style={{ cursor: "help" }}>
                {winText(p.win)}
                <Text span size="xs" c="teal">
                  {" "}exact
                </Text>
              </span>
            </Tooltip>
          ) : p.iters === 0 ? (
            <Text span c="dimmed">
              –
            </Text>
          ) : (
            <>
              {winText(p.win)}
              {!cmp && (
                <Text span size="xs" c="dimmed">
                  {" "}±{(z99 * p.winSE).toFixed(1)}
                </Text>
              )}
            </>
          )}
        </Table.Td>
        {cmp ? (
          <>
            <BaseWinCell c={ch.get(m.siu)} />
            <DeltaCell c={ch.get(m.siu)} />
          </>
        ) : (
          <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
            {p.iters === 0 && !p.exact ? (
              <Text span c="dimmed">
                –
              </Text>
            ) : (
              p.equity.toFixed(1)
            )}
            {!p.exact && p.iters > 0 && (
              <Text span size="xs" c="dimmed">
                {" "}±{(z99 * p.equitySE).toFixed(1)}
              </Text>
            )}
          </Table.Td>
        )}
        <Table.Td ta="right">{p.iters.toLocaleString()}</Table.Td>
        {net && <NetCell v={net.values[m.siu]} />}
      </Table.Tr>
    );
  };
  return (
    <>
      <SimStatus sim={sim} stage={whole.baseline && whole.running ? (whole.phase === "baseline" ? "Without the read (1 of 2)" : "With the read (2 of 2)") : ""} />
      <ReadNote sim={sim} />
      <CompareNote sim={whole} />
      <RankNote sim={sim} />
      <ScrollArea viewportRef={viewport} style={{ flex: 1, minHeight: 0 }} offsetScrollbars>
        <Table ref={table} className={isPhone ? "stick-move" : undefined} stickyHeader highlightOnHover verticalSpacing={4} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
          <Table.Thead>
            <Table.Tr>
              {kept.length > 0 && <Table.Th className={isPhone ? "stick stick-rank" : undefined} pr={0} />}
              <MoveHeader sticky={isPhone} />
              <Table.Th>Leave</Table.Th>
              <Table.Th ta="right">Score</Table.Th>
              <Table.Th ta="right">
                <Tooltip multiline w={320} label={rankingTip}>
                  <span style={{ textDecoration: "underline dotted" }}>Win %</span>
                </Tooltip>
              </Table.Th>
              {cmp ? (
                <>
                  <Table.Th ta="right">
                    <Tooltip multiline w={260} label="Win % with their racks dealt at random, the same plays simmed first">
                      <span style={{ textDecoration: "underline dotted" }}>No read</span>
                    </Tooltip>
                  </Table.Th>
                  <Table.Th ta="right" style={{ cursor: "pointer", userSelect: "none" }} onClick={() => setByDelta(!byDelta)}>
                    <Tooltip
                      multiline
                      w={300}
                      label={`What the read changed: win % with it less without it; ≈ within the sims' noise (99%, over the whole table); the arrow, places moved. Click to sort by it${byDelta ? " (again: by rank)" : ""}.`}
                    >
                      <span style={{ textDecoration: "underline dotted" }}>Δ{byDelta ? " ↓" : ""}</span>
                    </Tooltip>
                  </Table.Th>
                </>
              ) : (
                <Table.Th ta="right">Equity</Table.Th>
              )}
              <Table.Th ta="right">Rollouts</Table.Th>
              {net && <NetHeader net={net.net} />}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {drawn.map((p) => row(p, ranks.get(p.move.siu) ?? 0))}
            {n < sim.plays.length && <tr ref={more} style={{ height: 1 }} />}
            {late.map((p) => row(p, ranks.get(p.move.siu) ?? 0))}
          </Table.Tbody>
        </Table>
        <Group justify="center" my="xs" gap="xs">
          {!sim.running && <NetButton sius={sim.plays.map((p) => p.move.siu)} />}
          <Text size="xs" c="dimmed">
            Intervals are 99% confidence
          </Text>
        </Group>
      </ScrollArea>
    </>
  );
}

// Why plays that seem out of order by win % aren't: the leaders all but
// certain to win (or lose), ranked by equity.
function RankNote({ sim }: { sim: SimUpdate }) {
  const note = rankNote(sim.plays);
  if (!note) return null;
  return (
    <Tooltip multiline w={320} label={rankingTip}>
      <Text size="xs" c="dimmed" px={8}>
        {note}
      </Text>
    </Tooltip>
  );
}

// How the sim stands, in a light bar: running (blue, a spinner: time,
// rollouts, speed, what stops it), done (green, a check: why it stopped),
// stopped (gray), or failed (red).
function SimStatus({ sim, stage = "" }: { sim: SimUpdate; stage?: string }) {
  // The engine's count of rollouts once done, if it gives one (a sample
  // may be several rollouts), else the plays' own.
  const rollouts = sim.rollouts > 0 ? sim.rollouts : sim.plays.reduce((n, p) => n + p.iters, 0);
  const secs = sim.ms / 1000;
  // Moves made in the rollouts (an endgame search's positions aren't
  // counted), over the time since they started: not a read or an
  // enumeration of endgames before them.
  const overMs = sim.rolloutMs > 0 ? sim.rolloutMs : sim.ms;
  const perSec = overMs > 0 ? (sim.nodes * 1000) / overMs : 0;
  const speed = perSec >= 10000 ? `${Math.round(perSec / 1000).toLocaleString()}k moves/s` : perSec >= 1 ? `${Math.round(perSec).toLocaleString()} moves/s` : "";
  const facts = [
    secs > 0 ? `${secs.toFixed(0)} s` : "",
    rollouts ? `${rollouts.toLocaleString()} rollouts` : "",
    sim.threads > 0 ? `${sim.threads} thread${sim.threads === 1 ? "" : "s"}` : "",
    speed,
  ]
    .filter(Boolean)
    .join(" · ");
  let color: string, icon: React.ReactNode, text: string;
  if (sim.error) {
    [color, icon, text] = ["red", <IconAlertTriangle size={14} />, `The sim failed: ${sim.error}`];
  } else if (sim.running && sim.reading) {
    [color, icon, text] = ["blue", <Loader size={12} color="blue" />, `${stage ? `${stage} · ` : ""}Reading the opponent's leave first${secs > 0 ? ` · ${secs.toFixed(0)} s` : "…"}`];
  } else if (enumerating(sim)) {
    [color, icon, text] = [
      "blue",
      <Loader size={12} color="blue" />,
      `${enumText(sim)}${secs > 0 ? ` · ${secs.toFixed(0)} s` : ""}`,
    ];
  } else if (sim.running) {
    [color, icon, text] = [
      "blue",
      <Loader size={12} color="blue" />,
      `${stage ? `${stage} · ` : ""}Simming${facts ? ` · ${facts}` : "…"}${sim.bai ? ` · stops once the best play is clear at ${sim.stop}%` : " · until stopped"}`,
    ];
  } else if (sim.status === "stop") {
    [color, icon, text] = ["gray", <IconPlayerStopFilled size={12} />, `Stopped${facts ? ` · ${facts}` : ""}`];
  } else {
    [color, icon, text] = ["green", <IconCircleCheckFilled size={14} />, `${stopped(sim)}${facts ? ` · ${facts}` : ""}`];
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

// What the sim knew of the opponent's rack: a read of their last play
// (what it read), or why there was none (their racks then at random).
function ReadNote({ sim }: { sim: SimUpdate }) {
  if (!sim.infer || sim.reading) return null;
  const r = sim.read;
  let text: string;
  if (r) {
    const how =
      r.sims === 0
        ? "from leave values (their exchange)"
        : r.enumerated
          ? `every leave measured by ${r.sims.toLocaleString()} mini-sims`
          : `${r.measured.toLocaleString()} measured by ${r.sims.toLocaleString()} mini-sims`;
    text = `Their racks dealt from a read of their last play: ${r.leaves.toLocaleString()} leaves of ${r.kept} ${r.kept === 1 ? "tile" : "tiles"}, ${how}${r.hasBits ? ` · ${r.bits.toFixed(2)} bits` : ""}`;
    if (r.held) text = `Their racks dealt from the read of their play before, held over (they passed or a phony came off): ${r.leaves.toLocaleString()} leaves`;
    else if (r.earlier) text += ` · carried from their play before (power ${r.carry})`;
  } else if (sim.noRead) {
    text = `No read: ${sim.noRead.replace(/\.$/, "")}. Their racks were dealt at random.`;
  } else if (!sim.running) {
    text = "No read: their racks were dealt at random.";
  } else return null;
  return (
    <Group gap={6} wrap="nowrap" px={8} align="flex-start">
      <IconEye size={13} style={{ flexShrink: 0, marginTop: 2 }} color="var(--mantine-color-dimmed)" />
      <Text size="xs" c="dimmed">
        {text}
        {r && !sim.running && sim.plays.length > 0 && (
          <>
            {" · "}
            <Anchor component="button" type="button" size="xs" onClick={() => useApp.getState().openDetails(sim.plays[0].move.siu, "read")}>
              See the read
            </Anchor>
          </>
        )}
      </Text>
    </Group>
  );
}

function stopped(sim: SimUpdate): string {
  switch (sim.status) {
    case "threshold":
      return `Done: the best play is clear at ${sim.stop}%`;
    case "sample-limit":
      return "Done: the per-play rollout cap was reached";
    case "best-arm-limit":
      return "Done: the leader reached its rollout cap";
    case "movetime":
      return "Done: time's up";
    case "stop":
      return "Stopped";
    case "cutoff":
    case "decided":
      return "Done: the game is decided";
    default:
      return "Done";
  }
}

// A move as the scorecard and the move list write it, compared: the tiles
// it plays through, in parentheses ("E3 JAVE(LI)N"), as dots.
function normalize(m: string): string {
  // A tile through, one dot: [CH] and OMGNums' ?5 and ?[13] too.
  const one = (tiles: string) => tiles.replace(/\??\[[^\]]*\]/g, "#").replace(/\?./g, "#");
  const through = m.replace(/\(([^)]*)\)/g, (_, tiles: string) => ".".repeat(one(tiles).length));
  return through.trim().replace(/\s+/g, " ").toUpperCase();
}

// The user's plays pinned to this position's sims: each matched to the
// leader (simmed as much as it, on the same luck) or simmed as any other;
// after a sim of the position, how each did: its rank, win % and equity,
// and its rollouts (as many as the leader's, once topped up). A sim of the
// position before they were pinned doesn't have them. Clicking one shows
// it on the board.
function Pinned({ peg }: { peg: PegUpdate | null }) {
  const pins = useApp((s) => s.pinned[posKey(s)]);
  const sim = useApp((s) => s.sim);
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const selected = useApp((s) => s.selected);
  const { unpin, setMatch, select } = useApp.getState();
  if (!pins?.length) return null;
  const shown = !peg && sim && sim.line === game.line && sim.turn === turn ? sim : null;
  const most = shown ? Math.max(0, ...shown.plays.map((p) => p.iters)) : 0;
  const missing = shown && pins.some((p) => !shown.plays.some((x) => x.move.siu === p.move.siu));
  return (
    <Stack {...guide("pinned")} gap={2} px={6} py={4} style={{ borderRadius: 6, background: "var(--app-sunken)" }}>
      <Group justify="space-between">
        <Text size="xs" fw={700} c="dimmed">
          Your plays
        </Text>
        {missing && (
          <Text size="xs" c="dimmed">
            Simulate again to include them
          </Text>
        )}
      </Group>
      {pins.map((p) => {
        const rank = shown ? shown.plays.findIndex((x) => x.move.siu === p.move.siu) : -1;
        const r = rank >= 0 ? shown!.plays[rank] : null;
        const on = selected?.siu === p.move.siu;
        return (
          <div key={p.move.siu}>
            <Group gap="xs" wrap="nowrap">
              <IconPinFilled size={12} color="var(--mantine-color-dimmed)" />
              <Text
                size="sm"
                ff="monospace"
                fw={on ? 700 : undefined}
                style={{ flex: 1, whiteSpace: "nowrap", cursor: "pointer" }}
                onClick={() => select(on ? null : p.move)}
              >
                {p.move.move.trim()}{" "}
                <Text span size="xs" c="dimmed">
                  {p.move.score}
                </Text>
              </Text>
              {!peg && (
                <Tooltip label="Sim it as much as the leading play, on the same luck, to compare them fairly">
                  <Checkbox size="xs" label="Match the leader" checked={p.match} onChange={(e) => setMatch(p.move.siu, e.currentTarget.checked)} />
                </Tooltip>
              )}
              <CloseButton size="sm" aria-label="Unpin" onClick={() => unpin(p.move.siu)} />
            </Group>
            {peg && pegRank(peg, p.move.siu) && (
              <Text size="xs" c="dimmed" pl={20}>
                {pegRank(peg, p.move.siu)}
              </Text>
            )}
            {r && shown && (
              <Text size="xs" c="dimmed" pl={20}>
                #{rank + 1} of {shown.plays.length} · {winText(r.win)}% {r.exact ? "exact" : `±${(z99 * r.winSE).toFixed(1)}`} · equity{" "}
                {r.equity.toFixed(1)} ·{" "}
                {r.iters.toLocaleString()} rollouts
                {r.matched && !shown.running && (r.iters >= most ? " (= the leader)" : " (not topped up: the sim was stopped)")}
              </Text>
            )}
          </div>
        );
      })}
    </Stack>
  );
}

// The value net's verdicts on the position shown's moves, if it was asked.
function useNet() {
  return useApp((s) => s.netValues[posKey(s)]) ?? null;
}

function NetHeader({ net }: { net: string }) {
  return (
    <Table.Th ta="right">
      <Tooltip label={`The value net's chance to win (${net}): the position the move leaves, judged at once`}>
        <span>Net %</span>
      </Tooltip>
    </Table.Th>
  );
}

function NetCell({ v }: { v?: NetValue }) {
  if (!v) return <Table.Td />;
  const sign = (x: number) => (x >= 0 ? "+" : "") + x.toFixed(0);
  const label = (
    <>
      The net expects a final spread of {sign(v.spread)}
      {v.opp && (
        <>
          <br />
          and the opponent next to bingo {v.oppBingo.toFixed(0)}% of the time, scoring {v.oppScore.toFixed(0)}
        </>
      )}
    </>
  );
  return (
    <Table.Td ta="right">
      <Tooltip label={label} position="left" multiline w={240}>
        <span>{v.win.toFixed(1)}</span>
      </Tooltip>
    </Table.Td>
  );
}

// Asks the value net about the moves listed (those it hasn't judged).
function NetButton({ sius }: { sius: string[] }) {
  const netsAllowed = useApp((s) => !s.game || searchAllowed(s.game, "nets"));
  const netBusy = useApp((s) => s.netBusy);
  const net = useNet();
  const running = useApp((s) => !!s.sim?.running || !!s.endgame?.running || !!s.infer?.running || !!s.peg?.running || !!s.analysis?.running);
  const all = !!net && sius.every((s) => net.values[s]);
  // The nets run in the desktop app's engine (or a Triton server), not in
  // a browser.
  if (all || isWeb || !netsAllowed) return null;
  return (
    <Tooltip label="Have the value net judge these moves: its chance to win after each">
      <Button
        size="compact-xs"
        variant="default"
        leftSection={<IconBrain size={12} />}
        loading={netBusy}
        disabled={running}
        onClick={() => useApp.getState().evalNet(sius)}
      >
        Net values
      </Button>
    </Tooltip>
  );
}
