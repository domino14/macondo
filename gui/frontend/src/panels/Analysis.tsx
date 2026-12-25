import { Fragment, useMemo, useState } from "react";
import { drawerSize } from "../phone";
import { useBeside } from "./beside";
import {
  ActionIcon,
  Alert,
  Badge,
  Button,
  Drawer,
  Group,
  Paper,
  Progress,
  ScrollArea,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Switch,
  Table,
  Text,
  Tooltip,
} from "@mantine/core";
import { IconChevronDown, IconChevronRight, IconPlayerStopFilled, IconReportAnalytics } from "@tabler/icons-react";
import { AnalysisSettings, type GameReport, type GenMove, type GameView, type ReportPeg, type ReportPlay, type TurnReport } from "../../bindings/github.com/domino14/macondo/gui/models";
import { clickMove, usePicks } from "../picks";
import { useApp } from "../store";
import { guide } from "../guide/targets";
import { AnalyzedTurns, Cost, LivePlays, count, duration, mistakeColors, searchNames, useNow } from "./LiveAnalysis";
import { AnalysisSettingsButton } from "./AnalysisSettingsModal";
import { LineTable } from "./Endgame";
import { PlayCard } from "./PlayCard";
import { exactDetail } from "../simText";
import { roundNumbers } from "./rounds";
import { MoveCells, MoveHeader } from "./MoveCells";
import { ByTile, PegMode, pegAssumes, pegRecord, resultsOf, tally } from "./Peg";
import { ResultOrders, ordered } from "./PegExplorer";

// The game's analysis: every move of the line shown graded against the
// best the engine finds, as Woogles' analyses are. It runs here, the board
// following the turn being analyzed; then its report: each player's
// mistakes, their chances across the game, and each turn with its best
// plays. An analysis saved for the game loaded is shown again.

// The button that opens the analysis's panel, saying how it stands.
export function AnalysisButton() {
  const a = useApp((s) => s.analysis);
  const game = useApp((s) => s.game);
  const openAnalysis = useApp((s) => s.openAnalysis);
  let label = "Analyze game";
  if (a?.running) label = a.progress.total ? `Analyzing: ${a.progress.done} of ${a.progress.total}` : "Analyzing…";
  else if (a?.report && game && a.line === game.line) label = "Game analysis";
  return (
    // A button like the others that act (Details, Infer), not a label's
    // look beside the scorecard's title.
    <Tooltip label={a?.report || a?.running ? "Open the game's analysis" : "Compare every move of the game with the best the engine finds"} openDelay={400}>
      <Button {...guide("analyze")} size="compact-xs" variant={a?.running ? "light" : "default"} leftSection={<IconReportAnalytics size={12} />} onClick={() => openAnalysis(true)}>
        {label}
      </Button>
    </Tooltip>
  );
}

export function GameAnalysis() {
  const open = useApp((s) => s.analysisOpen);
  const game = useApp((s) => s.game);
  const a = useApp((s) => s.analysis);
  const { openAnalysis } = useApp.getState();
  const [again, setAgain] = useState(false);
  const shown = a && game && a.line === game.line ? a : null;
  const starting = !shown || (again && !shown.running);
  useBeside("analysis", open && !!game, 600);
  return (
    <Drawer
      opened={open && !!game}
      onClose={() => {
        openAnalysis(false);
        setAgain(false);
      }}
      position="right"
      size={drawerSize(600)}
      withOverlay={false}
      lockScroll={false}
      title={
        <Group gap={6}>
          <IconReportAnalytics size={16} />
          <Text fw={700}>Game analysis</Text>
        </Group>
      }
      styles={{ body: { height: "calc(100% - 60px)" } }}
    >
      {game &&
        (starting ? (
          <Start game={game} onStart={() => setAgain(false)} />
        ) : shown!.running ? (
          <Running game={game} />
        ) : shown!.report ? (
          <Report game={game} report={shown!.report} saved={shown!.saved} saveError={shown!.saveError} ms={shown!.ms} onAgain={() => setAgain(true)} />
        ) : (
          <Stack>
            <Alert color={shown!.stopped ? "gray" : "red"} title={shown!.stopped ? "Stopped" : "The analysis failed"}>
              {shown!.stopped ? `The analysis was stopped after ${shown!.progress.done} turns.` : shown!.error}
            </Alert>
            {(shown!.progress.turns ?? []).length > 0 && <AnalyzedTurns turns={shown!.progress.turns} game={game} onClick={(t) => useApp.getState().setTurn(t)} />}
            <Group>
              <Button onClick={() => setAgain(true)}>Analyze again</Button>
            </Group>
          </Stack>
        ))}
    </Drawer>
  );
}

// Before an analysis: whose moves, on how many threads.
function Start({ game, onStart }: { game: GameView; onStart: () => void }) {
  const st = useApp((s) => s.analysisSettings);
  const { setAnalysisSettings, startAnalysis } = useApp.getState();
  return (
    <Stack gap="md">
      <Text size="sm">
        Every move of the {game.line === 0 ? "game" : "variation shown"} is compared with the best the engine finds: a sim
        while there are more than seven tiles in the bag, a longer one down to {st.pegMaxBag + 1}, the pre-endgame with{" "}
        {st.pegMaxBag === 1 ? "one" : `${st.pegMaxBag} or fewer`}, the endgame with none. The report gives each player's mistakes and the rating they suggest, their chances across the game, and
        each turn's best plays. A game takes a few minutes; nothing else can be searched meanwhile.
      </Text>
      <Text size="sm" c="dimmed">
        A game loaded from Woogles, cross-tables, a web address or a GCG file, unedited, keeps its analysis in the Library, with a
        copy of the game, and shows it whenever it's loaded again.
      </Text>
      <Stack gap={4}>
        <Text size="sm" fw={500}>
          Whose moves
        </Text>
        <SegmentedControl
          value={st.player}
          onChange={(v) => setAnalysisSettings(new AnalysisSettings({ ...st, player: v }))}
          data={[
            { label: "Both players'", value: "" },
            { label: game.players[0] ?? "Player 1", value: "0" },
            { label: game.players[1] ?? "Player 2", value: "1" },
          ]}
        />
      </Stack>
      <AnalysisSettingsButton />
      <Group justify="flex-end">
        <Button
          leftSection={<IconReportAnalytics size={16} />}
          onClick={() => {
            onStart();
            startAnalysis();
          }}
          disabled={game.turns.length === 0}
        >
          Analyze
        </Button>
      </Group>
    </Stack>
  );
}

// An analysis under way.
function Running({ game }: { game: GameView }) {
  const a = useApp((s) => s.analysis)!;
  const follow = useApp((s) => s.analysisFollow);
  const { stopAnalysis, setAnalysisFollow, setTurn, setPeek } = useApp.getState();
  const picks = usePicks();
  const picked = (m: GenMove) => picks.some((x) => x.siu === m.siu);
  const now = useNow();
  const p = a.progress;
  const turn = p.turn >= 0 ? game.turns[p.turn] : null;
  return (
    <Stack h="100%" gap="sm">
      <PlayCard />
      <Paper withBorder p="sm">
        <Group justify="space-between" wrap="nowrap">
          <Text size="sm" fw={600}>
            {p.total ? `${p.done} of ${p.total} turns analyzed` : "Starting…"}
          </Text>
          <Group gap="xs" wrap="nowrap">
            <Text size="xs" c="dimmed">
              {duration(now - a.started)}
            </Text>
            <Button size="compact-sm" color="red" variant="light" leftSection={<IconPlayerStopFilled size={14} />} onClick={() => stopAnalysis()}>
              Stop
            </Button>
          </Group>
        </Group>
        <Progress mt="xs" value={p.total ? (p.done / p.total) * 100 : 0} size="sm" animated />
      </Paper>
      <Switch size="xs" label="The board follows the turn being analyzed" checked={follow} onChange={(e) => setAnalysisFollow(e.currentTarget.checked)} />
      {turn && (
        <Stack gap={4}>
          <Text size="sm">
            Round {roundNumbers(game)[p.turn] ?? p.turn + 1}: <b>{game.players[turn.player]}</b>, with <span style={{ fontFamily: "monospace" }}>{turn.rack}</span>, played{" "}
            <b style={{ fontFamily: "monospace" }}>{turn.move.trim()}</b> for {turn.score}
          </Text>
          {p.search && (
            <Text size="xs" c="dimmed">
              {searchNames[p.search] ?? "Searching"} · {duration(now - p.searchStart)}
            </Text>
          )}
          {(p.plays ?? []).length > 0 && (
            <LivePlays
              plays={p.plays}
              onHover={(lp) => {
                // A play pointed at is shown on the board, at its turn;
                // clicked, it's picked, to submit or pin.
                if (lp && useApp.getState().turn === p.turn) setPeek(lp.move);
                else if (!lp) setPeek(null);
              }}
              onPick={(e, lp) => {
                if (useApp.getState().turn === p.turn) clickMove(e, lp.move);
              }}
              picked={picked}
            />
          )}
        </Stack>
      )}
      <Text size="xs" fw={700} c="dimmed" tt="uppercase" style={{ letterSpacing: 0.5 }}>
        Turns analyzed
      </Text>
      <ScrollArea style={{ flex: 1 }} type="auto">
        <AnalyzedTurns turns={p.turns ?? []} game={game} onClick={setTurn} />
      </ScrollArea>
    </Stack>
  );
}

// An analysis's report.
function Report({ game, report, saved, saveError, ms, onAgain }: { game: GameView; report: GameReport; saved: string; saveError: string; ms: number; onAgain: () => void }) {
  const turn = useApp((s) => s.turn);
  const { setTurn } = useApp.getState();
  const players = report.players ?? [];
  return (
    <Stack h="100%" gap="sm">
      <PlayCard />
      <SimpleGrid cols={2} spacing="sm">
        {players.map((p, i) => (
          <PlayerCard key={i} p={p} name={game.players[i] ?? p.name} />
        ))}
      </SimpleGrid>
      <WinGraph game={game} report={report} turn={turn} onTurn={setTurn} />
      {(report.failed ?? []).length > 0 && (
        <Alert color="orange" title="Turns that couldn't be analyzed">
          {report.failed.map((f, i) => (
            <Text key={i} size="xs">
              {/* Numbered as the scorecard's rounds, as the turns below. */}
              Round {roundNumbers(game)[f.turn] ?? f.turn + 1} ({game.players[game.turns[f.turn]?.player] ?? f.player}): {f.why}
            </Text>
          ))}
        </Alert>
      )}
      <ScrollArea style={{ flex: 1 }} type="auto">
        <ReportTurns game={game} report={report} turn={turn} onTurn={setTurn} />
      </ScrollArea>
      <Group justify="space-between" wrap="nowrap">
        <Text size="xs" c="dimmed" style={{ flex: 1 }}>
          {saved ? "Saved in the Library, with a copy of the game. " : saveError ? `Not saved in the Library: ${saveError}. ` : ""}
          {report.woogles ? `Woogles' analysis, made ${report.by ? `by ${report.by}'s` : "by a volunteer's"} Macondo ${report.analyzer}` : `By Macondo ${report.analyzer}`}
          {report.when ? `, ${new Date(report.when).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}` : ""}
          {ms ? ` in ${duration(ms)}` : ""}.
          {report.readBudget > 0
            ? ` Its sims read the opponent's leave from their last play first (${report.readBudget.toLocaleString()} mini-sims), and dealt their racks from the read.`
            : " Its sims dealt the opponent's racks at random."}
        </Text>
        <Button size="xs" variant="default" onClick={onAgain}>
          Analyze again
        </Button>
      </Group>
    </Stack>
  );
}

// A player's game: the mistake index first (lower is better), the rating
// it suggests, and what it's made of.
function PlayerCard({ p, name }: { p: GameReport["players"][number]; name: string }) {
  if (p.turns === 0) {
    return (
      <Paper withBorder p="sm">
        <Text fw={600}>{name}</Text>
        <Text size="xs" c="dimmed">
          Not analyzed
        </Text>
      </Paper>
    );
  }
  return (
    <Paper withBorder p="sm">
      <Text fw={600} truncate>
        {name}
      </Text>
      <Group gap="lg" mt={4} align="flex-end">
        <Tooltip label="0.2 for each small mistake, 0.5 for each medium one, 1 for each large one: lower is better" multiline w={260}>
          <Stack gap={0}>
            <Text size="xl" fw={700} lh={1.1}>
              {p.mistakeIndex.toFixed(1)}
            </Text>
            <Text size="xs" c="dimmed">
              mistake index
            </Text>
          </Stack>
        </Tooltip>
        <Stack gap={0}>
          <Text size="xl" fw={700} lh={1.1}>
            {count(p.rating)}
          </Text>
          <Text size="xs" c="dimmed">
            rating it suggests
          </Text>
        </Stack>
      </Group>
      <Text size="xs" mt={6}>
        Best move {p.optimal} of {p.turns} times · avg {p.avgWinLoss.toFixed(1)}% lost
      </Text>
      {p.availableBingos > 0 && (
        <Tooltip multiline w={300} label={bingosCounted}>
          <Text size="xs" w="fit-content" style={{ cursor: "help" }}>
            Bingo was best {p.availableBingos} {p.availableBingos === 1 ? "time" : "times"} ·{" "}
            <Text span inherit c={p.missedBingos ? "grape" : undefined}>
              {p.missedBingos} missed
            </Text>
          </Text>
        </Tooltip>
      )}
      <Group gap={4} mt={4}>
        {(
          [
            ["Large", p.large],
            ["Medium", p.medium],
            ["Small", p.small],
          ] as const
        ).map(([k, n]) => (
          <Badge key={k} size="sm" variant="light" color={n ? mistakeColors[k] : "gray"}>
            {n} {k.toLowerCase()}
          </Badge>
        ))}
      </Group>
    </Paper>
  );
}

// How bingos missed are counted (the analyzer's bingoWasBest and
// missedBingo).
export const bingosCounted =
  "Turns where the best play was a bingo, and how many of those the player made a worse play that wasn't a bingo. Bingos played when something else was best aren't counted.";

const graphW = 560;
const graphH = 120;
const pad = { l: 28, r: 8, t: 8, b: 16 };

// The first player's chances after each move analyzed (from the other's
// moves too), a dot per move colored by its mistake; clicked, the turn.
function WinGraph({ game, report, turn, onTurn }: { game: GameView; report: GameReport; turn: number; onTurn: (t: number) => void }) {
  const [hover, setHover] = useState<number | null>(null);
  const points = useMemo(
    () =>
      (report.turns ?? [])
        .filter((t) => t.win >= 0)
        .map((t) => ({ t, y: t.player === 0 ? t.win : 100 - t.win })),
    [report],
  );
  if (points.length < 2) return null;
  const n = game.turns.length;
  const x = (turn: number) => pad.l + ((graphW - pad.l - pad.r) * turn) / Math.max(1, n - 1);
  const y = (v: number) => pad.t + ((graphH - pad.t - pad.b) * (100 - v)) / 100;
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p.t.turn).toFixed(1)},${y(p.y).toFixed(1)}`).join(" ");
  const h = hover !== null ? points[hover] : null;
  const first = game.players[0] ?? "Player 1";
  return (
    <Stack gap={2}>
      <Text size="xs" c="dimmed">
        {first}'s chances to win after each move
      </Text>
      <div style={{ position: "relative" }}>
        <svg width="100%" viewBox={`0 0 ${graphW} ${graphH}`} style={{ display: "block" }} onMouseLeave={() => setHover(null)}>
          {[0, 50, 100].map((v) => (
            <g key={v}>
              <line x1={pad.l} x2={graphW - pad.r} y1={y(v)} y2={y(v)} stroke="var(--mantine-color-default-border)" strokeDasharray={v === 50 ? "3 3" : undefined} strokeWidth={1} />
              <text x={pad.l - 4} y={y(v) + 3} textAnchor="end" fontSize={9} fill="var(--mantine-color-dimmed)">
                {v}%
              </text>
            </g>
          ))}
          {turn < n && <line x1={x(turn)} x2={x(turn)} y1={pad.t} y2={graphH - pad.b} stroke="var(--mantine-color-teal-6)" strokeWidth={1} opacity={0.6} />}
          <path d={path} fill="none" stroke="var(--mantine-color-blue-5)" strokeWidth={2} strokeLinejoin="round" />
          {points.map((p, i) => (
            <circle
              key={p.t.turn}
              cx={x(p.t.turn)}
              cy={y(p.y)}
              r={p.t.mistake ? 4.5 : 3}
              fill={p.t.mistake ? `var(--mantine-color-${mistakeColors[p.t.mistake]}-6)` : "var(--mantine-color-blue-5)"}
              stroke="var(--mantine-color-body)"
              strokeWidth={2}
            />
          ))}
          {/* Hit targets wider than the dots. */}
          {points.map((p, i) => (
            <rect
              key={`h${p.t.turn}`}
              x={x(p.t.turn) - 8}
              y={pad.t}
              width={16}
              height={graphH - pad.t - pad.b}
              fill="transparent"
              style={{ cursor: "pointer" }}
              onMouseEnter={() => setHover(i)}
              onClick={() => onTurn(p.t.turn)}
            />
          ))}
        </svg>
        {h && (
          <Paper
            withBorder
            shadow="sm"
            px={8}
            py={4}
            style={{ position: "absolute", top: 0, left: `${(x(h.t.turn) / graphW) * 100}%`, transform: `translateX(${x(h.t.turn) > graphW / 2 ? "-105%" : "5%"})`, pointerEvents: "none" }}
          >
            <Text size="xs">
              Round {roundNumbers(game)[h.t.turn] ?? h.t.turn + 1}: {game.players[h.t.player]} <span style={{ fontFamily: "monospace" }}>{made(game, h.t)}</span>
            </Text>
            <Text size="xs" c="dimmed">
              {first} {h.y.toFixed(0)}%{h.t.mistake ? ` · ${h.t.mistake.toLowerCase()} mistake` : ""}
            </Text>
          </Paper>
        )}
      </div>
    </Stack>
  );
}

// The turns analyzed: clicked, the board goes there, and the turn opens to
// its best plays (pointed at, shown on the board) or its endgame's line.
function ReportTurns({ game, report, turn, onTurn }: { game: GameView; report: GameReport; turn: number; onTurn: (t: number) => void }) {
  // Numbered as the scorecard's rounds, both players' turns in one.
  const rounds = useMemo(() => roundNumbers(game), [game]);
  return (
    <Table fz="xs" verticalSpacing={3} highlightOnHover>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>#</Table.Th>
          <Table.Th>Player</Table.Th>
          <MoveHeader label="Played" />
          <MoveHeader label="Best" />
          <Table.Th ta="right">Cost</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {(report.turns ?? []).map((t) => (
          <Fragment key={t.turn}>
            <Table.Tr onClick={() => onTurn(t.turn)} bg={turn === t.turn ? "var(--mantine-color-teal-light)" : undefined} style={{ cursor: "pointer" }}>
              <Table.Td>{rounds[t.turn] ?? t.turn + 1}</Table.Td>
              <Table.Td>
                <Text size="xs" truncate maw={90}>
                  {game.players[t.player]}
                </Text>
              </Table.Td>
              <MoveCells move={made(game, t)} after={<Notes t={t} />} />
              <MoveCells move={t.optimal ? "" : t.best.move} />
              <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
                <Cost optimal={t.optimal} winLoss={t.winLoss} spreadLoss={t.spreadLoss} mistake={t.mistake} />
              </Table.Td>
            </Table.Tr>
            {turn === t.turn && (
              <Table.Tr>
                <Table.Td />
                <Table.Td colSpan={6}>
                  <TurnDetail t={t} them={game.players[1 - t.player] ?? "Opponent"} />
                </Table.Td>
              </Table.Tr>
            )}
          </Fragment>
        ))}
      </Table.Tbody>
    </Table>
  );
}

// The move made, as the record writes it (the analysis takes a phony
// challenged off for the pass it came to).
function made(game: GameView, t: TurnReport): string {
  return (game.turns[t.turn]?.move ?? t.played.move).trim();
}

// What else is to say of a move.
export function Notes({ t }: { t: TurnReport }) {
  const notes: [string, string, string][] = [];
  if (t.phony) notes.push([t.phonyChallenged ? "phony, off" : "phony", "red", t.phonyChallenged ? "A phony, challenged off" : "A phony that stayed on the board"]);
  if (t.missedChallenge) notes.push(["no challenge", "orange", "The opponent's phony before it wasn't challenged"]);
  if (t.missedBingo) notes.push(["missed bingo", "grape", "The best play was a bingo, and the move made was worse"]);
  if (t.blownEndgame) notes.push(["blown", "red", "A won (or tied) endgame given away"]);
  return (
    <>
      {notes.map(([label, color, tip]) => (
        <Tooltip key={label} label={tip}>
          <Badge ml={4} size="xs" variant="light" color={color}>
            {label}
          </Badge>
        </Tooltip>
      ))}
    </>
  );
}

// A turn's best plays as its search compared them, or its endgame's line.
// A play pointed at is shown on the board; clicked, it's picked, to submit
// or pin, and clicked again, put back. A sim's play opens to what its
// rollouts scored after it.
function TurnDetail({ t, them }: { t: TurnReport; them: string }) {
  const { setPeek } = useApp.getState();
  const picks = usePicks();
  const picked = (m: GenMove) => picks.some((x) => x.siu === m.siu);
  const [opened, setOpened] = useState<number | null>(null);
  const peg = t.phase === "pre-endgame";
  const byPly = (t.plays ?? []).some(hasDetail);
  return (
    <Stack gap={4} py={4}>
      <Text size="xs" c="dimmed">
        {t.phase === "endgame" ? "Endgame" : peg ? "Pre-endgame" : "Sim"}, {t.bag} in the bag, rack <span style={{ fontFamily: "monospace" }}>{t.rack}</span>
        {t.knownOppRack ? `, the opponent known to hold ${t.knownOppRack}` : ""}
        {t.read
          ? `, their racks dealt from a read (${t.readLeaves.toLocaleString()} leaves${t.readBits ? `, ${t.readBits.toFixed(2)} bits` : ""})`
          : t.noRead
            ? `, no read (${t.noRead.replace(/\.$/, "").replace(/^./, (c) => c.toLowerCase())}): their racks at random`
            : ""}
        {t.win >= 0 ? ` · ${t.name} ${t.win.toFixed(0)}% after the move made${t.optimal ? "" : `, ${t.bestWin.toFixed(0)}% after the best`}` : ""}
      </Text>
      {peg && t.peg && <PegSearch peg={t.peg} />}
      {(t.plays ?? []).length > 0 && (
        <Table fz="xs" verticalSpacing={1} highlightOnHover withRowBorders={false}>
          <Table.Thead>
            <Table.Tr>
              <MoveHeader label="Play" />
              <Table.Th>Leave</Table.Th>
              <Table.Th ta="right">Score</Table.Th>
              <Table.Th ta="right">Win</Table.Th>
              <Table.Th ta="right">{peg ? "Spread" : "Equity"}</Table.Th>
              <Table.Th ta="right">{peg ? "Orders won" : "Searched"}</Table.Th>
              {byPly && <Table.Th />}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody onMouseLeave={() => setPeek(null)}>
            {t.plays.map((p, i) => (
              <Fragment key={i}>
                <Table.Tr
                  onMouseEnter={() => setPeek(p.move.tiles?.length ? p.move : null)}
                  onClick={(e) => clickMove(e, p.move)}
                  bg={picked(p.move) ? "var(--mantine-color-teal-light)" : p.played ? "var(--mantine-color-blue-light)" : undefined}
                  style={{ cursor: "pointer" }}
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
                  <Table.Td ff="monospace">{p.move.leave}</Table.Td>
                  <Table.Td ta="right">{p.move.score}</Table.Td>
                  <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
                    {p.exact ? (
                      <Tooltip multiline w={320} label={exactDetail(p)}>
                        <span style={{ cursor: "help" }}>
                          {p.win.toFixed(1)}%
                          <Text span size="xs" c="teal">
                            {" "}exact
                          </Text>
                        </span>
                      </Tooltip>
                    ) : (
                      `${p.win.toFixed(1)}%`
                    )}
                  </Table.Td>
                  <Table.Td ta="right" c="dimmed">
                    {!peg ? p.equity.toFixed(1) : p.hasSpread ? `${p.spread >= 0 ? "+" : ""}${p.spread.toFixed(1)}` : ""}
                  </Table.Td>
                  <Table.Td ta="right" c="dimmed" style={{ whiteSpace: "nowrap" }}>
                    {peg ? (
                      <PegTally p={p} model={t.peg?.model ?? ""} />
                    ) : p.exact && p.exactEndgames ? (
                      `${count(p.exactEndgames)} endgames`
                    ) : (
                      `${count(p.iters)} rollouts`
                    )}
                  </Table.Td>
                  {byPly && (
                    <Table.Td w={24} px={0}>
                      {hasDetail(p) && (
                        <Tooltip
                          label={
                            opened === i
                              ? "Hide"
                              : peg
                                ? "Its orders of the bag: which it wins and loses, and by the tile it draws"
                                : p.exact
                                  ? "Its endgames"
                                  : "Its rollouts: what each side scored after it, ply by ply"
                          }
                          openDelay={400}
                        >
                          <ActionIcon
                            size="xs"
                            variant="subtle"
                            color="gray"
                            aria-label="Ply by ply"
                            onClick={(e) => {
                              e.stopPropagation();
                              setOpened(opened === i ? null : i);
                            }}
                          >
                            {opened === i ? <IconChevronDown size={12} /> : <IconChevronRight size={12} />}
                          </ActionIcon>
                        </Tooltip>
                      )}
                    </Table.Td>
                  )}
                </Table.Tr>
                {opened === i && (
                  <Table.Tr>
                    <Table.Td colSpan={8} pb={6}>
                      {peg ? <PegPlayDetail play={p} model={t.peg?.model ?? ""} bag={t.bag} name={t.name} /> : <PlayDetail play={p} name={t.name} />}
                    </Table.Td>
                  </Table.Tr>
                )}
              </Fragment>
            ))}
          </Table.Tbody>
        </Table>
      )}
      {t.line && (t.line.steps ?? []).length > 0 && (
        <Stack gap={0}>
          <Text size="xs">
            The best line: {t.name} {t.line.spread >= 0 ? "+" : ""}
            {t.line.spread} from here to the end.{" "}
            <Text span size="xs" c="dimmed">
              Click a move to see the line up to it on the board.
            </Text>
          </Text>
          <LineTable line={t.line} me={t.name} them={them} fz="xs" />
        </Stack>
      )}
    </Stack>
  );
}

// Whether a play has more to say than its row: a sim's endgames, its
// rollouts' time or how many emptied the bag, or what came after it; a
// pre-endgame's orders of the bag.
function hasDetail(p: ReportPlay): boolean {
  return p.exact || p.endgames > 0 || p.rolloutMs > 0 || (p.plies ?? []).length > 0 || (p.outcomes ?? []).length > 0;
}

// How a pre-endgame's search went: how it played the later turns, how
// deep its endgames were solved (the last depth finished, if its time ran
// out first), the endgames it solved, its time, and the orders of the bag
// each play was valued over.
function PegSearch({ peg }: { peg: ReportPeg }) {
  const plies = (n: number) => `${n} ${n === 1 ? "ply" : "plies"}`;
  const short = peg.status !== "done" && peg.depth < peg.plies;
  const depth =
    peg.depth === 0
      ? `No depth finished of the ${plies(peg.plies)} asked for`
      : short
        ? `Endgames solved ${plies(peg.depth)} deep, of the ${peg.plies} asked for: its time ran out`
        : `Endgames solved ${plies(peg.depth)} deep`;
  const parts = [`${count(peg.endgames)} endgames`, duration(peg.ms)];
  if (peg.orderings > 0) parts.push(`${count(peg.orderings)} orders of the bag`);
  return (
    <Group gap={6} wrap="nowrap" align="center">
      <PegMode model={peg.model} />
      <Text size="xs" c={short ? "orange" : "dimmed"}>
        {depth}
        <Text span size="xs" c="dimmed">
          {" "}· {parts.join(" · ")}
        </Text>
      </Text>
    </Group>
  );
}

// A pre-endgame's play, in its row: the orders it wins (a draw half) of
// those it was valued over, its record on hover; cut off if it was stopped
// once it couldn't be best.
function PegTally({ p, model }: { p: ReportPlay; model: string }) {
  const n = p.wins + p.draws + p.losses;
  if (p.ignored)
    return (
      <Tooltip label="Cut off: stopped once it couldn't be the best play, so only some of its orders of the bag were solved">
        <span style={{ cursor: "help" }}>cut off</span>
      </Tooltip>
    );
  if (n === 0) return null;
  return (
    <Tooltip label={pegRecord(p.wins, p.draws, p.losses, model)}>
      <span style={{ cursor: "help" }}>
        {tally(p.wins + p.draws / 2)}/{tally(n)}
      </span>
    </Tooltip>
  );
}

// A pre-endgame's play, opened: its record, how it does by the tile it
// draws, and its orders of the bag by result, losses first.
function PegPlayDetail({ play, model, bag, name }: { play: ReportPlay; model: string; bag: number; name: string }) {
  const outcomes = play.outcomes ?? [];
  const draws = outcomes[0]?.ours.length ?? 0;
  const all = ordered({ outcomes });
  return (
    <Stack gap={6} ml={4}>
      <Text size="xs" c="dimmed">
        {pegRecord(play.wins, play.draws, play.losses, model)}
        {play.ignored ? ", of the orders solved before it was cut off" : ""}. {pegAssumes(name || "the player", "the opponent", model)}
      </Text>
      {(play.tiles ?? []).length > 0 && <ByTile play={{ tiles: play.tiles }} model={model} />}
      <Text size="xs" c="dimmed">
        Each is an order the bag's {bag} tile{bag === 1 ? "" : "s"} could be drawn in, read left to right
        {draws > 0
          ? `; boxed, the ${draws === 1 ? "tile" : `${draws} tiles`} this play draws${draws < bag ? ", then those it leaves in the bag" : ""}.`
          : ". This play draws nothing: they're drawn in this order on later turns."}{" "}
        To see how one plays out, solve the pre-endgame on this turn and explore it.
      </Text>
      {[...resultsOf(model)].reverse().map((r) => (
        <ResultOrders key={r.key} r={r} outcomes={all.filter((o) => o.result === r.key)} group="all" />
      ))}
    </Stack>
  );
}

// A sim's play, opened: a play that empties the bag, its endgames, each
// solved; another, its rollouts (their time, how many emptied the bag and
// what those endgames came to) and what came after it, ply by ply.
function PlayDetail({ play, name }: { play: ReportPlay; name: string }) {
  const plies = play.plies ?? [];
  const notes: string[] = [];
  if (play.exact) notes.push(exactDetail(play));
  else if (play.iters > 0) {
    let n = `${count(play.iters)} rollouts`;
    if (play.rolloutMs > 0) n += `, ${perRollout(play.rolloutMs / play.iters)} each`;
    notes.push(n + ".");
    if (play.endgames > 0) {
      const share = Math.round((100 * play.endgames) / play.iters);
      notes.push(
        `The bag emptied in ${count(play.endgames)} of them (${share}%), and their endgames were solved: ${play.endgameWin.toFixed(1)}% won.`,
      );
    }
  }
  return (
    <Stack gap={4} ml={4}>
      {notes.map((n, i) => (
        <Text key={i} size="xs" c="dimmed">
          {n}
        </Text>
      ))}
      {plies.length > 0 && <PlyTable play={play} name={name} />}
    </Stack>
  );
}

// A rollout's time: in ms, or µs when under one.
function perRollout(ms: number): string {
  return ms >= 1 ? `${ms.toFixed(ms < 10 ? 1 : 0)} ms` : `${Math.round(ms * 1000)} µs`;
}

// What a sim's rollouts scored after a play, ply by ply, the opponent's
// reply first: points (mean and standard deviation) and how often a
// bingo; and what each side made over the plies, added up.
function PlyTable({ play, name }: { play: ReportPlay; name: string }) {
  const plies = play.plies ?? [];
  const whose = (i: number) => (i % 2 === 0 ? "Opponent" : name || "Player");
  const total = (side: number) => plies.reduce((sum, p, i) => (i % 2 === side ? sum + p.score : sum), 0);
  return (
    <Paper withBorder px={6} py={2}>
      <Table fz="xs" verticalSpacing={1} horizontalSpacing={6} withRowBorders={false} style={{ whiteSpace: "nowrap" }}>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Ply</Table.Th>
            <Table.Th>Whose</Table.Th>
            <Table.Th ta="right">Points</Table.Th>
            <Table.Th ta="right">SD</Table.Th>
            <Table.Th ta="right">Bingo %</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {plies.map((p, i) => (
            <Table.Tr key={i}>
              <Table.Td c="dimmed">{i + 1}</Table.Td>
              <Table.Td>
                <Text size="xs" truncate maw={110}>
                  {whose(i)}
                </Text>
              </Table.Td>
              <Table.Td ta="right">{p.score.toFixed(1)}</Table.Td>
              <Table.Td ta="right" c="dimmed">
                {p.stdev.toFixed(1)}
              </Table.Td>
              <Table.Td ta="right">{p.bingo.toFixed(1)}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      <Text size="xs" c="dimmed" pb={2}>
        Over {plies.length} {plies.length === 1 ? "ply" : "plies"}: {whose(1)} {total(1).toFixed(1)}, the opponent {total(0).toFixed(1)}
      </Text>
    </Paper>
  );
}
