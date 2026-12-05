import { useEffect, useMemo, useState } from "react";
import {
  Alert,
  Anchor,
  Badge,
  Button,
  Center,
  Group,
  Loader,
  Menu,
  Modal,
  NumberInput,
  Pagination,
  Paper,
  PasswordInput,
  Progress,
  ScrollArea,
  Stack,
  Table,
  Tabs,
  Text,
  Title,
  Tooltip,
} from "@mantine/core";
import { IconAlertTriangle, IconCheck, IconChevronDown, IconHeartHandshake, IconPlayerStopFilled } from "@tabler/icons-react";
import { Browser } from "@wailsio/runtime";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import {
  VolunteerSettings,
  type GameView,
  type HistoryPage,
  type SpeedResult,
  type Tile,
  type VolunteerJob,
  type VolunteerPlay,
  type VolunteerSetup,
} from "../../bindings/github.com/domino14/macondo/gui/models";
import { Board } from "../board/Board";
import { useApp } from "../store";
import icon from "../../../build/appicon.svg";

// Volunteering: the app analyzes Woogles' games, one after another, and
// sends each analysis back. The volunteer page sets it up (the API key,
// the threads, a speed test) and keeps the history of the games analyzed;
// while volunteering, the app shows the game being analyzed and nothing
// else can be done but stop.

const historyPageSize = 10;

// now is the time, every second.
function useNow(): number {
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

const count = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 0 });

function open(url: string) {
  Browser.OpenURL(url).catch(() => window.open(url, "_blank"));
}

// The volunteer page: before volunteering, and its history.
export function VolunteerModal() {
  const opened = useApp((s) => s.volunteerOpen);
  const settings = useApp((s) => s.volunteerSettings);
  const { openVolunteer, setVolunteerSettings, startVolunteer } = useApp.getState();
  const [setup, setSetup] = useState<VolunteerSetup | null>(null);
  const [tab, setTab] = useState<string | null>("volunteer");
  const [key, setKey] = useState("");
  const [changingKey, setChangingKey] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const [speed, setSpeed] = useState<SpeedResult | null>(null);
  const [speedError, setSpeedError] = useState<string | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [history, setHistory] = useState<HistoryPage | null>(null);
  const [page, setPage] = useState(1);
  const last = useApp((s) => s.volunteer);

  const reload = () => GameService.VolunteerSetup().then((s) => {
    setSetup(s);
    setSpeed(s.speed ?? null);
  });
  useEffect(() => {
    if (!opened) return;
    reload();
    setStartError(null);
    setKeyError(null);
  }, [opened]);
  useEffect(() => {
    if (opened) GameService.VolunteerHistory(page, historyPageSize).then(setHistory);
  }, [opened, page]);

  const saveKey = async () => {
    setKeyError(null);
    try {
      await GameService.SetWooglesKey(key);
      setKey("");
      setChangingKey(false);
      reload();
    } catch (e) {
      setKeyError(e instanceof Error ? e.message : String(e));
    }
  };
  const testSpeed = async () => {
    setTesting(true);
    setSpeedError(null);
    try {
      setSpeed(await GameService.SpeedTest(settings.threads));
    } catch (e) {
      setSpeedError(e instanceof Error ? e.message : String(e));
    } finally {
      setTesting(false);
    }
  };
  const start = async () => {
    setStarting(true);
    setStartError(await startVolunteer());
    setStarting(false);
  };
  const cores = setup?.cores ?? 0;

  return (
    <Modal
      opened={opened}
      onClose={() => openVolunteer(false)}
      title={
        <Group gap="xs">
          <IconHeartHandshake size={20} />
          <Text fw={600}>Volunteer for Woogles</Text>
        </Group>
      }
      size="xl"
      centered
    >
      <Tabs value={tab} onChange={setTab}>
        <Tabs.List mb="md">
          <Tabs.Tab value="volunteer">Volunteer</Tabs.Tab>
          <Tabs.Tab value="history">
            History{history && history.total > 0 ? ` (${count(history.total)})` : ""}
          </Tabs.Tab>
        </Tabs.List>

        <Tabs.Panel value="volunteer">
          <Stack gap="md">
            <Text size="sm">
              Lend your computer to Woogles: it analyzes players' games for them, one after another, and sends each analysis
              back to Woogles, where the players see it. While it volunteers the app shows the game being analyzed, and
              nothing else can be done in it until you stop.
            </Text>
            {last && !last.running && last.last && (
              <Text size="sm" c="dimmed">
                You stopped volunteering. {last.analyzed > 0 ? `Thank you: you analyzed ${count(last.analyzed)} game${last.analyzed === 1 ? "" : "s"} for Woogles that time.` : ""}
                {last.last === "handed back" ? " The game under way went back to Woogles for another volunteer." : ""}
              </Text>
            )}
            {setup && !setup.released && (
              <Alert color="yellow" icon={<IconAlertTriangle size={18} />} title="A development build">
                This Macondo ({setup.version}) isn't a release, and Woogles takes analyses only from releases. Volunteer with a
                release of Macondo.
              </Alert>
            )}

            <Stack gap={4}>
              <Text size="sm" fw={500}>
                Woogles API key
              </Text>
              {setup?.hasKey && !changingKey ? (
                <Group gap="xs">
                  <Badge color="green" variant="light">
                    Saved
                  </Badge>
                  <Text size="xs" c="dimmed">
                    as woogles-api-key in Macondo's config.yaml
                  </Text>
                  <Button size="compact-xs" variant="subtle" onClick={() => setChangingKey(true)}>
                    Change
                  </Button>
                </Group>
              ) : (
                <>
                  <Group gap="xs" align="flex-start" wrap="nowrap">
                    <PasswordInput
                      style={{ flex: 1 }}
                      placeholder="Your Woogles API key"
                      value={key}
                      onChange={(e) => setKey(e.currentTarget.value)}
                      error={keyError}
                    />
                    <Button onClick={saveKey} disabled={!key.trim()}>
                      Save key
                    </Button>
                  </Group>
                  <Text size="xs" c="dimmed">
                    Your key is on Woogles, under{" "}
                    <Anchor size="xs" onClick={() => setup && open(setup.keyURL)}>
                      Settings, API
                    </Anchor>
                    . It's kept as woogles-api-key in Macondo's config.yaml, on this computer.
                  </Text>
                </>
              )}
            </Stack>

            <NumberInput
              label="Threads"
              description={`How many of this computer's ${cores} cores the analysis uses. Fewer leave it freer for other things, and each game then takes longer.`}
              placeholder={`All ${cores}`}
              min={1}
              max={cores || undefined}
              value={settings.threads > 0 ? settings.threads : ""}
              onChange={(v) => setVolunteerSettings(new VolunteerSettings({ threads: typeof v === "number" ? Math.min(Math.max(v, 1), cores || v) : 0 }))}
              w={360}
            />

            <Stack gap="xs">
              <Group gap="sm">
                <Button variant="default" onClick={testSpeed} loading={testing}>
                  Test this computer's speed
                </Button>
                <Text size="xs" c="dimmed">
                  A five-second sim on the threads above.
                </Text>
              </Group>
              {testing && <SpeedProgress />}
              {speedError && (
                <Alert color="red" title="The speed test failed">
                  {speedError}
                </Alert>
              )}
              {speed && !testing && <SpeedVerdict r={speed} />}
            </Stack>

            {startError && (
              <Alert color="red" withCloseButton onClose={() => setStartError(null)} title="Couldn't start">
                {startError}
              </Alert>
            )}
            <Group justify="flex-end">
              <Button
                leftSection={<IconHeartHandshake size={18} />}
                onClick={start}
                loading={starting}
                disabled={!setup?.hasKey || testing}
              >
                Start volunteering
              </Button>
            </Group>
          </Stack>
        </Tabs.Panel>

        <Tabs.Panel value="history">
          <History h={history} page={page} setPage={setPage} />
        </Tabs.Panel>
      </Tabs>
    </Modal>
  );
}

// The speed test's five seconds going by.
function SpeedProgress() {
  const [t0] = useState(Date.now());
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(t);
  }, []);
  return <Progress value={Math.min(100, ((now - t0) / 5000) * 100)} size="sm" animated />;
}

// What a speed test found: fast enough, or, gently, what might help.
function SpeedVerdict({ r }: { r: SpeedResult }) {
  const rate = `${count(r.nps)} moves a second on ${r.threads} thread${r.threads === 1 ? "" : "s"}`;
  if (r.fast) {
    return (
      <Alert color="green" icon={<IconCheck size={18} />} title="Fast enough to volunteer">
        This computer simmed {rate}, more than the {count(r.recommended)} recommended. Thank you for lending it!
      </Alert>
    );
  }
  return (
    <Alert color="yellow" icon={<IconAlertTriangle size={18} />} title="A little slow for volunteering">
      <Stack gap={6}>
        <Text size="sm">
          This computer simmed {rate}, fewer than the {count(r.recommended)} recommended, so each game would take it a long
          time to analyze.
        </Text>
        <Text size="sm">
          Programs keeping the processor busy slow it down: closing them (or browser tabs, games, video calls) may help, as
          may plugging in a laptop, or giving the analysis more threads. Then test again. If it's still slow, a faster
          computer would make a better volunteer, but every game you can analyze helps.
        </Text>
      </Stack>
    </Alert>
  );
}

// The volunteer's history: the totals, and a page of the games, the
// latest first.
function History({ h, page, setPage }: { h: HistoryPage | null; page: number; setPage: (p: number) => void }) {
  if (!h) return <Loader size="sm" />;
  if (h.total === 0) {
    return (
      <Text size="sm" c="dimmed">
        No games analyzed yet. Each game you analyze for Woogles is noted here.
      </Text>
    );
  }
  return (
    <Stack gap="sm">
      <Group gap="xl">
        <Stack gap={0}>
          <Text size="xl" fw={700}>
            {count(h.analyzed)}
          </Text>
          <Text size="xs" c="dimmed">
            game{h.analyzed === 1 ? "" : "s"} analyzed
          </Text>
        </Stack>
        <Stack gap={0}>
          <Text size="xl" fw={700}>
            {duration(h.ms)}
          </Text>
          <Text size="xs" c="dimmed">
            spent analyzing
          </Text>
        </Stack>
      </Group>
      <Table striped highlightOnHover>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>When</Table.Th>
            <Table.Th>Game</Table.Th>
            <Table.Th>Players</Table.Th>
            <Table.Th>Lexicon</Table.Th>
            <Table.Th ta="right">Turns</Table.Th>
            <Table.Th ta="right">Time</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {h.entries.map((e) => (
            <Table.Tr key={e.gameID + e.claimed}>
              <Table.Td>
                <Text size="sm">
                  {new Date(e.claimed).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}
                </Text>
              </Table.Td>
              <Table.Td>
                {e.url ? (
                  <Tooltip label="See the analysis on Woogles">
                    <Anchor size="sm" ff="monospace" onClick={() => open(e.url!)}>
                      {e.gameID}
                    </Anchor>
                  </Tooltip>
                ) : (
                  <Group gap={6} wrap="nowrap">
                    <Text size="sm" ff="monospace">
                      {e.gameID}
                    </Text>
                    <Tooltip label={e.error || "Woogles was told why"} multiline w={360}>
                      <Badge size="xs" color="orange" variant="light">
                        couldn't be analyzed
                      </Badge>
                    </Tooltip>
                  </Group>
                )}
              </Table.Td>
              <Table.Td>
                <Text size="sm">{(e.players ?? []).join(" v ")}</Text>
              </Table.Td>
              <Table.Td>
                <Text size="sm">{e.lexicon}</Text>
              </Table.Td>
              <Table.Td ta="right">
                <Text size="sm">{e.turns}</Text>
              </Table.Td>
              <Table.Td ta="right">
                <Text size="sm">{duration(e.ms)}</Text>
              </Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      {h.pages > 1 && (
        <Group justify="center">
          <Pagination total={h.pages} value={page} onChange={setPage} size="sm" />
        </Group>
      )}
    </Stack>
  );
}

// The app while volunteering: the game being analyzed, on the board as the
// analysis reaches each turn, the turn's sim beside it and the turns
// analyzed; the one thing to do is stop.
export function VolunteerScreen() {
  const v = useApp((s) => s.volunteer)!;
  const game = useApp((s) => s.volunteerGame);
  const { stopVolunteer, keepVolunteering } = useApp.getState();
  const now = useNow();
  const job = v.job;
  const [hover, setHover] = useState<VolunteerPlay | null>(null);
  useEffect(() => setHover(null), [job?.turn]);

  let status: string;
  switch (v.state) {
    case "starting":
      status = "Asking Woogles for a game…";
      break;
    case "fetching":
      status = "Fetching the game…";
      break;
    case "analyzing":
      status = "Analyzing";
      break;
    default:
      status = v.nextAsk ? `No game waiting; asking again in ${duration(v.nextAsk - now)}` : "Waiting for a game";
  }

  return (
    <div style={{ position: "fixed", inset: 0, display: "flex", flexDirection: "column" }}>
      <Group h={56} px="md" justify="space-between" wrap="nowrap" style={{ borderBottom: "1px solid var(--mantine-color-default-border)", flex: "none" }}>
        <Group gap="sm" wrap="nowrap">
          <img src={icon} alt="" width={30} height={30} />
          <Title order={4}>Volunteering for Woogles</Title>
          <Badge variant="light" color={v.state === "analyzing" ? "green" : "gray"} leftSection={v.state === "analyzing" ? <Loader size={10} color="green" /> : undefined}>
            {status}
          </Badge>
        </Group>
        <Group gap="md" wrap="nowrap">
          <Text size="sm" c="dimmed">
            {count(v.analyzed)} game{v.analyzed === 1 ? "" : "s"} analyzed · volunteering for {duration(now - v.started)}
          </Text>
          {v.stopping ? (
            <Group gap="xs" wrap="nowrap">
              <Badge color="orange" variant="light">
                Stopping after this game
              </Badge>
              <Button size="xs" variant="default" onClick={() => keepVolunteering()}>
                Keep volunteering
              </Button>
              <Button size="xs" color="red" variant="light" onClick={() => stopVolunteer(true)}>
                Stop now
              </Button>
            </Group>
          ) : job ? (
            <Menu position="bottom-end" withinPortal>
              <Menu.Target>
                <Button color="red" leftSection={<IconPlayerStopFilled size={16} />} rightSection={<IconChevronDown size={14} />}>
                  Stop volunteering
                </Button>
              </Menu.Target>
              <Menu.Dropdown>
                <Menu.Item onClick={() => stopVolunteer(false)}>
                  <Text size="sm">After this game</Text>
                  <Text size="xs" c="dimmed">
                    It's analyzed and sent first
                  </Text>
                </Menu.Item>
                <Menu.Item onClick={() => stopVolunteer(true)}>
                  <Text size="sm">Now</Text>
                  <Text size="xs" c="dimmed">
                    The game goes back to Woogles for another volunteer
                  </Text>
                </Menu.Item>
              </Menu.Dropdown>
            </Menu>
          ) : (
            <Button color="red" leftSection={<IconPlayerStopFilled size={16} />} onClick={() => stopVolunteer(true)}>
              Stop volunteering
            </Button>
          )}
        </Group>
      </Group>
      <div style={{ flex: 1, minHeight: 0, display: "flex" }}>
        <div style={{ flex: 1, minWidth: 0, position: "relative" }}>
          {job && game && job.turn >= 0 ? (
            <JobBoard game={game} turn={job.turn} hover={hover} />
          ) : (
            <Center h="100%">
              <Stack align="center" gap="xs" maw={480}>
                {v.state === "waiting" || v.state === "starting" ? <IconHeartHandshake size={48} opacity={0.4} /> : <Loader />}
                <Text c="dimmed" ta="center">
                  {job ? "Getting the game ready…" : status}
                </Text>
                {v.error && !job && (
                  <Alert color="red" title="Woogles couldn't be asked for a game" w="100%">
                    {v.error}
                  </Alert>
                )}
                {v.last && v.lastError && !job && (
                  <Text size="xs" c="dimmed" ta="center">
                    The last game {v.last === "reported" ? "couldn't be analyzed, and Woogles was told why" : "went back to Woogles"}: {v.lastError}
                  </Text>
                )}
              </Stack>
            </Center>
          )}
        </div>
        <div style={{ width: 460, flex: "none", borderLeft: "1px solid var(--mantine-color-default-border)", padding: 12 }}>
          {job ? <JobPanel job={job} game={game} now={now} setHover={setHover} /> : null}
        </div>
      </div>
    </div>
  );
}

// The board at the turn being analyzed: the move made there in the play
// color, or the sim's play the pointer is on.
function JobBoard({ game, turn, hover }: { game: GameView; turn: number; hover: VolunteerPlay | null }) {
  const view = useApp((s) => s.view);
  const look = useApp((s) => s.look);
  const pos = game.positions[turn];
  const recorded = useMemo(() => {
    const next = game.positions[turn + 1];
    if (!next) return [] as Tile[];
    const squares = new Set((next.last ?? []).map(([r, c]) => r * game.dim + c));
    return (next.tiles ?? []).filter((t) => squares.has(t.row * game.dim + t.col));
  }, [game, turn]);
  if (!pos) return null;
  return (
    <Board
      bonuses={game.bonuses}
      tiles={pos.tiles}
      last={pos.last as [number, number][]}
      preview={hover ? (hover.move.tiles ?? []) : recorded}
      rack={pos.rack}
      alphabet={game.alphabet}
      view={view}
      style={look.style}
      tileColor={look.tileColor}
      boardColor={look.boardColor}
    />
  );
}

const searchNames: Record<string, string> = { sim: "Simming", peg: "Solving the pre-endgame", endgame: "Solving the endgame" };
const mistakeColors: Record<string, string> = { Small: "yellow", Medium: "orange", Large: "red" };

// The game being analyzed: who, how far along, the turn under way and its
// sim, and the turns analyzed.
function JobPanel({ job, game, now, setHover }: { job: VolunteerJob; game: GameView | null; now: number; setHover: (p: VolunteerPlay | null) => void }) {
  const turn = game && job.turn >= 0 ? game.turns[job.turn] : null;
  const mover = turn ? (game!.players[turn.player] ?? `Player ${turn.player + 1}`) : "";
  return (
    <Stack h="100%" gap="sm">
      <Paper withBorder p="sm">
        <Group justify="space-between" wrap="nowrap">
          <Stack gap={0}>
            <Text fw={600}>{game ? game.players.join(" v ") : "A game"}</Text>
            <Text size="xs" c="dimmed">
              Woogles game <span style={{ fontFamily: "monospace" }}>{job.gameID}</span>
              {game ? ` · ${game.lexicon}` : ""} · {duration(now - job.claimed)}
            </Text>
          </Stack>
          <Text size="sm" fw={600} style={{ whiteSpace: "nowrap" }}>
            {job.total ? `${job.done} of ${job.total}` : ""}
          </Text>
        </Group>
        {job.total > 0 && <Progress mt="xs" value={(job.done / job.total) * 100} size="sm" />}
      </Paper>

      {turn && (
        <Stack gap={4}>
          <Text size="sm">
            Move {job.turn + 1}: <b>{mover}</b>, with <span style={{ fontFamily: "monospace" }}>{turn.rack}</span>, played{" "}
            <b style={{ fontFamily: "monospace" }}>{turn.move.trim()}</b> for {turn.score}
          </Text>
          {job.search && (
            <Text size="xs" c="dimmed">
              {searchNames[job.search] ?? "Searching"} · {duration(now - job.searchStart)}
            </Text>
          )}
          {(job.plays ?? []).length > 0 && (
            <Table fz="xs" verticalSpacing={2} highlightOnHover>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Play</Table.Th>
                  <Table.Th ta="right">Win %</Table.Th>
                  <Table.Th ta="right">Equity</Table.Th>
                  <Table.Th ta="right">Rollouts</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody onMouseLeave={() => setHover(null)}>
                {job.plays.map((p) => (
                  <Table.Tr key={p.move.siu} onMouseEnter={() => setHover(p)} bg={p.played ? "var(--mantine-color-blue-light)" : undefined}>
                    <Table.Td style={{ fontFamily: "monospace", whiteSpace: "nowrap" }}>
                      {p.move.move.trim()} {p.played && <Badge size="xs" variant="light">played</Badge>}
                    </Table.Td>
                    <Table.Td ta="right">{p.win.toFixed(1)}</Table.Td>
                    <Table.Td ta="right">{p.equity.toFixed(1)}</Table.Td>
                    <Table.Td ta="right">{count(p.iters)}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Stack>
      )}

      <Text size="xs" fw={700} c="dimmed" tt="uppercase" style={{ letterSpacing: 0.5 }}>
        Turns analyzed
      </Text>
      <ScrollArea style={{ flex: 1 }} type="auto">
        <Table fz="xs" verticalSpacing={2}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>#</Table.Th>
              <Table.Th>Played</Table.Th>
              <Table.Th>Best</Table.Th>
              <Table.Th ta="right">Cost</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {[...(job.turns ?? [])].reverse().map((t) => (
              <Table.Tr key={t.turn}>
                <Table.Td>{t.turn + 1}</Table.Td>
                <Table.Td style={{ fontFamily: "monospace", whiteSpace: "nowrap" }}>{game?.turns[t.turn]?.move.trim() ?? ""}</Table.Td>
                <Table.Td style={{ fontFamily: "monospace", whiteSpace: "nowrap" }}>{t.optimal ? "" : t.best.trim()}</Table.Td>
                <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
                  {t.optimal ? (
                    <Text size="xs" c="green">
                      best
                    </Text>
                  ) : (
                    <Group gap={4} justify="flex-end" wrap="nowrap">
                      <span>{t.spreadLoss > 0 ? `${t.spreadLoss} pts` : `${t.winLoss.toFixed(1)}%`}</span>
                      {t.mistake && (
                        <Badge size="xs" color={mistakeColors[t.mistake] ?? "gray"} variant="light">
                          {t.mistake}
                        </Badge>
                      )}
                    </Group>
                  )}
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </ScrollArea>
    </Stack>
  );
}
