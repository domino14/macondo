import { useEffect, useMemo, useState } from "react";
import {
  ActionIcon,
  Alert,
  Badge,
  Button,
  Checkbox,
  Group,
  Loader,
  Modal,
  Pagination,
  Paper,
  Popover,
  Progress,
  SegmentedControl,
  Select,
  Stack,
  Table,
  Tabs,
  Text,
  TextInput,
  Textarea,
  Tooltip,
} from "@mantine/core";
import { IconBooks, IconFilePlus, IconFolderPlus, IconPlayerPlayFilled, IconPlayerStopFilled, IconSearch, IconTrash } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import {
  BatchSettings,
  LibraryQuery,
  type BatchChoice,
  type BatchUpdate,
  type LibraryBatch,
  type LibraryGame,
  type LibraryPage,
  type PlayerHistory,
} from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { isPhone, isWeb, savesInBrowser } from "../phone";
import { SavedGames } from "./SavedGames";
import { guide } from "../guide/targets";
import { count, duration, useNow } from "./LiveAnalysis";
import { AnalysisSettingsButton } from "./AnalysisSettingsModal";
import { FindGames } from "./FindGames";
import { GamesReportView } from "./Report";
import { mod } from "../phone";

// The library: the games analyzed, kept in Macondo's analysis store (the
// shell's too); batches of games analyzed one after another; and each
// player's mistake index across their games.

const pageSize = 15;

// The header's button: the library, and a batch under way.
export function LibraryButton({ compact = false }: { compact?: boolean }) {
  const batch = useApp((s) => s.batch);
  const openLibrary = useApp((s) => s.openLibrary);
  const running = batch?.running;
  return (
    <Tooltip label={running ? `Analyzing the batch ${batch!.name}` : `Library (${mod}L)`}>
      {compact ? (
        <ActionIcon {...guide("library")} variant={running ? "light" : "default"} style={{ flexShrink: 0 }} onClick={() => openLibrary(true)} aria-label="Library">
          {running ? <Loader size={14} /> : <IconBooks size={18} />}
        </ActionIcon>
      ) : (
        <Button
          {...guide("library")}
          size="xs"
          variant={running ? "light" : "default"}
          style={{ flexShrink: 0 }}
          leftSection={running ? <Loader size={12} /> : <IconBooks size={16} />}
          onClick={() => openLibrary(true)}
        >
          {running ? `Batch: ${batch!.games.length + 1} of ${batch!.total}` : "Library"}
        </Button>
      )}
    </Tooltip>
  );
}

// shortName is a game's name in the library as a table shows it: a file's
// folder and name, a Woogles or cross-tables game's ID, a web address
// without its scheme.
export function shortName(name: string): string {
  if (name.startsWith("woog:")) return `Woogles ${name.slice(5)}`;
  if (name.startsWith("xt:")) return `cross-tables ${name.slice(3)}`;
  if (/^https?:\/\//.test(name)) return name.replace(/^https?:\/\//, "");
  const parts = name.split(/[\\/]/).filter(Boolean);
  // A browser's files are the ones picked, all in /uploads.
  return (isWeb ? parts.slice(-1) : parts.slice(-2)).join("/");
}

const when = (ms: number) => new Date(ms).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
const mi = (v: number) => v.toFixed(1);

export function LibraryModal() {
  const opened = useApp((s) => s.libraryOpen);
  const openLibrary = useApp((s) => s.openLibrary);
  const batch = useApp((s) => s.batch);
  // In a browser the games saved there come first.
  const [tab, setTab] = useState<string | null>(savesInBrowser ? "saved" : "games");
  const [q, setQ] = useState(new LibraryQuery({ batch: "", player: "", text: "", page: 0, size: pageSize }));
  const [lib, setLib] = useState<LibraryPage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fresh, setFresh] = useState(0);
  // A batch's game done is in the library.
  const done = batch?.games.length ?? 0;

  // Opened on a tab (the load box's "Browse all games"): that tab.
  const openTab = useApp((s) => s.libraryTab);
  useEffect(() => {
    if (opened && openTab) setTab(openTab);
  }, [opened, openTab]);
  useEffect(() => {
    if (!opened) return;
    GameService.Library(q)
      .then((l) => {
        setLib(l);
        setError(null);
      })
      .catch((e) => setError(String(e?.message ?? e)));
  }, [opened, q, fresh, done]);

  const show = (patch: Partial<LibraryQuery>, to = "games") => {
    setQ(new LibraryQuery({ ...q, page: 0, ...patch }));
    setTab(to);
  };

  return (
    <Modal opened={opened} onClose={() => openLibrary(false)} size={tab === "report" ? "90%" : 1000} title={<Text fw={600}>Library</Text>}>
      {error && (
        <Alert color="red" mb="sm" title="The library couldn't be read">
          {error}
        </Alert>
      )}
      <Tabs value={tab} onChange={setTab} keepMounted={false}>
        <Tabs.List mb="md">
          {savesInBrowser && <Tabs.Tab value="saved">Saved</Tabs.Tab>}
          <Tabs.Tab value="games">{savesInBrowser ? "Analyzed" : "Games"}{lib ? ` (${count(lib.all)})` : ""}</Tabs.Tab>
          <Tabs.Tab value="batches" rightSection={batch?.running ? <Loader size={10} /> : undefined}>
            Batches{lib && lib.batches.length ? ` (${lib.batches.length})` : ""}
          </Tabs.Tab>
          <Tabs.Tab value="report">Report</Tabs.Tab>
          <Tabs.Tab value="players">Players</Tabs.Tab>
          <Tabs.Tab value="find">Find games</Tabs.Tab>
        </Tabs.List>
        {savesInBrowser && (
          <Tabs.Panel value="saved">
            <SavedGames />
          </Tabs.Panel>
        )}
        <Tabs.Panel value="games">
          <Games lib={lib} q={q} setQ={setQ} onDeleted={() => setFresh((f) => f + 1)} onReport={() => setTab("report")} />
        </Tabs.Panel>
        <Tabs.Panel value="report">
          {lib ? <GamesReportView q={q} filters={<Filters lib={lib} q={q} setQ={setQ} />} fresh={fresh + done} /> : <Loader size="sm" />}
        </Tabs.Panel>
        <Tabs.Panel value="batches">
          <Batches lib={lib} onShow={(b, to) => show({ batch: b, player: "", text: "" }, to)} onDeleted={() => setFresh((f) => f + 1)} />
        </Tabs.Panel>
        <Tabs.Panel value="players">
          <Players lib={lib} />
        </Tabs.Panel>
        <Tabs.Panel value="find">
          <FindGames
            onAnalyze={(sources) => {
              useApp.getState().setBatchDraft(sources);
              setTab("batches");
            }}
          />
        </Tabs.Panel>
      </Tabs>
    </Modal>
  );
}

// The games analyzed, a page at a time, by batch, player or text.
function Games({ lib, q, setQ, onDeleted, onReport }: { lib: LibraryPage | null; q: LibraryQuery; setQ: (q: LibraryQuery) => void; onDeleted: () => void; onReport: () => void }) {
  const openLibraryGame = useApp((s) => s.openLibraryGame);
  if (!lib) return <Loader size="sm" />;
  if (lib.all === 0) {
    return (
      <Text size="sm" c="dimmed">
        No games analyzed yet. A game loaded from a file, Woogles, cross-tables or a web address, analyzed with “Analyze
        game”, is kept here; so are the games of a batch.
      </Text>
    );
  }
  return (
    <Stack gap="sm">
      <Group gap="xs" wrap={isPhone ? "wrap" : "nowrap"} align="flex-start">
        <div style={{ flex: 1, minWidth: isPhone ? "100%" : undefined }}>
          <Filters lib={lib} q={q} setQ={setQ} />
        </div>
        {lib.total > 0 && (
          <Tooltip label="These games' turns on one page, one game after another, and each player's totals over them">
            <Button size="xs" variant="light" onClick={onReport}>
              Report on {lib.total === 1 ? "this game" : `these ${count(lib.total)} games`}
            </Button>
          </Tooltip>
        )}
      </Group>
      {lib.total === 0 ? (
        <Text size="sm" c="dimmed">
          No games found.
        </Text>
      ) : (
        // A phone scrolls the table sideways, to its Open and Delete.
        <Table.ScrollContainer minWidth={isPhone ? 640 : 0}>
        <Table fz="sm" verticalSpacing={4} highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Analyzed</Table.Th>
              <Table.Th>Game</Table.Th>
              <Table.Th>
                <Tooltip label="Each player's mistake index: 0.2 a small mistake, 0.5 a medium one, 1 a large. Lower is better.">
                  <span>Players (mistake index)</span>
                </Tooltip>
              </Table.Th>
              <Table.Th>Lexicon</Table.Th>
              <Table.Th>Batch</Table.Th>
              <Table.Th />
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {lib.games.map((g) => (
              <Table.Tr key={g.name}>
                <Table.Td style={{ whiteSpace: "nowrap" }}>{when(g.when)}</Table.Td>
                <Table.Td maw={260}>
                  <Tooltip label={g.name} openDelay={400}>
                    <Text size="sm" truncate ff="monospace">
                      {shortName(g.name)}
                    </Text>
                  </Tooltip>
                  {g.old && (
                    <Tooltip label="Analyzed by an earlier Macondo, whose report says less: analyze it again for the latest">
                      <Badge size="xs" variant="light" color="gray">
                        older analysis
                      </Badge>
                    </Tooltip>
                  )}
                </Table.Td>
                <Table.Td>
                  <GamePlayers g={g} />
                </Table.Td>
                <Table.Td>{g.lexicon}</Table.Td>
                <Table.Td>
                  {g.batch && (
                    <Text size="sm" c="blue" style={{ cursor: "pointer" }} onClick={() => setQ(new LibraryQuery({ ...q, page: 0, batch: g.batch }))} truncate maw={140}>
                      {g.batch}
                    </Text>
                  )}
                </Table.Td>
                <Table.Td>
                  <Group gap={4} wrap="nowrap" justify="flex-end">
                    <Button size="compact-xs" variant="light" onClick={() => openLibraryGame(g.name)}>
                      Open
                    </Button>
                    <Delete name={g.name} onDeleted={onDeleted} />
                  </Group>
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
        </Table.ScrollContainer>
      )}
      {lib.pages > 1 && (
        <Group justify="space-between">
          <Text size="xs" c="dimmed">
            {count(lib.total)} games
          </Text>
          <Pagination size="sm" total={lib.pages} value={lib.page + 1} onChange={(p) => setQ(new LibraryQuery({ ...q, page: p - 1 }))} />
        </Group>
      )}
    </Stack>
  );
}

// The library's filters: some text, a batch, a player.
function Filters({ lib, q, setQ }: { lib: LibraryPage; q: LibraryQuery; setQ: (q: LibraryQuery) => void }) {
  const set = (patch: Partial<LibraryQuery>) => setQ(new LibraryQuery({ ...q, page: 0, ...patch }));
  return (
    <Group gap="xs" wrap={isPhone ? "wrap" : "nowrap"}>
      <TextInput
        size="xs"
        placeholder={isWeb ? "Search players, games, IDs" : "Search players, files, IDs"}
        leftSection={<IconSearch size={14} />}
        value={q.text}
        onChange={(e) => set({ text: e.currentTarget.value })}
        style={{ flex: isPhone ? "1 1 100%" : 1 }}
      />
      <Select
        size="xs"
        placeholder="Any batch"
        data={lib.batches.map((b) => b.name)}
        value={q.batch || null}
        onChange={(v) => set({ batch: v ?? "" })}
        clearable
        searchable
        w={isPhone ? "calc(50% - 4px)" : 200}
      />
      <Select
        size="xs"
        placeholder="Any player"
        data={lib.players.map((p) => ({ value: p.name, label: `${p.name} (${p.games})` }))}
        value={q.player || null}
        onChange={(v) => set({ player: v ?? "" })}
        clearable
        searchable
        w={isPhone ? "calc(50% - 4px)" : 200}
      />
    </Group>
  );
}

function GamePlayers({ g }: { g: LibraryGame }) {
  return (
    <Stack gap={0}>
      {g.players.map((p, i) => (
        <Text key={i} size="sm" style={{ whiteSpace: "nowrap" }}>
          {p.name}{" "}
          <Text span size="xs" c="dimmed">
            {p.turns > 0 ? mi(p.mistakeIndex) : "not analyzed"}
          </Text>
        </Text>
      ))}
    </Stack>
  );
}

// Deleting a game's analysis, once confirmed.
function Delete({ name, onDeleted }: { name: string; onDeleted: () => void }) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  return (
    <Popover opened={open} onChange={setOpen} position="left" withArrow>
      <Popover.Target>
        <ActionIcon size="sm" variant="subtle" color="gray" onClick={() => setOpen((o) => !o)} aria-label="Delete the analysis">
          <IconTrash size={14} />
        </ActionIcon>
      </Popover.Target>
      <Popover.Dropdown>
        <Stack gap="xs" maw={260}>
          <Text size="sm">{isWeb ? "Delete this analysis, and the copy of the game kept with it?" : "Delete this analysis? The game's file isn't touched."}</Text>
          {error && (
            <Text size="xs" c="red">
              {error}
            </Text>
          )}
          <Group gap="xs" justify="flex-end">
            <Button size="compact-xs" variant="default" onClick={() => setOpen(false)}>
              Keep
            </Button>
            <Button
              size="compact-xs"
              color="red"
              onClick={() =>
                GameService.DeleteAnalysis(name)
                  .then(() => {
                    setOpen(false);
                    onDeleted();
                  })
                  .catch((e) => setError(String(e?.message ?? e)))
              }
            >
              Delete
            </Button>
          </Group>
        </Stack>
      </Popover.Dropdown>
    </Popover>
  );
}

// Batches: a new one, the one under way or the last, and those in the
// library.
function Batches({ lib, onShow, onDeleted }: { lib: LibraryPage | null; onShow: (batch: string, to?: string) => void; onDeleted: () => void }) {
  const batch = useApp((s) => s.batch);
  const draft = useApp((s) => s.batchDraft);
  const [creating, setCreating] = useState(false);
  // Games sent from Find games: the new batch's form stays open after it
  // takes them (and clears the draft).
  useEffect(() => {
    if (draft) setCreating(true);
  }, [draft]);
  return (
    <Stack gap="md">
      {batch?.running ? (
        <Running b={batch} />
      ) : creating || draft || !lib?.batches.length ? (
        <NewBatch onCancel={lib?.batches.length ? () => setCreating(false) : undefined} onStarted={() => setCreating(false)} />
      ) : (
        <Group justify="space-between">
          {batch ? <Finished b={batch} onShow={onShow} /> : <span />}
          <Button size="xs" leftSection={<IconPlayerPlayFilled size={14} />} onClick={() => setCreating(true)}>
            New batch
          </Button>
        </Group>
      )}
      {lib && lib.batches.length > 0 && (
        <Table fz="sm" verticalSpacing={4} highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Batch</Table.Th>
              <Table.Th ta="right">Games</Table.Th>
              <Table.Th>Last analyzed</Table.Th>
              <Table.Th>Players (games, average mistake index, rating)</Table.Th>
              <Table.Th />
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {lib.batches.map((b) => (
              <Table.Tr key={b.name} onClick={() => onShow(b.name)} style={{ cursor: "pointer" }}>
                <Table.Td fw={500}>{b.name}</Table.Td>
                <Table.Td ta="right">{b.games}</Table.Td>
                <Table.Td style={{ whiteSpace: "nowrap" }}>{when(b.when)}</Table.Td>
                <Table.Td>
                  {/* Those of more than one game, or the first few. */}
                  {(b.players.filter((p) => p.games > 1).length ? b.players.filter((p) => p.games > 1) : b.players.slice(0, 2)).slice(0, 4).map((p) => (
                    <Text key={p.name} size="sm" style={{ whiteSpace: "nowrap" }}>
                      {p.name}{" "}
                      <Text span size="xs" c="dimmed">
                        {p.games} game{p.games === 1 ? "" : "s"} · {mi(p.mistakeIndex)} · {Math.round(p.rating)}
                      </Text>
                    </Text>
                  ))}
                </Table.Td>
                <Table.Td onClick={(e) => e.stopPropagation()}>
                  <Group gap={4} wrap="nowrap" justify="flex-end">
                    <Tooltip label="The batch's games' turns on one page, and each player's totals">
                      <Button size="compact-xs" variant="light" onClick={() => onShow(b.name, "report")}>
                        Report
                      </Button>
                    </Tooltip>
                    <DeleteBatch b={b} running={!!batch?.running && batch.name === b.name} onDeleted={onDeleted} />
                  </Group>
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      )}
    </Stack>
  );
}

// Deleting a batch, once confirmed: its games' analyses too, or only the
// batch, its games staying in the library in no batch.
function DeleteBatch({ b, running, onDeleted }: { b: LibraryBatch; running: boolean; onDeleted: () => void }) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const del = (analyses: boolean) =>
    GameService.DeleteBatch(b.name, analyses)
      .then(() => {
        setOpen(false);
        onDeleted();
      })
      .catch((e) => setError(String(e?.message ?? e)));
  const games = `${b.games} game${b.games === 1 ? "" : "s"}`;
  return (
    <Popover opened={open} onChange={setOpen} position="left" withArrow>
      <Popover.Target>
        <Tooltip label={running ? "Stop the batch to delete it" : "Delete the batch"}>
          <ActionIcon size="sm" variant="subtle" color="gray" onClick={() => setOpen((o) => !o)} disabled={running} aria-label="Delete the batch">
            <IconTrash size={14} />
          </ActionIcon>
        </Tooltip>
      </Popover.Target>
      <Popover.Dropdown>
        <Stack gap="xs" maw={300}>
          <Text size="sm">
            Delete the batch {b.name}? Its {games}' analyses can go with it, or stay in the library in no batch.{isWeb ? "" : " The games' files aren't touched."}
          </Text>
          {error && (
            <Text size="xs" c="red">
              {error}
            </Text>
          )}
          <Group gap="xs" justify="flex-end">
            <Button size="compact-xs" variant="default" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button size="compact-xs" variant="default" onClick={() => del(false)}>
              Keep the games
            </Button>
            <Button size="compact-xs" color="red" onClick={() => del(true)}>
              Delete with its {games}
            </Button>
          </Group>
        </Stack>
      </Popover.Dropdown>
    </Popover>
  );
}

const defaultBatchName = () => `batch-${new Date().toISOString().slice(0, 10)}`;

// The player of a game a batch analyzes the moves of: by their name, its
// case aside (-1: neither is).
function playerIn(c: BatchChoice, name: string): number {
  const n = name.trim().toLowerCase();
  return c.players.findIndex((p) => p.trim().toLowerCase() === n);
}

// A game whose other player's moves all have their whole rack recorded:
// both players' moves are analyzed, unless unticked.
function bothByDefault(c: BatchChoice, name: string): boolean {
  const me = playerIn(c, name);
  if (c.error || me < 0) return false;
  const other = 1 - me;
  return c.moves[other] > 0 && c.whole[other] === c.moves[other];
}

// The lexicon a listed game is read as: its record's, the one chosen for
// it, or the batch's.
function lexiconOf(c: BatchChoice, lexica: Record<string, string>): string {
  return c.named ? c.lexicon : lexica[c.source] || c.lexicon;
}

// The games of a batch listed: the lexicon each is read as (its record's,
// or, where it names none, the batch's or one chosen for it, of those its
// tiles fit); and, when one player's moves are analyzed (player), whose
// moves game by game, the player's or both players'. A game whose other
// player's racks are all recorded starts with both ticked.
function BatchGameList({
  list,
  player,
  both,
  setBoth,
  lexica,
  setLexica,
}: {
  list: BatchChoice[];
  player: string;
  both: Set<string>;
  setBoth: (b: Set<string>) => void;
  lexica: Record<string, string>;
  setLexica: (l: Record<string, string>) => void;
}) {
  const one = player.trim() !== "";
  const able = list.filter((c) => !c.error && playerIn(c, player) >= 0);
  const ticked = able.filter((c) => both.has(c.source)).length;
  const tick = (src: string, on: boolean) => {
    const next = new Set(both);
    if (on) next.add(src);
    else next.delete(src);
    setBoth(next);
  };
  return (
    <Paper withBorder p={0} mah={320} style={{ overflow: "auto" }}>
      <Table fz="xs" verticalSpacing={2} stickyHeader>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Game</Table.Th>
            <Table.Th>Players</Table.Th>
            <Table.Th>
              <Tooltip label="The lexicon its record names, or, where it names none, the one it's read as">
                <span>Lexicon</span>
              </Tooltip>
            </Table.Th>
            {one && (
              <Table.Th>
                <Tooltip label="The other player's moves whose whole rack the game records: only those can be analyzed">
                  <span>Opponent's racks</span>
                </Tooltip>
              </Table.Th>
            )}
            {one && (
            <Table.Th>
              <Checkbox
                size="xs"
                label="Both players"
                checked={able.length > 0 && ticked === able.length}
                indeterminate={ticked > 0 && ticked < able.length}
                disabled={!able.length}
                onChange={(e) => setBoth(new Set(e.currentTarget.checked ? able.map((c) => c.source) : []))}
              />
            </Table.Th>
            )}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {list.map((c) => {
            const me = playerIn(c, player);
            const other = 1 - me;
            return (
              <Table.Tr key={c.source}>
                <Table.Td maw={260}>
                  <Text size="xs" truncate title={c.source}>
                    {c.name || c.source}
                  </Text>
                </Table.Td>
                {c.error ? (
                  <Table.Td colSpan={one ? 4 : 2}>
                    <Stack gap={2}>
                      <Text size="xs" c="red">
                        {c.error}
                      </Text>
                      {!c.named && (c.lexica ?? []).length > 0 && (
                        <Group gap={4}>
                          <Text size="xs">Its tiles fit</Text>
                          <LexiconPick c={c} lexica={lexica} setLexica={setLexica} />
                          <Text size="xs" c="dimmed">
                            {lexica[c.source] ? "it's read as that when the batch starts" : "pick one to read it as"}
                          </Text>
                        </Group>
                      )}
                    </Stack>
                  </Table.Td>
                ) : (
                  <>
                    <Table.Td>
                      {c.players.map((p, i) => (
                        <Text key={i} span size="xs" fw={i === me ? 700 : undefined}>
                          {i > 0 && " vs "}
                          {p}
                        </Text>
                      ))}
                    </Table.Td>
                    <Table.Td>
                      {c.named ? (
                        <Tooltip label="Named by its record">
                          <Text size="xs">{c.lexicon}</Text>
                        </Tooltip>
                      ) : (
                        <LexiconPick c={c} lexica={lexica} setLexica={setLexica} />
                      )}
                    </Table.Td>
                    {one && (
                    <Table.Td>
                      {me < 0 ? (
                        <Text size="xs" c="orange">
                          No player named {player.trim()}
                        </Text>
                      ) : (
                        <Text size="xs" c={c.whole[other] === c.moves[other] ? undefined : "dimmed"}>
                          {c.whole[other] === c.moves[other] ? "all" : c.whole[other] === 0 ? "none" : `${c.whole[other]} of ${c.moves[other]}`}
                        </Text>
                      )}
                    </Table.Td>
                    )}
                    {one && (
                    <Table.Td>
                      <Checkbox size="xs" checked={both.has(c.source)} disabled={me < 0} onChange={(e) => tick(c.source, e.currentTarget.checked)} aria-label="Both players' moves" />
                    </Table.Td>
                    )}
                  </>
                )}
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
    </Paper>
  );
}

// The lexicon a game whose record names none is read as: of those its
// tiles fit, the batch's or one chosen for it.
function LexiconPick({ c, lexica, setLexica }: { c: BatchChoice; lexica: Record<string, string>; setLexica: (l: Record<string, string>) => void }) {
  const value = lexiconOf(c, lexica) || null;
  const data = [...new Set([...(value ? [value] : []), ...(c.lexica ?? [])])];
  return (
    <Tooltip label="Its record doesn't name its lexicon: the one it's read as, of those its tiles fit">
      <Select
        size="xs"
        w={110}
        data={data}
        value={value}
        placeholder="Lexicon"
        onChange={(v) => v && setLexica({ ...lexica, [c.source]: v })}
        allowDeselect={false}
        comboboxProps={{ withinPortal: false }}
        styles={{ input: { fontStyle: "italic" } }}
        aria-label="Lexicon to read it as"
      />
    </Tooltip>
  );
}

// A new batch: its name, its games, whose moves, on how many threads.
function NewBatch({ onCancel, onStarted }: { onCancel?: () => void; onStarted: () => void }) {
  const st = useApp((s) => s.batchSettings);
  const { setBatchSettings, startBatch } = useApp.getState();
  const [name, setName] = useState(defaultBatchName);
  // The games picked in Find games, if it was opened from there.
  const [text, setText] = useState(() => {
    const draft = useApp.getState().batchDraft;
    return draft?.length ? draft.join("\n") + "\n" : "";
  });
  useEffect(() => {
    if (useApp.getState().batchDraft) useApp.getState().setBatchDraft(null);
  }, []);
  const [error, setError] = useState<string | null>(null);
  const [only, setOnly] = useState(st.player !== "");
  const sources = text.split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  // The games listed, for choosing whose moves game by game; gone when
  // the games change.
  const [list, setList] = useState<BatchChoice[] | null>(null);
  const [listing, setListing] = useState(false);
  const [both, setBoth] = useState<Set<string>>(new Set());
  // The lexicon games whose record names none are read as ("" the app's
  // default), and those chosen for some of them.
  const [lexicon, setLexicon] = useState("");
  const [lexica, setLexica] = useState<Record<string, string>>({});
  const [allLexica, setAllLexica] = useState<string[]>([]);
  useEffect(() => {
    GameService.Lexica()
      .then((l) => setAllLexica(l ?? []))
      .catch(() => {});
  }, []);
  const sourcesKey = sources.join("\n");
  useEffect(() => setList(null), [sourcesKey]);
  // Another player named: the games ticked by default again.
  useEffect(() => {
    if (list) setBoth(new Set(list.filter((c) => bothByDefault(c, st.player)).map((c) => c.source)));
  }, [st.player]);
  const listGames = (lex = lexicon) => {
    setListing(true);
    setError(null);
    GameService.BatchGames(sources, lex)
      .then((l) => {
        setList(l ?? []);
        setBoth(new Set((l ?? []).filter((c) => bothByDefault(c, st.player)).map((c) => c.source)));
        // A game whose tiles don't fit the batch's lexicon, but fit
        // others: read as the likeliest of them.
        const fits: Record<string, string> = {};
        for (const c of l ?? []) if (c.error && !c.named && c.pick) fits[c.source] = c.pick;
        setLexica(fits);
      })
      .catch((e) => setError(String(e?.message ?? e)))
      .finally(() => setListing(false));
  };
  const add = (more: string[]) => setText((t) => [...t.split("\n").filter((l) => l.trim()), ...more].join("\n") + "\n");
  const pick = (p: Promise<unknown>) => p.catch((e) => setError(String(e?.message ?? e)));
  const update = (patch: Partial<BatchSettings>) => setBatchSettings(new BatchSettings({ ...st, ...patch }));
  return (
    <Paper withBorder p="md">
      <Stack gap="sm">
        <Text size="sm">
          A batch analyzes games one after another, as “Analyze game” does, and keeps each in the library under the
          batch's name. Nothing else can be searched while it runs.
        </Text>
        <TextInput label="Name" value={name} onChange={(e) => setName(e.currentTarget.value)} w={320} />
        <Textarea
          label="Games"
          description={
            isWeb
              ? "One per line: woog:<id> or a Woogles game's or annotated game's address, xt:<id> for cross-tables, or a GCG's web address; GCG files are added with Add files."
              : "One per line: a GCG file or a folder of them, woog:<id> or a Woogles game's or annotated game's address, xt:<id> for cross-tables, or a GCG's web address."
          }
          placeholder={isWeb ? "woog:XjCWPC5V\nxt:52127" : "~/games/club\nwoog:XjCWPC5V\nxt:52127"}
          autosize
          minRows={4}
          maxRows={10}
          value={text}
          onChange={(e) => setText(e.currentTarget.value)}
          styles={{ input: { fontFamily: "monospace", fontSize: 12 } }}
        />
        <Group gap="xs">
          <Button size="compact-xs" variant="default" leftSection={<IconFilePlus size={14} />} onClick={() => pick(GameService.OpenGames().then((f) => f?.length && add(f)))}>
            Add files
          </Button>
          {/* A browser picks files, not folders. */}
          {!isWeb && (
            <Button
              size="compact-xs"
              variant="default"
              leftSection={<IconFolderPlus size={14} />}
              onClick={() => pick(GameService.OpenFolder("Add a folder of games").then((d) => d && add([d])))}
            >
              Add a folder
            </Button>
          )}
          <Text size="xs" c="dimmed">
            {sources.length ? `${sources.length} line${sources.length === 1 ? "" : "s"}${isWeb ? "" : " (a folder counts its games when the batch starts)"}` : ""}
          </Text>
        </Group>
        <Group align="flex-end" gap="md">
          <Stack gap={4}>
            <Text size="sm" fw={500}>
              Whose moves
            </Text>
            <SegmentedControl
              size="xs"
              value={only ? "one" : "both"}
              onChange={(v) => {
                setOnly(v === "one");
                if (v === "both") update({ player: "" });
              }}
              data={[
                { label: "Both players'", value: "both" },
                { label: "One player's", value: "one" },
              ]}
            />
          </Stack>
          {only && <TextInput size="xs" placeholder="Their name in the games" value={st.player} onChange={(e) => update({ player: e.currentTarget.value })} w={200} />}
          <Select
            size="xs"
            w={150}
            label="Lexicon"
            description="For games that don't name one"
            data={allLexica}
            value={lexicon || allLexica[0] || null}
            onChange={(v) => {
              if (!v) return;
              const lex = v === allLexica[0] ? "" : v;
              setLexicon(lex);
              if (list) listGames(lex);
            }}
            allowDeselect={false}
            searchable
            comboboxProps={{ withinPortal: false }}
          />
          <Tooltip label={only ? "Read the games: the lexicon each is read as, and those whose both players' moves are analyzed" : "Read the games: the lexicon each is read as"}>
            <Button size="xs" variant="default" onClick={() => listGames()} loading={listing} disabled={!sources.length || (only && !st.player.trim())}>
              {list ? "List them again" : "List the games"}
            </Button>
          </Tooltip>
          <AnalysisSettingsButton />
        </Group>
        {list && (
          <Stack gap={4}>
            <Text size="xs" c="dimmed">
              {only
                ? `${st.player.trim()}'s moves are analyzed in each game; tick a game for both players'. A move is analyzed only where the game records the whole rack it was made from: a game from a scoresheet often has only the tiles played. `
                : ""}
              A game whose record doesn't name its lexicon is read as the one in italics, of those its tiles fit: change it where it was played in another.
            </Text>
            <BatchGameList list={list} player={only ? st.player : ""} both={both} setBoth={setBoth} lexica={lexica} setLexica={setLexica} />
          </Stack>
        )}
        <Checkbox
          size="xs"
          label="Analyze again the games already in the library (otherwise their saved analyses are reused, and the games join this batch)"
          checked={st.again}
          onChange={(e) => update({ again: e.currentTarget.checked })}
        />
        {error && (
          <Text size="sm" c="red">
            {error}
          </Text>
        )}
        <Group justify="flex-end" gap="xs">
          {onCancel && (
            <Button variant="default" size="xs" onClick={onCancel}>
              Cancel
            </Button>
          )}
          <Button
            size="xs"
            leftSection={<IconPlayerPlayFilled size={14} />}
            disabled={!sources.length || !name.trim() || (only && !st.player.trim())}
            onClick={async () => {
              const err = await startBatch(name.trim(), sources, only && list ? [...both] : [], lexicon, list ? lexica : {});
              setError(err);
              if (!err) {
                setText("");
                setName(defaultBatchName());
                onStarted();
              }
            }}
          >
            Analyze {sources.length ? "the batch" : ""}
          </Button>
        </Group>
      </Stack>
    </Paper>
  );
}

// A batch under way.
function Running({ b }: { b: BatchUpdate }) {
  const now = useNow();
  const stopBatch = useApp((s) => s.stopBatch);
  const n = b.games.length;
  return (
    <Paper withBorder p="md">
      <Stack gap="xs">
        <Group justify="space-between">
          <Text fw={600}>
            {b.name}: game {n + 1} of {b.total}
          </Text>
          <Group gap="xs">
            <Text size="xs" c="dimmed">
              {duration(now - b.started)}
            </Text>
            <Button size="compact-xs" color="red" variant="light" leftSection={<IconPlayerStopFilled size={12} />} onClick={stopBatch}>
              Stop
            </Button>
          </Group>
        </Group>
        <Progress value={(100 * (n + (b.turns ? b.done / b.turns : 0))) / Math.max(1, b.total)} size="sm" />
        <Text size="xs" c="dimmed" truncate>
          {b.current ? shortName(b.current) : ""}
          {b.turns ? ` · turn ${b.done} of ${b.turns} analyzed` : " · loading"}
        </Text>
        <BatchGames b={b} />
        <Text size="xs" c="dimmed">
          Stopped, the games done stay in the library; the one under way isn't kept.
        </Text>
      </Stack>
    </Paper>
  );
}

// The last batch, done.
function Finished({ b, onShow }: { b: BatchUpdate; onShow: (batch: string, to?: string) => void }) {
  const analyzed = b.games.filter((g) => g.outcome !== "failed").length;
  return (
    <Stack gap={4} style={{ flex: 1 }}>
      <Text size="sm">
        <Text span fw={600}>
          {b.name}
        </Text>{" "}
        {b.stopped ? "stopped" : "done"}: {analyzed} of {b.total} game{b.total === 1 ? "" : "s"} in {duration(b.ms)}.{" "}
        {analyzed > 0 && (
          <Text span c="blue" style={{ cursor: "pointer" }} onClick={() => onShow(b.name)}>
            Show them
          </Text>
        )}
        {analyzed > 0 && (
          <>
            {" · "}
            <Text span c="blue" style={{ cursor: "pointer" }} onClick={() => onShow(b.name, "report")}>
              Report
            </Text>
          </>
        )}
      </Text>
      <BatchGames b={b} failedOnly />
    </Stack>
  );
}

const outcomeColors: Record<string, string> = { analyzed: "green", kept: "blue", failed: "red" };

// A batch's games done (or only those that failed).
function BatchGames({ b, failedOnly }: { b: BatchUpdate; failedOnly?: boolean }) {
  const games = failedOnly ? b.games.filter((g) => g.outcome === "failed") : [...b.games].reverse();
  if (!games.length) return null;
  return (
    <Stack gap={2} mah={160} style={{ overflowY: "auto" }}>
      {games.map((g, i) => (
        <Group key={i} gap={6} wrap="nowrap">
          <Badge size="xs" variant="light" color={outcomeColors[g.outcome] ?? "gray"} w={64}>
            {g.outcome === "kept" ? "in library" : g.outcome}
          </Badge>
          <Text size="xs" ff="monospace" truncate maw={300}>
            {shortName(g.source)}
          </Text>
          <Text size="xs" c={g.error ? "red" : "dimmed"} truncate>
            {g.error || g.players}
            {g.outcome === "analyzed" ? ` · ${duration(g.ms)}` : ""}
          </Text>
        </Group>
      ))}
    </Stack>
  );
}

// A player's mistake index across their games.
function Players({ lib }: { lib: LibraryPage | null }) {
  const [name, setName] = useState<string | null>(null);
  const [h, setH] = useState<PlayerHistory | null>(null);
  const openLibraryGame = useApp((s) => s.openLibraryGame);
  const choice = name ?? lib?.players[0]?.name ?? null;
  useEffect(() => {
    if (!choice) return;
    GameService.PlayerHistory(choice).then(setH);
  }, [choice, lib]);
  if (!lib) return <Loader size="sm" />;
  if (!lib.players.length) {
    return (
      <Text size="sm" c="dimmed">
        No players yet: the library has no games analyzed.
      </Text>
    );
  }
  const games = h && h.name.toLowerCase() === choice?.toLowerCase() ? h.games : [];
  const recent = games.slice(-10);
  const recentMI = recent.reduce((a, g) => a + g.mistakeIndex, 0) / Math.max(1, recent.length);
  return (
    <Stack gap="md">
      <Select
        size="xs"
        w={260}
        searchable
        data={lib.players.map((p) => ({ value: p.name, label: `${p.name} (${p.games} game${p.games === 1 ? "" : "s"})` }))}
        value={choice}
        onChange={setName}
        allowDeselect={false}
      />
      {h && games.length > 0 && (
        <>
          <Group gap="xl">
            <Stat value={String(games.length)} label={`game${games.length === 1 ? "" : "s"} analyzed`} />
            <Stat value={mi(h.mistakeIndex)} label="average mistake index" />
            <Stat value={String(Math.round(h.rating))} label="the rating it suggests" />
            {games.length > 10 && <Stat value={mi(recentMI)} label="over the last 10 games" />}
          </Group>
          <MistakeChart games={games} onOpen={openLibraryGame} />
        </>
      )}
    </Stack>
  );
}

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <Stack gap={0}>
      <Text size="xl" fw={700}>
        {value}
      </Text>
      <Text size="xs" c="dimmed">
        {label}
      </Text>
    </Stack>
  );
}

const chartW = 900;
const chartH = 220;
const pad = { l: 34, r: 12, t: 12, b: 24 };
const window5 = 5;

// A player's mistake index game by game, in the order analyzed, and its
// average over the last five; a game clicked opens it.
function MistakeChart({ games, onOpen }: { games: PlayerHistory["games"]; onOpen: (name: string) => void }) {
  const [hover, setHover] = useState<number | null>(null);
  const top = Math.max(4, Math.ceil(Math.max(...games.map((g) => g.mistakeIndex))));
  const n = games.length;
  const x = (i: number) => (n === 1 ? (pad.l + chartW - pad.r) / 2 : pad.l + ((chartW - pad.l - pad.r) * i) / (n - 1));
  const y = (v: number) => pad.t + ((chartH - pad.t - pad.b) * (top - v)) / top;
  const avg = useMemo(
    () =>
      games.map((_, i) => {
        const w = games.slice(Math.max(0, i - window5 + 1), i + 1);
        return w.reduce((a, g) => a + g.mistakeIndex, 0) / w.length;
      }),
    [games],
  );
  const path = avg.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const ticks = Array.from({ length: top + 1 }, (_, i) => i).filter((v) => top <= 6 || v % 2 === 0);
  const g = hover !== null ? games[hover] : null;
  const hitW = Math.max(6, Math.min(24, (chartW - pad.l - pad.r) / Math.max(1, n)));
  return (
    <Stack gap={4}>
      <Group gap="md">
        <Text size="xs" c="dimmed">
          Mistake index each game, in the order analyzed (lower is better)
        </Text>
        <Group gap={4}>
          <svg width={10} height={10}>
            <circle cx={5} cy={5} r={3.5} fill="var(--mantine-color-blue-5)" />
          </svg>
          <Text size="xs" c="dimmed">
            a game
          </Text>
        </Group>
        {n >= 3 && (
          <Group gap={4}>
            <svg width={16} height={10}>
              <line x1={0} x2={16} y1={5} y2={5} stroke="var(--mantine-color-orange-6)" strokeWidth={2} />
            </svg>
            <Text size="xs" c="dimmed">
              average of the last {window5}
            </Text>
          </Group>
        )}
      </Group>
      <div style={{ position: "relative" }}>
        <svg width="100%" viewBox={`0 0 ${chartW} ${chartH}`} style={{ display: "block" }} onMouseLeave={() => setHover(null)}>
          {ticks.map((v) => (
            <g key={v}>
              <line x1={pad.l} x2={chartW - pad.r} y1={y(v)} y2={y(v)} stroke="var(--mantine-color-default-border)" strokeWidth={1} />
              <text x={pad.l - 6} y={y(v) + 3} textAnchor="end" fontSize={10} fill="var(--mantine-color-dimmed)">
                {v}
              </text>
            </g>
          ))}
          {[0, n - 1].filter((i, k, a) => a.indexOf(i) === k).map((i) => (
            <text key={i} x={x(i)} y={chartH - 6} textAnchor={i === 0 && n > 1 ? "start" : "end"} fontSize={10} fill="var(--mantine-color-dimmed)">
              {when(games[i].when)}
            </text>
          ))}
          {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={chartH - pad.b} stroke="var(--mantine-color-default-border)" strokeWidth={1} />}
          {n >= 3 && <path d={path} fill="none" stroke="var(--mantine-color-orange-6)" strokeWidth={2} strokeLinejoin="round" />}
          {games.map((gm, i) => (
            <circle key={i} cx={x(i)} cy={y(gm.mistakeIndex)} r={hover === i ? 5 : 3.5} fill="var(--mantine-color-blue-5)" stroke="var(--mantine-color-body)" strokeWidth={2} />
          ))}
          {games.map((gm, i) => (
            <rect
              key={`h${i}`}
              x={x(i) - hitW / 2}
              y={pad.t}
              width={hitW}
              height={chartH - pad.t - pad.b}
              fill="transparent"
              style={{ cursor: "pointer" }}
              onMouseEnter={() => setHover(i)}
              onClick={() => onOpen(gm.name)}
            />
          ))}
        </svg>
        {g && hover !== null && (
          <Paper
            withBorder
            shadow="sm"
            px={8}
            py={4}
            style={{
              position: "absolute",
              top: 0,
              left: `${(x(hover) / chartW) * 100}%`,
              transform: `translateX(${x(hover) > chartW / 2 ? "-105%" : "5%"})`,
              pointerEvents: "none",
            }}
          >
            <Text size="xs">
              {when(g.when)}
              {g.opponent ? ` · against ${g.opponent}` : ""}
            </Text>
            <Text size="xs" c="dimmed">
              Mistake index {mi(g.mistakeIndex)} over {g.turns} turns · rating {Math.round(g.rating)}
            </Text>
            <Text size="xs" c="dimmed">
              Average of the last {Math.min(window5, hover + 1)}: {mi(avg[hover])} · click to open
            </Text>
          </Paper>
        )}
      </div>
    </Stack>
  );
}
