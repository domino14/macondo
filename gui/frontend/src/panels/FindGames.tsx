import { useEffect, useState } from "react";
import {
  Autocomplete,
  Badge,
  Button,
  Checkbox,
  Group,
  Loader,
  Modal,
  Pagination,
  Paper,
  ScrollArea,
  SegmentedControl,
  Select,
  Stack,
  Table,
  Text,
  TextInput,
  Tooltip,
} from "@mantine/core";
import { IconBrandYoutube, IconChevronLeft, IconChevronRight, IconSearch } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { FindQuery, type FoundPage } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { Collection, Found } from "../../bindings/github.com/domino14/macondo/gamesource/models";
import { useApp } from "../store";

// Finding games on cross-tables and Woogles: annotated games on
// cross-tables, by up to two players, words played and lexicon; on Woogles, the annotated games
// made lately, those of an annotator, a player's games, a user's
// collections. Games picked, page after page and list after list, are
// analyzed as a batch; one can be opened.

// The lexicons cross-tables' list can be filtered by.
const crossTablesLexica = ["NWL23", "CSW24", "WOW24", "CSW21", "NWL20", "CSW19", "NWL18", "CSW15", "CSW12", "CSW07", "TWL15", "TWL06", "TWL98", "THTWL85"];

type Site = "xt" | "woogles";
type Kind = "recent" | "annotator" | "played" | "collections";

const date = (ms: number) => (ms ? new Date(ms).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "");

// A Woogles username, completed from Woogles' users as it's typed.
function UserInput({ value, onChange, onEnter }: { value: string; onChange: (v: string) => void; onEnter: () => void }) {
  const [users, setUsers] = useState<string[]>([]);
  useEffect(() => {
    const prefix = value.trim();
    if (prefix.length < 2) {
      setUsers([]);
      return;
    }
    const t = setTimeout(() => {
      GameService.WooglesUsers(prefix)
        .then((u) => setUsers((u ?? []).slice(0, 10)))
        .catch(() => setUsers([]));
    }, 250);
    return () => clearTimeout(t);
  }, [value]);
  return (
    <Autocomplete
      size="xs"
      w={220}
      placeholder="A Woogles username"
      data={users}
      value={value}
      onChange={onChange}
      onKeyDown={(e) => e.key === "Enter" && onEnter()}
    />
  );
}

// A cross-tables player: a name completed from cross-tables' players as
// it's typed. A name picked is that player (by their cross-tables ID, kept
// in ids under the name shown); anything else typed is part of a name.
function XtPlayerInput({
  value,
  onChange,
  onEnter,
  ids,
  placeholder,
}: {
  value: string;
  onChange: (v: string) => void;
  onEnter: () => void;
  ids: Map<string, number>;
  placeholder: string;
}) {
  const [names, setNames] = useState<string[]>([]);
  useEffect(() => {
    const search = value.trim();
    if (search.length < 2 || ids.has(value)) {
      setNames([]);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      GameService.CrossTablesPlayers(search)
        .then((ps) => {
          if (!live) return;
          // Two players of one name are told apart by their IDs.
          const counts = new Map<string, number>();
          for (const p of ps ?? []) counts.set(p.name, (counts.get(p.name) ?? 0) + 1);
          const shown = (ps ?? []).map((p) => {
            const label = (counts.get(p.name) ?? 0) > 1 ? `${p.name} (#${p.id})` : p.name;
            ids.set(label, p.id);
            return label;
          });
          setNames(shown);
        })
        .catch(() => live && setNames([]));
    }, 250);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [value, ids]);
  return (
    <Autocomplete
      size="xs"
      w={170}
      placeholder={placeholder}
      data={names}
      value={value}
      onChange={onChange}
      onKeyDown={(e) => e.key === "Enter" && onEnter()}
      filter={({ options }) => options}
    />
  );
}

// batch: games can be picked, to analyze as a batch (not in the browser,
// which has no library).
export function FindGames({ onAnalyze, batch = true }: { onAnalyze?: (sources: string[]) => void; batch?: boolean }) {
  const picks = useApp((s) => s.picks);
  const { setPicks, openLibrary, openLibraryGame, load } = useApp.getState();
  const [site, setSite] = useState<Site>("woogles");
  const [kind, setKind] = useState<Kind>("recent");
  const [player, setPlayer] = useState("");
  const [player2, setPlayer2] = useState("");
  const [words, setWords] = useState("");
  // The cross-tables players named so far, by the name shown: their IDs.
  const [xtIDs] = useState(() => new Map<string, number>());
  const [lexicon, setLexicon] = useState<string | null>(null);
  const [user, setUser] = useState("");
  // The list shown, and the query it's of; a collection opened from a
  // user's collections.
  const [shown, setShown] = useState<FoundPage | null>(null);
  const [query, setQuery] = useState<FindQuery | null>(null);
  const [collection, setCollection] = useState<Collection | null>(null);
  const [collections, setCollections] = useState<FoundPage | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = (q: FindQuery) => {
    setBusy(true);
    setError(null);
    GameService.FindGames(q)
      .then((p) => {
        setShown(p);
        setQuery(q);
        if (q.kind === "collections") setCollections(p);
      })
      .catch((e) => setError(String(e?.message ?? e)))
      .finally(() => setBusy(false));
  };
  const search = () => {
    setCollection(null);
    run(
      site === "xt"
        ? new FindQuery({
            site,
            player: player.trim(),
            player2: player2.trim(),
            playerID: xtIDs.get(player) ?? 0,
            playerID2: xtIDs.get(player2) ?? 0,
            words,
            lexicon: lexicon ?? "",
            page: 1,
          })
        : new FindQuery({ site, kind, user: kind === "recent" ? "" : user, page: 1 }),
    );
  };
  const toPage = (page: number) => query && run(new FindQuery({ ...query, page }));
  const openCollection = (c: Collection) => {
    setCollection(c);
    run(new FindQuery({ site: "woogles", kind: "collection", collection: c.id, page: 1 }));
  };

  const games = shown && query?.kind !== "collections" ? shown.games : [];
  const analyzed = new Set(shown?.analyzed ?? []);
  const picked = Object.keys(picks);
  const pickedHere = games.filter((g) => picks[g.source]).length;
  const pick = (gs: Found[], on: boolean) => {
    const next = { ...picks };
    for (const g of gs) {
      if (on) next[g.source] = g;
      else delete next[g.source];
    }
    setPicks(next);
  };
  const open = (g: Found) => {
    if (analyzed.has(g.source)) openLibraryGame(g.source);
    else {
      openLibrary(false);
      load(g.source);
    }
  };
  const showNote = site === "xt" || games.some((g) => g.note);
  const showBy = games.some((g) => g.by);
  const showDate = site === "woogles" || games.some((g) => g.when);

  return (
    <Stack gap="sm">
      <Group gap="sm" align="flex-end">
        <SegmentedControl
          size="xs"
          value={site}
          onChange={(v) => {
            setSite(v as Site);
            setShown(null);
            setQuery(null);
            setCollection(null);
          }}
          data={[
            { label: "Woogles", value: "woogles" },
            { label: "Cross-tables", value: "xt" },
          ]}
        />
        {site === "woogles" && (
          <SegmentedControl
            size="xs"
            value={kind}
            onChange={(v) => setKind(v as Kind)}
            data={[
              { label: "Annotated lately", value: "recent" },
              { label: "By annotator", value: "annotator" },
              { label: "Played", value: "played" },
              { label: "Collections", value: "collections" },
            ]}
          />
        )}
      </Group>
      <Group gap="xs">
        {site === "xt" ? (
          <>
            <XtPlayerInput value={player} onChange={setPlayer} onEnter={search} ids={xtIDs} placeholder="A player" />
            <XtPlayerInput value={player2} onChange={setPlayer2} onEnter={search} ids={xtIDs} placeholder="And their opponent" />
            <TextInput
              size="xs"
              w={150}
              placeholder="Words played"
              value={words}
              onChange={(e) => setWords(e.currentTarget.value)}
              onKeyDown={(e) => e.key === "Enter" && search()}
            />
            <Select size="xs" w={110} placeholder="Any lexicon" data={crossTablesLexica} value={lexicon} onChange={setLexicon} clearable maxDropdownHeight={280} />
          </>
        ) : (
          kind !== "recent" && <UserInput value={user} onChange={setUser} onEnter={search} />
        )}
        <Button
          size="xs"
          leftSection={<IconSearch size={14} />}
          onClick={search}
          loading={busy}
          disabled={site === "woogles" && kind !== "recent" && !user.trim()}
        >
          {site === "woogles" && kind === "collections" ? "Find collections" : "Find games"}
        </Button>
        <Text size="xs" c="dimmed">
          {site === "xt"
            ? "Games annotated on cross-tables, newest first, 100 a page: by a player, or two (the games between them), picked or part of a name; with any of the words played (three letters or more)."
            : kind === "annotator"
              ? "The games a Woogles user annotated, newest first."
              : kind === "played"
                ? "The games a Woogles user played, newest first."
                : kind === "collections"
                  ? "A Woogles user's collections of games."
                  : "The games annotated on Woogles lately, newest first."}
        </Text>
      </Group>
      {error && (
        <Text size="sm" c="red">
          {error}
        </Text>
      )}

      {query?.kind === "collections" && shown && (
        <Paper withBorder>
          {shown.collections.length === 0 ? (
            <Text size="sm" c="dimmed" p="sm">
              {user.trim()} has no collections.
            </Text>
          ) : (
            <Table fz="sm" verticalSpacing={4} highlightOnHover>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Collection</Table.Th>
                  <Table.Th ta="right">Games</Table.Th>
                  <Table.Th>Changed</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {shown.collections.map((c) => (
                  <Table.Tr key={c.id} onClick={() => openCollection(c)} style={{ cursor: "pointer" }}>
                    <Table.Td>
                      <Text size="sm" fw={500}>
                        {c.title}
                      </Text>
                      {c.description && (
                        <Text size="xs" c="dimmed" lineClamp={1}>
                          {c.description}
                        </Text>
                      )}
                    </Table.Td>
                    <Table.Td ta="right">{c.games}</Table.Td>
                    <Table.Td style={{ whiteSpace: "nowrap" }}>{date(c.when)}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Paper>
      )}

      {collection && (
        <Group gap="xs">
          {collections && (
            <Button
              size="compact-xs"
              variant="subtle"
              leftSection={<IconChevronLeft size={12} />}
              onClick={() => {
                setCollection(null);
                setShown(collections);
                setQuery(new FindQuery({ site: "woogles", kind: "collections", user, page: 1 }));
              }}
            >
              The collections
            </Button>
          )}
          <Text size="sm" fw={500}>
            {collection.title}
          </Text>
        </Group>
      )}

      {shown && query?.kind !== "collections" && (
        <>
          {games.length === 0 ? (
            <Text size="sm" c="dimmed">
              No games found.
            </Text>
          ) : (
            <ScrollArea.Autosize mah={420}>
              <Table fz="sm" verticalSpacing={3} highlightOnHover stickyHeader>
                <Table.Thead>
                  <Table.Tr>
                    {batch && (
                      <Table.Th w={30}>
                        <Tooltip label="Pick every game on this page">
                          <Checkbox
                            size="xs"
                            checked={pickedHere === games.length}
                            indeterminate={pickedHere > 0 && pickedHere < games.length}
                            onChange={(e) => pick(games, e.currentTarget.checked)}
                            aria-label="Pick every game on this page"
                          />
                        </Tooltip>
                      </Table.Th>
                    )}
                    <Table.Th>Players</Table.Th>
                    <Table.Th>Lexicon</Table.Th>
                    {showDate && <Table.Th>Date</Table.Th>}
                    {showBy && <Table.Th>Annotator</Table.Th>}
                    {showNote && <Table.Th>{site === "xt" ? "Bingos" : collection ? "Chapter" : "Score"}</Table.Th>}
                    <Table.Th />
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {games.map((g) => (
                    <Table.Tr key={g.source}>
                      {batch && (
                        <Table.Td>
                          <Checkbox size="xs" checked={!!picks[g.source]} onChange={(e) => pick([g], e.currentTarget.checked)} aria-label="Pick the game" />
                        </Table.Td>
                      )}
                      <Table.Td style={{ whiteSpace: "nowrap" }}>
                        {g.players[0] || "?"} vs. {g.players[1] || "?"}
                        {g.video && (
                          <Tooltip label="It has a video on cross-tables">
                            <IconBrandYoutube size={14} style={{ marginLeft: 4, verticalAlign: "middle" }} />
                          </Tooltip>
                        )}
                        {g.event && (
                          <Text size="xs" c="dimmed">
                            {g.event}
                          </Text>
                        )}
                      </Table.Td>
                      <Table.Td>{g.lexicon}</Table.Td>
                      {showDate && <Table.Td style={{ whiteSpace: "nowrap" }}>{date(g.when)}</Table.Td>}
                      {showBy && <Table.Td>{g.by}</Table.Td>}
                      {showNote && (
                        <Table.Td maw={260}>
                          <Text size="xs" truncate title={g.note}>
                            {g.note}
                          </Text>
                        </Table.Td>
                      )}
                      <Table.Td style={{ whiteSpace: "nowrap" }}>
                        <Group gap={4} wrap="nowrap" justify="flex-end">
                          {analyzed.has(g.source) && (
                            <Badge size="xs" variant="light">
                              In the library
                            </Badge>
                          )}
                          <Button size="compact-xs" variant="default" onClick={() => open(g)}>
                            Open
                          </Button>
                        </Group>
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </ScrollArea.Autosize>
          )}
          {query && query.kind !== "collection" && (shown.pages > 1 || shown.page > 1 || shown.more) && (
            <Group justify="center" gap="xs">
              {shown.pages > 1 ? (
                <Pagination size="sm" total={shown.pages} value={shown.page} onChange={toPage} disabled={busy} />
              ) : (
                <>
                  <Button
                    size="compact-xs"
                    variant="default"
                    leftSection={<IconChevronLeft size={12} />}
                    disabled={busy || shown.page <= 1}
                    onClick={() => toPage(shown.page - 1)}
                  >
                    Newer
                  </Button>
                  <Text size="xs">Page {shown.page}</Text>
                  <Button
                    size="compact-xs"
                    variant="default"
                    rightSection={<IconChevronRight size={12} />}
                    disabled={busy || !shown.more}
                    onClick={() => toPage(shown.page + 1)}
                  >
                    Older
                  </Button>
                </>
              )}
              {busy && <Loader size="xs" />}
            </Group>
          )}
        </>
      )}

      {batch && (
        <Paper withBorder p="xs">
          <Group justify="space-between">
            <Text size="sm">
              {picked.length
                ? `${picked.length} game${picked.length === 1 ? "" : "s"} picked`
                : "Pick games in the lists, from any page and either site, to analyze them as a batch."}
            </Text>
            <Group gap="xs">
              {picked.length > 0 && (
                <Button size="xs" variant="default" onClick={() => setPicks({})}>
                  Clear
                </Button>
              )}
              <Button size="xs" disabled={!picked.length} onClick={() => onAnalyze?.(picked)}>
                Analyze as a batch
              </Button>
            </Group>
          </Group>
        </Paper>
      )}
    </Stack>
  );
}

// Finding games on their own, where there's no library to find them in
// (the browser): to open one.
export function FindGamesModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const game = useApp((s) => s.game);
  // A game opened from here closes it.
  const [at] = useState(() => ({ game }));
  useEffect(() => {
    if (opened && game && game !== at.game) onClose();
    at.game = game;
  }, [opened, game, at, onClose]);
  return (
    <Modal opened={opened} onClose={onClose} title="Find games" size="xl">
      <FindGames batch={false} />
    </Modal>
  );
}
