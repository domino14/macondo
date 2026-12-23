import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Alert, Badge, Button, Group, Loader, Paper, Stack, Switch, Table, Text, Tooltip } from "@mantine/core";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { type GamesReport, type LibraryQuery, type ReportGame, type ReportTotal, type TurnReport } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { Cost, count, mistakeColors } from "./LiveAnalysis";
import { bingosCounted, Notes } from "./Analysis";
import { MoveCells, MoveHeader } from "./MoveCells";
import { shortName } from "./Library";

// A report on many games at once, as the shell's analyze-batch prints
// one: each player's totals over the games, then each game's turns, one
// game after another, the first analyzed first. The games are those the
// library's filters find (a batch, a player, some text). A turn clicked
// opens its game there.

export function GamesReportView({ q, filters, fresh }: { q: LibraryQuery; filters: ReactNode; fresh: number }) {
  const [r, setR] = useState<GamesReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [mistakesOnly, setMistakesOnly] = useState(false);
  // With a player chosen, only their turns, unless asked for both.
  const [bothPlayers, setBothPlayers] = useState(false);

  useEffect(() => {
    setLoading(true);
    GameService.GamesReport(q)
      .then((r) => {
        setR(r);
        setError(null);
      })
      .catch((e) => setError(String(e?.message ?? e)))
      .finally(() => setLoading(false));
  }, [q.batch, q.player, q.text, fresh]);

  const player = bothPlayers ? "" : q.player;
  return (
    <Stack gap="sm">
      {filters}
      <Group gap="lg">
        <Switch size="xs" label="Only mistakes" checked={mistakesOnly} onChange={(e) => setMistakesOnly(e.currentTarget.checked)} />
        {q.player && <Switch size="xs" label={`Only ${q.player}'s turns`} checked={!bothPlayers} onChange={(e) => setBothPlayers(!e.currentTarget.checked)} />}
        {loading && <Loader size="xs" />}
      </Group>
      {error && (
        <Alert color="red" title="The report couldn't be made">
          {error}
        </Alert>
      )}
      {r && r.total === 0 && (
        <Text size="sm" c="dimmed">
          No games found.
        </Text>
      )}
      {r && r.total > 0 && (
        <>
          <Totals totals={r.players} highlight={q.player} />
          {r.games.length < r.total && (
            <Text size="xs" c="dimmed">
              The turns of the first {count(r.games.length)} of {count(r.total)} games; the totals are over all of them. Choose a batch or a player to see the rest.
            </Text>
          )}
          {r.games.map((g) => (
            <GameTurns key={g.name} g={g} player={player} mistakesOnly={mistakesOnly} />
          ))}
        </>
      )}
    </Stack>
  );
}

const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

// Each player's totals over the games, as the shell's "Aggregate by
// Player".
function Totals({ totals, highlight }: { totals: ReportTotal[]; highlight: string }) {
  if (!totals.length) {
    return (
      <Text size="sm" c="dimmed">
        No player's moves were analyzed in these games.
      </Text>
    );
  }
  return (
    <Table fz="sm" verticalSpacing={3} withTableBorder>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Player</Table.Th>
          <Table.Th ta="right">Games</Table.Th>
          <Table.Th ta="right">Turns</Table.Th>
          <Table.Th ta="right">Best move</Table.Th>
          <Table.Th ta="right">Small</Table.Th>
          <Table.Th ta="right">Medium</Table.Th>
          <Table.Th ta="right">Large</Table.Th>
          <Table.Th ta="right">
            <Tooltip label="Per game: 0.2 for each small mistake, 0.5 for each medium one, 1 for each large one. Lower is better." multiline w={260}>
              <span>Avg mistake index</span>
            </Tooltip>
          </Table.Th>
          <Table.Th ta="right">Rating it suggests</Table.Th>
          <Table.Th ta="right">
            <Tooltip label={bingosCounted} multiline w={300}>
              <span>Missed when bingo was best</span>
            </Tooltip>
          </Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {totals.map((t) => (
          <Table.Tr key={t.name} fw={highlight && same(t.name, highlight) ? 600 : undefined}>
            <Table.Td>{t.name}</Table.Td>
            <Table.Td ta="right">{t.games}</Table.Td>
            <Table.Td ta="right">{t.turns}</Table.Td>
            <Table.Td ta="right">
              {t.optimal}{" "}
              <Text span size="xs" c="dimmed">
                ({t.turns ? Math.round((100 * t.optimal) / t.turns) : 0}%)
              </Text>
            </Table.Td>
            <Table.Td ta="right">{t.small}</Table.Td>
            <Table.Td ta="right">{t.medium}</Table.Td>
            <Table.Td ta="right">{t.large}</Table.Td>
            <Table.Td ta="right">{t.mistakeIndex.toFixed(2)}</Table.Td>
            <Table.Td ta="right">{count(t.rating)}</Table.Td>
            <Table.Td ta="right">{t.availableBingos ? `${t.missedBingos} of ${t.availableBingos}` : "–"}</Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

// A game's turns, as the shell's turn table: a turn clicked opens the
// game there.
function GameTurns({ g, player, mistakesOnly }: { g: ReportGame; player: string; mistakesOnly: boolean }) {
  const openLibraryGame = useApp((s) => s.openLibraryGame);
  const turns = useMemo(
    () => (g.report?.turns ?? []).filter((t) => (!player || same(t.name, player)) && (!mistakesOnly || !t.optimal)),
    [g, player, mistakesOnly],
  );
  const players = g.report?.players ?? [];
  return (
    <Paper withBorder p="xs">
      <Group justify="space-between" wrap="nowrap" mb={4}>
        <Group gap="sm" wrap="nowrap" style={{ minWidth: 0 }}>
          <Tooltip label={g.name} openDelay={400}>
            <Text size="sm" fw={600} ff="monospace" truncate maw={320}>
              {shortName(g.name)}
            </Text>
          </Tooltip>
          <Text size="sm" truncate>
            {(players.length ? players.map((p) => p.name) : g.players).join(" vs ")}
          </Text>
          {players
            .filter((p) => p.turns > 0)
            .map((p) => (
              <Tooltip key={p.name} label={`${p.name}: mistake index ${p.mistakeIndex.toFixed(1)}, ${p.small} small, ${p.medium} medium, ${p.large} large`}>
                <Badge size="sm" variant="light" color="gray">
                  {p.name} {p.mistakeIndex.toFixed(1)}
                </Badge>
              </Tooltip>
            ))}
        </Group>
        <Group gap={6} wrap="nowrap">
          <Text size="xs" c="dimmed" style={{ whiteSpace: "nowrap" }}>
            {g.lexicon}
          </Text>
          <Button size="compact-xs" variant="light" onClick={() => openLibraryGame(g.name)}>
            Open
          </Button>
        </Group>
      </Group>
      {g.error ? (
        <Text size="xs" c="red">
          Its analysis couldn't be read: {g.error}
        </Text>
      ) : turns.length === 0 ? (
        <Text size="xs" c="dimmed">
          {mistakesOnly ? "No mistakes." : "No turns analyzed."}
        </Text>
      ) : (
        <Table fz="xs" verticalSpacing={1} highlightOnHover withRowBorders={false}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th w={36}>#</Table.Th>
              {!player && <Table.Th w={110}>Player</Table.Th>}
              <Table.Th w={80}>Rack</Table.Th>
              <MoveHeader label="Played" />
              <MoveHeader label="Best" />
              <Table.Th w={90}>Phase</Table.Th>
              <Table.Th ta="right" w={110}>
                Cost
              </Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {turns.map((t) => (
              <Turn key={t.turn} t={t} showPlayer={!player} onOpen={() => openLibraryGame(g.name, t.turn)} />
            ))}
          </Table.Tbody>
        </Table>
      )}
    </Paper>
  );
}

const phaseLabel = (t: TurnReport) => (t.phase === "sim" ? (t.bag > 50 ? "early" : "middle") : t.phase);

function Turn({ t, showPlayer, onOpen }: { t: TurnReport; showPlayer: boolean; onOpen: () => void }) {
  const mono = { fontFamily: "monospace", whiteSpace: "nowrap" } as const;
  return (
    <Table.Tr onClick={onOpen} style={{ cursor: "pointer" }} bg={t.mistake === "Large" ? `var(--mantine-color-${mistakeColors.Large}-light)` : undefined}>
      <Table.Td>{t.turn + 1}</Table.Td>
      {showPlayer && (
        <Table.Td>
          <Text size="xs" truncate maw={110}>
            {t.name}
          </Text>
        </Table.Td>
      )}
      <Table.Td style={mono}>{t.rack}</Table.Td>
      <MoveCells move={t.played.move} after={<Notes t={t} />} />
      {t.optimal ? (
        <>
          <Table.Td />
          <Table.Td>
            {t.best.move.trim() !== t.played.move.trim() && (
              <Text span size="xs" c="dimmed">
                tie
              </Text>
            )}
          </Table.Td>
        </>
      ) : (
        <MoveCells move={t.best.move} />
      )}
      <Table.Td c="dimmed">{phaseLabel(t)}</Table.Td>
      <Table.Td ta="right">
        <Cost optimal={t.optimal} winLoss={t.winLoss} spreadLoss={t.spreadLoss} mistake={t.mistake} />
      </Table.Td>
    </Table.Tr>
  );
}
