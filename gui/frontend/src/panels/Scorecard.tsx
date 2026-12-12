import { ActionIcon, Alert, Button, Group, Menu, NumberInput, Popover, ScrollArea, Select, Stack, Text, Tooltip } from "@mantine/core";
import { IconCornerDownRight, IconDots, IconNote } from "@tabler/icons-react";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import type { GameView, Turn } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { mistakeColors } from "./LiveAnalysis";
import "./scorecard.css";

// The game's turns, as a scoresheet: the first player's on the left, the
// second's on the right, a round to a row. Each turn shows its move and
// the total after it, and below them the rack and the move's score.
// Clicking one goes to the position before it: its board, the rack it was
// played from, and the move shown on the board, to look at or replace.
// The last entry is the position after the last move. Under a round, the
// moves other lines make there instead (variations, or the main line from
// a variation); clicking one goes to that line.
export function Scorecard() {
  const game = useApp((s) => s.game)!;
  const scoresKept = useApp((s) => s.scoresKept);
  const turn = useApp((s) => s.turn);
  const setTurn = useApp((s) => s.setTurn);
  const switchLine = useApp((s) => s.switchLine);
  const current = useRef<HTMLDivElement>(null);
  // The game's analysis, if it's of this line: each turn's mistake.
  const analysis = useApp((s) => s.analysis);
  const mistakes = useMemo(() => {
    const m = new Map<number, string>();
    if (analysis?.report && analysis.line === game.line) for (const t of analysis.report.turns ?? []) if (t.mistake) m.set(t.turn, t.mistake);
    return m;
  }, [analysis, game.line]);
  const n = game.turns.length;
  const end = game.positions[n];
  // The rounds: each player's turns side by side. A player's turns in a
  // row (a play and its challenge bonus, say) share a cell; the first
  // player's next turn starts a round.
  const rounds = useMemo(() => {
    const out: [number[], number[]][] = [];
    const put = (i: number, p: number) => {
      let r = out[out.length - 1];
      if (!r || (p === 0 && r[1].length > 0)) out.push((r = [[], []]));
      r[p === 0 ? 0 : 1].push(i);
    };
    game.turns.forEach((t, i) => put(i, t.player));
    if (end.playing || end.waiting) put(n, end.onTurn);
    return out;
  }, [game.turns, end, n]);
  // In braces: scrollIntoView may return a promise, which React would take
  // for the effect's cleanup.
  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest" });
  }, [turn]);
  const branches = (i: number) =>
    (game.branches ?? [])
      .filter((b) => b.turn === i)
      .map((b) => (
        <div key={`b${i}-${b.line}`} className="sc-branch" onClick={() => switchLine(b.line, i)}>
          <IconCornerDownRight size={14} color="var(--mantine-color-dimmed)" style={{ flex: "none" }} />
          <Text size="xs" c="dimmed" truncate style={{ flex: 1 }}>
            {lineName(b.line)}
          </Text>
          <span className="sc-mono">{b.move}</span>
          <span>{b.score}</span>
        </div>
      ));
  const entry = (i: number) => {
    const shown = turn === i;
    const props = { ref: shown ? current : undefined, onClick: () => setTurn(i), className: shown ? "sc-entry on" : "sc-entry" };
    if (i === n)
      return (
        <div key={i} {...props}>
          <div className="sc-line">
            <span className="sc-dim" style={{ fontStyle: "italic" }}>
              {end.waiting ? "final pass?" : "to play"}
            </span>
          </div>
          <div className="sc-line sc-dim">
            <span className="sc-mono">{end.rack}</span>
          </div>
        </div>
      );
    const t = game.turns[i];
    return (
      <div key={i} {...props}>
        <div className="sc-line">
          <span className="sc-move sc-mono" style={{ fontWeight: t.bingo ? 700 : undefined }} title={t.move}>
            {t.move}
          </span>
          {t.note && (
            <Tooltip label={<span style={{ whiteSpace: "pre-wrap" }}>{t.note}</span>} multiline maw={300}>
              <IconNote size={13} color="var(--mantine-color-dimmed)" style={{ flex: "none" }} />
            </Tooltip>
          )}
          {mistakes.has(i) && (
            <Tooltip label={`A ${mistakes.get(i)!.toLowerCase()} mistake`}>
              <span style={{ width: 8, height: 8, borderRadius: 4, flex: "none", background: `var(--mantine-color-${mistakeColors[mistakes.get(i)!]}-6)` }} />
            </Tooltip>
          )}
        </div>
        <div className="sc-line">
          <span className="sc-move sc-mono sc-dim">{t.rack}</span>
          <span className="sc-score sc-dim">
            <Score t={t} i={i} />
          </span>
          <span className="sc-total">
            {t.sheet != null ? (
              <Tooltip label={`${t.sheet} as written down`}>
                <span>
                  {t.cumulative}
                  <Text span size="xs" c="dimmed">
                    {" "}
                    ({t.sheet})
                  </Text>
                </span>
              </Tooltip>
            ) : (
              t.cumulative
            )}
          </span>
        </div>
      </div>
    );
  };
  return (
    <Stack h="100%" gap={4}>
      {(game.lines ?? []).length > 1 && <Lines game={game} turn={turn} />}
      {game.misscored > 0 && !scoresKept && <Misscored game={game} />}
      <ScrollArea style={{ flex: 1, minHeight: 0 }} offsetScrollbars>
        <div className="sc">
          {rounds.map(([left, right], k) => (
            <Fragment key={k}>
              <div className="sc-round">
                <span className="sc-num">{k + 1}</span>
                <div className="sc-cell">{left.map(entry)}</div>
                <div className="sc-cell">{right.map(entry)}</div>
              </div>
              {[...left, ...right].map(branches)}
            </Fragment>
          ))}
          {!end.playing && !end.waiting && (
            <div ref={turn === n ? current : undefined} className={turn === n ? "sc-over on" : "sc-over"} onClick={() => setTurn(n)}>
              game over
            </div>
          )}
          {!end.playing && !end.waiting && branches(n)}
        </div>
      </ScrollArea>
    </Stack>
  );
}

// The plays the record scores other than the board does: the board's
// scores, once asked for, with those written down kept in the notes; or,
// for those scored 5 or 10 over, a challenge's bonus after each; or the
// scores as they are.
function Misscored({ game }: { game: GameView }) {
  const { fixScores, challengeBonuses, keepScores } = useApp.getState();
  const busy = useApp((s) => s.busy);
  const n = game.misscored;
  const bonuses = game.turns.flatMap((t, i) => (t.bonus != null ? [i] : []));
  const k = bonuses.length;
  return (
    <Alert color="orange" variant="light" p="xs" mt={4}>
      <Stack gap={6}>
        <Text size="xs">
          {n === 1 ? "A play is" : `${n} plays are`} scored here other than the board scores {n === 1 ? "it" : "them"} (in orange).
          {k > 0 &&
            ` ${k === n ? (n === 1 ? "It's" : "They're") : `${k} of them are`} 5 or 10 points over: a challenge's bonus, written into the play's score?`}{" "}
          The board's scores can replace them; the scores written down stay in the notes.
        </Text>
        <Group gap="xs" justify="flex-end">
          {k > 0 && (
            <Button size="compact-xs" color="orange" variant="light" onClick={() => challengeBonuses(bonuses)} disabled={!!busy}>
              {k === 1 ? "It was challenged" : "They were challenged"}
            </Button>
          )}
          <Button size="compact-xs" color="orange" variant="light" onClick={fixScores} disabled={!!busy}>
            Use the board's
          </Button>
          <Button size="compact-xs" color="gray" variant="subtle" onClick={keepScores} disabled={!!busy}>
            Keep them as they are
          </Button>
        </Group>
      </Stack>
    </Alert>
  );
}

// A move's score. A play's, clicked, can be noted as written down as
// another score (a scoresheet's mistake); one written down so shows it,
// and one the record scores wrong is in orange.
function Score({ t, i }: { t: Turn; i: number }) {
  const setScoredAs = useApp((s) => s.setScoredAs);
  const challengeBonuses = useApp((s) => s.challengeBonuses);
  const busy = useApp((s) => s.busy);
  const [open, setOpen] = useState(false);
  const [points, setPoints] = useState<number | string>("");
  if (t.kind !== "play") return <>{t.score}</>;
  const shown =
    t.worth != null ? (
      <Text span size="sm" c="orange">
        {t.score}
      </Text>
    ) : t.scoredAs != null ? (
      <>
        {t.score}
        <Text span size="xs" c="dimmed">
          {" "}
          ({t.scoredAs})
        </Text>
      </>
    ) : (
      t.score
    );
  const label =
    t.worth != null
      ? `Scored ${t.score} here; the board makes it ${t.worth}${t.bonus != null ? ` (a challenge's ${t.bonus}-point bonus?)` : ""}`
      : t.scoredAs != null
        ? `Written down as ${t.scoredAs}; worth ${t.score}`
        : "Click to note it was written down as another score";
  return (
    <Popover
      opened={open}
      onChange={setOpen}
      position="left"
      withArrow
      onOpen={() => setPoints(t.scoredAs ?? t.score)}
    >
      <Popover.Target>
        <Tooltip label={label} openDelay={t.worth != null || t.scoredAs != null ? 0 : 700}>
          <span
            style={{ cursor: "pointer" }}
            onClick={(e) => {
              e.stopPropagation();
              setPoints(t.scoredAs ?? t.score);
              setOpen((o) => !o);
            }}
          >
            {shown}
          </span>
        </Tooltip>
      </Popover.Target>
      <Popover.Dropdown onClick={(e) => e.stopPropagation()}>
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            if (typeof points !== "number") return;
            await setScoredAs(i, points);
            setOpen(false);
          }}
        >
          <Stack gap={6} maw={230}>
            {t.bonus != null && (
              <Button
                size="compact-xs"
                variant="light"
                color="orange"
                disabled={!!busy}
                onClick={async () => {
                  await challengeBonuses([i]);
                  setOpen(false);
                }}
              >
                It was challenged: {t.worth} and a {t.bonus}-point bonus
              </Button>
            )}
            <Text size="xs">
              Written down as (the play is worth {t.worth ?? t.score}; analyses use what it's worth):
            </Text>
            <Group gap={6} wrap="nowrap">
              <NumberInput size="xs" w={90} min={0} value={points} onChange={setPoints} autoFocus aria-label="Written down as" />
              <Button size="xs" type="submit" disabled={!!busy || typeof points !== "number"}>
                Set
              </Button>
            </Group>
            {t.scoredAs != null && (
              <Button
                size="compact-xs"
                variant="subtle"
                onClick={async () => {
                  await setScoredAs(i, t.score);
                  setOpen(false);
                }}
              >
                It was written down right
              </Button>
            )}
          </Stack>
        </form>
      </Popover.Dropdown>
    </Popover>
  );
}

const lineName = (id: number) => (id === 0 ? "Main line" : `Variation ${id}`);

// The line shown, to switch to another (at the move where it parts from
// this one), make it the main line, or delete it.
function Lines({ game, turn }: { game: GameView; turn: number }) {
  const { switchLine, promoteLine, deleteLine } = useApp.getState();
  const busy = useApp((s) => s.busy);
  const data = game.lines.map((l) => ({
    value: String(l.id),
    label: l.id === 0 ? "Main line" : `Variation ${l.id}: move ${l.parts + 1}, ${l.move}`,
  }));
  return (
    <Group gap="xs" wrap="nowrap" mt={4}>
      <Select
        size="xs"
        style={{ flex: 1 }}
        aria-label="Line"
        data={data}
        value={String(game.line)}
        allowDeselect={false}
        disabled={!!busy}
        onChange={(v) => {
          if (v === null) return;
          const id = Number(v);
          const b = game.branches.find((b) => b.line === id);
          switchLine(id, b ? b.turn : turn);
        }}
      />
      <Menu position="bottom-end" withinPortal>
        <Menu.Target>
          <ActionIcon variant="default" aria-label="Line actions" disabled={!!busy}>
            <IconDots size={16} />
          </ActionIcon>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item disabled={game.line === 0} onClick={() => promoteLine(game.line)}>
            Make this the main line
          </Menu.Item>
          <Menu.Item color="red" onClick={() => deleteLine(game.line)}>
            Delete this line
          </Menu.Item>
        </Menu.Dropdown>
      </Menu>
    </Group>
  );
}
