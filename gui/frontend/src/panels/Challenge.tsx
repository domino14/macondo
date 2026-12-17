import { useEffect, useState } from "react";
import { Alert, Badge, Button, Checkbox, Group, Loader, Menu, Modal, NumberInput, SegmentedControl, Stack, Text, Tooltip } from "@mantine/core";
import { IconCheck } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { ChallengeWord, GameView } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";

// Challenges: the game's challenge rule, the challenge dialog (the words a
// play formed, which are challenged, and what the rule makes of it), and
// time penalties at the game's end.

export const challengeRules = [
  { value: "double", label: "Double", detail: "A wrong challenge loses the challenger their turn" },
  { value: "single", label: "Single", detail: "A wrong challenge costs nothing" },
  { value: "5pt", label: "5 points", detail: "A wrong challenge gives the player 5 points" },
  { value: "10pt", label: "10 points", detail: "A wrong challenge gives the player 10 points" },
  { value: "triple", label: "Triple", detail: "Whoever is wrong loses the game" },
  { value: "void", label: "Void", detail: "Phonies can't be played" },
];

// A challenge rule, as the header says it.
export function challengeName(rule: string): string {
  switch (rule) {
    case "void":
      return "phonies can't be played (void)";
    case "5pt":
      return "5-point challenge";
    case "10pt":
      return "10-point challenge";
    default:
      return `${rule} challenge`;
  }
}

// The header's lexicon, which also says the challenge rule; a rule the
// app guessed (a GCG doesn't record it, a CGP is a position) can be set
// once, to the rule the game was played under. A game's own rule (a new
// game's, a Woogles game's) can't change while it goes on.
export function LexiconBadge({ game }: { game: GameView }) {
  const setChallengeRule = useApp((s) => s.setChallengeRule);
  const badge = (
    <Badge size="lg" variant="light" radius="sm" style={{ fontFamily: "monospace", letterSpacing: 0.5, cursor: game.ruleGuessed ? "pointer" : undefined }}>
      {game.lexicon}
    </Badge>
  );
  if (!game.ruleGuessed) {
    const what = game.variant === "omgnums" ? "OMGNums: equations, no lexicon" : "The lexicon the game is played with";
    return <Tooltip label={`${what}; ${challengeName(game.challenge)}.`}>{badge}</Tooltip>;
  }
  return (
    <Menu position="bottom-end" withArrow width={360}>
      <Menu.Target>
        <Tooltip label={`The lexicon the game is played with. The challenge rule is a guess, as the record doesn't say: ${challengeName(game.challenge)}. Click to set the rule it was played under.`}>
          {badge}
        </Tooltip>
      </Menu.Target>
      <Menu.Dropdown>
        <Menu.Label style={{ whiteSpace: "normal" }}>
          The rule the game was played under: the record doesn't say, so this is a guess. Set it once, for the whole game.
        </Menu.Label>
        {challengeRules.map((r) => {
          // A rule the challenges already ruled don't fit, and why.
          const locked = game.ruleLocks?.[r.value];
          return (
            <Menu.Item
              key={r.value}
              disabled={!!locked}
              onClick={() => r.value !== game.challenge && setChallengeRule(r.value)}
              rightSection={r.value === game.challenge ? <IconCheck size={14} /> : undefined}
            >
              <Text size="sm">{r.label}</Text>
              <Text size="xs" c={locked ? "orange" : "dimmed"} style={{ whiteSpace: "normal" }}>
                {locked ? locked.replace(/^the game's challenges were ruled otherwise: /, "Not now: ") : r.detail}
              </Text>
            </Menu.Item>
          );
        })}
      </Menu.Dropdown>
    </Menu>
  );
}

const bonuses: Record<string, number> = { "5pt": 5, "10pt": 10 };

// The challenge of the play before the turn shown: its words, good or not
// in the lexicon, those challenged (all at first), and the ruling.
export function ChallengeDialog({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const challenge = useApp((s) => s.challenge);
  const [words, setWords] = useState<ChallengeWord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [perWord, setPerWord] = useState(false);
  useEffect(() => {
    if (!opened) return;
    setWords(null);
    setError(null);
    setPerWord(!!game?.perWord); // as the lexicon's games usually have it
    GameService.ChallengeWords(turn)
      .then((w) => {
        setWords(w);
        setPicked(w.map((x) => x.word));
      })
      .catch((e) => setError(String(e?.message ?? e)));
  }, [opened, turn]);
  if (!game) return null;
  const play = game.turns[turn - 1];
  const player = play ? (game.players[play.player] ?? `Player ${play.player + 1}`) : "";
  const challenger = play ? (game.players[1 - play.player] ?? `Player ${2 - play.player}`) : "";
  const chosen = (words ?? []).filter((w) => picked.includes(w.word));
  const phony = chosen.some((w) => !w.valid);
  const bonus = bonuses[game.challenge] ?? 0;
  const n = chosen.length;
  let ruling = "";
  if (n === 0) ruling = "Pick the words challenged.";
  else if (phony) {
    ruling =
      game.challenge === "triple"
        ? `Not acceptable: ${player} loses the game.`
        : `Not acceptable: the play comes off the board, and ${player} scores nothing for the turn.`;
  } else {
    switch (game.challenge) {
      case "double":
        ruling = `Acceptable: ${challenger} loses their turn.`;
        break;
      case "single":
        ruling = `Acceptable: no penalty; ${challenger} plays on.`;
        break;
      case "triple":
        ruling = `Acceptable: ${challenger} loses the game.`;
        break;
      default:
        ruling = `Acceptable: ${player} gets ${perWord && n > 1 ? bonus * n : bonus} points; ${challenger} plays on.`;
    }
  }
  return (
    <Modal opened={opened} onClose={onClose} title={<Text fw={600}>Challenge</Text>} size="md">
      {error ? (
        <Alert color="red">{error}</Alert>
      ) : !words || !play ? (
        <Loader size="sm" />
      ) : (
        <Stack gap="md">
          <Text size="sm">
            {challenger} challenges {player}'s{" "}
            <Text span ff="monospace">
              {play.move}
            </Text>{" "}
            ({play.score}), under the {challengeName(game.challenge)}.
          </Text>
          <Stack gap={6}>
            <Text size="sm" fw={500}>
              Words challenged
            </Text>
            {words.map((w) => (
              <Group key={w.word} gap="xs">
                <Checkbox
                  checked={picked.includes(w.word)}
                  onChange={(e) => {
                    const on = e.currentTarget.checked;
                    setPicked((p) => (on ? [...p, w.word] : p.filter((x) => x !== w.word)));
                  }}
                  label={
                    <Text ff="monospace" size="sm">
                      {w.word}
                    </Text>
                  }
                />
                <Badge size="sm" variant="light" color={w.valid ? "green" : "red"}>
                  {w.valid ? "good" : game.variant === "omgnums" ? "not an equation" : `not in ${game.lexicon}`}
                </Badge>
              </Group>
            ))}
            {words.length > 1 && (
              <Text size="xs" c="dimmed">
                A challenger may name the words they challenge: the play comes off only if one of those isn't good.
              </Text>
            )}
          </Stack>
          {bonus > 0 && n > 1 && !phony && (
            <Stack gap={4}>
              <Text size="sm" fw={500}>
                Bonus
              </Text>
              <SegmentedControl
                size="xs"
                value={perWord ? "word" : "play"}
                onChange={(v) => setPerWord(v === "word")}
                data={[
                  { value: "play", label: `${bonus} for the play` },
                  { value: "word", label: `${bonus} for each word (${bonus * n})` },
                ]}
              />
            </Stack>
          )}
          <Alert color={n === 0 ? "gray" : phony ? "red" : "green"} variant="light" py="xs">
            <Text size="sm">{ruling}</Text>
          </Alert>
          <Group justify="flex-end" gap="xs">
            <Button variant="default" size="xs" onClick={onClose}>
              Cancel
            </Button>
            <Button
              size="xs"
              disabled={n === 0}
              onClick={async () => {
                await challenge(n === words.length ? [] : chosen.map((w) => w.word), perWord && n > 1);
                onClose();
              }}
            >
              Challenge
            </Button>
          </Group>
        </Stack>
      )}
    </Modal>
  );
}

// The points each player lost on time, as the record has them.
export function penalties(game: GameView): number[] {
  const out = [0, 0];
  for (const t of game.turns) if (t.kind === "time") out[t.player] -= t.score;
  return out;
}

// Time penalties, at the game's end: the points each player lost on time
// (10 a minute over, by most rules).
export function TimePenalties({ game }: { game: GameView }) {
  const setTimePenalty = useApp((s) => s.setTimePenalty);
  const busy = useApp((s) => s.busy);
  const now = penalties(game);
  const [points, setPoints] = useState(now);
  useEffect(() => setPoints(penalties(game)), [game]);
  return (
    <Stack gap={4} mt={8}>
      <Text size="sm" fw={500}>
        Time penalties
      </Text>
      <Text size="xs" c="dimmed">
        Points lost for going over time: 10 a minute over, under most rules. They count in the final score.
      </Text>
      {game.players.map((name, i) => (
        <Group key={i} gap="xs" wrap="nowrap">
          <Text size="sm" w={120} truncate>
            {name}
          </Text>
          <NumberInput
            size="xs"
            w={90}
            min={0}
            step={10}
            value={points[i]}
            onChange={(v) => setPoints((p) => p.map((x, j) => (j === i ? (typeof v === "number" ? Math.max(0, v) : 0) : x)))}
            aria-label={`${name}'s time penalty`}
          />
          <Button size="xs" variant="default" disabled={!!busy || points[i] === now[i]} onClick={() => setTimePenalty(i, points[i])}>
            {now[i] > 0 && points[i] === 0 ? "Take off" : "Set"}
          </Button>
        </Group>
      ))}
    </Stack>
  );
}
