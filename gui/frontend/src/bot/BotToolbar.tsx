// The toolbar's part for playing the computer: a button to start a game
// against it, and while one is on, whether it's thinking, to stop it, and
// to stop playing it. Desktop only (the browser's board has no BotService).
import { useEffect, useState } from "react";
import { ActionIcon, Alert, Badge, Button, Checkbox, Group, Loader, Modal, NumberInput, SegmentedControl, Select, Stack, Text, TextInput, Tooltip } from "@mantine/core";
import { IconPlayerPlay, IconPlayerStop, IconRobot, IconRobotOff } from "@tabler/icons-react";
import { BotService, GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { BotLevel, BotPlayer, NewGameOptions } from "../../bindings/github.com/domino14/macondo/gui/models";
import { isWeb } from "../phone";
import { useApp } from "../store";
import { leave, play, startBotGame, stop, useBot } from "./bot";

const botName = "Macondo";

// The clocks offered: minutes each, 0 for none.
const clocks = [
  { value: "0", label: "No clock" },
  ...[5, 10, 15, 20, 25, 30, 45, 60].map((m) => ({ value: String(m), label: `${m} minutes each` })),
];

const rules = [
  { value: "void", label: "Void: phonies can't be played" },
  { value: "double", label: "Double: a wrong challenge loses the turn" },
  { value: "single", label: "Single: a wrong challenge costs nothing" },
  { value: "5pt", label: "5 points: a wrong challenge gives the player 5" },
  { value: "10pt", label: "10 points: a wrong challenge gives the player 10" },
];

// The toolbar's items keep their size when the header is short of room.
const noShrink = { flexShrink: 0 };

// levelName is a level, short, for the toolbar.
function levelName(level: string): string {
  if (level === "best") return "Best";
  if (level === "HASTY_BOT") return "Hasty";
  if (level === "COMMON_WORD_PLUS_TWOS_BOT") return "Common words";
  const m = /^LEVEL(\d)_(PROBABILISTIC|COMMON_WORD_BOT)$/.exec(level);
  if (!m) return level;
  return m[2] === "PROBABILISTIC" ? `Level ${m[1]}` : `Level ${m[1]}, common words`;
}

// Short of room, compact leaves out the button's label and brief the words
// after it, which the play panel has too.
export function BotToolbar({ compact, brief = false }: { compact: boolean; brief?: boolean }) {
  const open = useBot((s) => s.dialog);
  const setOpen = (dialog: boolean) => useBot.setState({ dialog });
  const { active, thinking, error, seat, level } = useBot();
  const game = useApp((s) => s.game);
  if (isWeb) return null;
  const last = game?.positions[game.positions.length - 1];
  const over = !!last && !last.playing && !last.waiting;
  const stuck = active && !thinking && !over && last?.onTurn === seat;
  return (
    <>
      <Tooltip label="Play a game against the computer">
        {compact ? (
          <ActionIcon variant="default" style={noShrink} onClick={() => setOpen(true)} aria-label="Play the computer">
            <IconRobot size={18} />
          </ActionIcon>
        ) : (
          <Button size="xs" variant="default" style={noShrink} leftSection={<IconRobot size={16} />} onClick={() => setOpen(true)}>
            Play
          </Button>
        )}
      </Tooltip>
      {active && (
        <Group gap={4} wrap="nowrap" style={noShrink}>
          {thinking ? (
            <>
              {brief ? (
                <Loader size={14} aria-label="Thinking" />
              ) : (
                <Badge variant="light" style={noShrink} leftSection={<Loader size={10} />}>
                  Thinking
                </Badge>
              )}
              <Tooltip label="Stop the computer thinking (it doesn't move)">
                <ActionIcon variant="subtle" onClick={stop} aria-label="Stop the computer">
                  <IconPlayerStop size={16} />
                </ActionIcon>
              </Tooltip>
            </>
          ) : (
            !brief && (
              <Badge variant="light" style={noShrink} color={over ? "gray" : "blue"}>
                {over ? "Game over" : `vs ${botName} · ${levelName(level)}`}
              </Badge>
            )
          )}
          {stuck && (
            <Tooltip label={error ? `${error}. Ask it again` : "The computer's move"}>
              <ActionIcon variant="subtle" color={error ? "red" : undefined} onClick={play} aria-label="The computer's move">
                <IconPlayerPlay size={16} />
              </ActionIcon>
            </Tooltip>
          )}
          {!thinking && (
            <Tooltip label="Stop playing the computer: the game becomes an ordinary one, its racks shown">
              <ActionIcon variant="subtle" onClick={() => void leave()} aria-label="Stop playing the computer">
                <IconRobotOff size={16} />
              </ActionIcon>
            </Tooltip>
          )}
        </Group>
      )}
      <PlayComputer opened={open} onClose={() => setOpen(false)} />
    </>
  );
}

function PlayComputer({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const last = useApp((s) => s.newGameOptions);
  const [name, setName] = useState("Me");
  const [first, setFirst] = useState<"me" | "bot">("me");
  const [lexicon, setLexicon] = useState("");
  const [challenge, setChallenge] = useState("void");
  const [seconds, setSeconds] = useState<number>(useBot.getState().seconds);
  const [hints, setHints] = useState<boolean>(useBot.getState().hints);
  const [minutes, setMinutes] = useState<number>(useBot.getState().minutes);
  const [level, setLevel] = useState<string>(useBot.getState().level || "best");
  const [levels, setLevels] = useState<BotLevel[]>([]);
  const [lexica, setLexica] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    if (!opened) return;
    setError(null);
    GameService.Lexica()
      .then((l) => {
        setLexica(l);
        setLexicon((x) => x || last.lexicon || l[0] || "");
      })
      .catch(() => setLexica([]));
  }, [opened]);

  // The levels the lexicon has (common words only in some languages).
  useEffect(() => {
    if (!opened || !lexicon) return;
    BotService.Levels(lexicon)
      .then((l) => {
        setLevels(l);
        setLevel((x) => (l.some((v) => v.value === x) ? x : "best"));
      })
      .catch(() => setLevels([]));
  }, [opened, lexicon]);

  // Grouped, as the Select takes them.
  const levelData = levels.reduce<{ group: string; items: { value: string; label: string }[] }[]>((gs, l) => {
    const g = gs.find((x) => x.group === l.group);
    if (g) g.items.push({ value: l.value, label: l.label });
    else gs.push({ group: l.group, items: [{ value: l.value, label: l.label }] });
    return gs;
  }, []);

  const start = async () => {
    setStarting(true);
    setError(null);
    const me = name.trim() || "Me";
    const players = first === "me" ? [me, botName] : [botName, me];
    const err = await startBotGame(new NewGameOptions({ players, lexicon, variant: "classic", challenge }), new BotPlayer({ seat: first === "me" ? 1 : 0, level, seconds, hints, minutes }));
    setStarting(false);
    if (err === undefined) return;
    if (err) {
      setError(err);
      return;
    }
    useBot.setState({ seconds, level, hints, minutes });
    onClose();
  };

  return (
    <Modal opened={opened} onClose={onClose} title="Play the computer" centered>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void start();
        }}
      >
        <Stack gap="sm">
          <TextInput label="Your name" value={name} onChange={(e) => setName(e.currentTarget.value)} data-autofocus />
          <div>
            <Text size="sm" fw={500} mb={4}>
              Who goes first
            </Text>
            <SegmentedControl
              fullWidth
              value={first}
              onChange={(v) => setFirst(v as "me" | "bot")}
              data={[
                { value: "me", label: "You" },
                { value: "bot", label: botName },
              ]}
            />
          </div>
          <Select
            label="Lexicon"
            description="Downloaded if it isn't on this computer yet"
            data={!lexicon || lexica.includes(lexicon) ? lexica : [lexicon, ...lexica]}
            value={lexicon || null}
            onChange={(v) => v && setLexicon(v)}
            searchable
            allowDeselect={false}
            maxDropdownHeight={240}
            comboboxProps={{ floatingStrategy: "fixed" }}
          />
          <Select label="Challenge rule" data={rules} value={challenge} onChange={(v) => v && setChallenge(v)} allowDeselect={false} />
          <Select
            label="Clock"
            description="Each player's time for the game. Over it, 10 points a minute or part of one; more than 10 minutes over loses the game."
            data={clocks}
            value={String(minutes)}
            onChange={(v) => v && setMinutes(Number(v))}
            allowDeselect={false}
            comboboxProps={{ floatingStrategy: "fixed" }}
          />
          <Select
            label="Level"
            description="Woogles' bots: the levels play weaker plays more often, and find fewer bingos; common words only, from a list of everyday words"
            data={levelData}
            value={level}
            onChange={(v) => v && setLevel(v)}
            allowDeselect={false}
            maxDropdownHeight={300}
            comboboxProps={{ floatingStrategy: "fixed" }}
          />
          {level === "best" && minutes > 0 && (
            <Text size="xs" c="dimmed">
              With a clock, the computer takes its share of its own time each move, as Woogles' bots do: about two minutes a move early in a 25-minute game, at most three.
            </Text>
          )}
          {level === "best" && minutes === 0 && (
            <NumberInput
              label="Thinking time"
              description="Seconds the computer takes for each move, at most"
              min={1}
              max={600}
              value={seconds}
              onChange={(v) => typeof v === "number" && setSeconds(v)}
            />
          )}
          <Checkbox
            label="Hints"
            description="Generate moves and sim on your turns, from your rack. A move made after a hint is marked so in the game's notes."
            checked={hints}
            onChange={(e) => setHints(e.currentTarget.checked)}
          />
          <Text size="xs" c="dimmed">
            Its rack stays hidden, and there are no other searches of the game, until it's over; then it's yours to analyze.
          </Text>
          {error && (
            <Alert color="red" p="xs">
              {error}
            </Alert>
          )}
          <Group justify="flex-end" gap="xs">
            <Button variant="default" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" loading={starting} disabled={!lexicon}>
              Start
            </Button>
          </Group>
        </Stack>
      </form>
    </Modal>
  );
}
