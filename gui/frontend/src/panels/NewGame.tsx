import { useEffect, useState } from "react";
import { ActionIcon, Alert, Autocomplete, Button, Group, Modal, Select, Stack, TextInput, Tooltip } from "@mantine/core";
import { IconArrowsLeftRight } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { useApp } from "../store";

// A new game's options, as the shell's `new` takes them from its settings:
// the players, lexicon, variant and challenge rule. The last ones chosen
// are remembered on this computer.
type Options = { players: [string, string]; lexicon: string; variant: string; challenge: string };
const key = "macondo.newgame";
const defaults: Options = { players: ["Player 1", "Player 2"], lexicon: "", variant: "classic", challenge: "double" };

function saved(): Options {
  try {
    return { ...defaults, ...JSON.parse(localStorage.getItem(key) ?? "{}") };
  } catch {
    return defaults;
  }
}

function save(o: Options) {
  try {
    localStorage.setItem(key, JSON.stringify(o));
  } catch {
    // Not remembered; the game still starts.
  }
}

const variants = [
  { value: "classic", label: "Classic" },
  { value: "wordsmog", label: "WordSmog" },
  { value: "classic_super", label: "Super (21×21)" },
  { value: "wordsmog_super", label: "WordSmog Super (21×21)" },
];

const rules = [
  { value: "double", label: "Double: a wrong challenge loses the turn" },
  { value: "single", label: "Single: a wrong challenge costs nothing" },
  { value: "5pt", label: "5 points: a wrong challenge gives the player 5" },
  { value: "10pt", label: "10 points: a wrong challenge gives the player 10" },
  { value: "triple", label: "Triple: whoever is wrong loses the game" },
  { value: "void", label: "Void: phonies can't be played" },
];

export function NewGame({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const newGame = useApp((s) => s.newGame);
  const [o, setO] = useState<Options>(saved);
  const [lexica, setLexica] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    if (!opened) return;
    setError(null);
    GameService.Lexica()
      .then((l) => {
        setLexica(l);
        setO((o) => (o.lexicon || !l.length ? o : { ...o, lexicon: l[0] }));
      })
      .catch(() => setLexica([]));
  }, [opened]);

  const start = async () => {
    setStarting(true);
    setError(null);
    const err = await newGame({ players: o.players, lexicon: o.lexicon, variant: o.variant, challenge: o.challenge });
    setStarting(false);
    if (err) {
      setError(err);
      return;
    }
    save(o);
    onClose();
  };

  const player = (i: 0 | 1, name: string) => {
    const players: [string, string] = [...o.players];
    players[i] = name;
    setO({ ...o, players });
  };

  return (
    <Modal opened={opened} onClose={onClose} title="New game" centered>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          start();
        }}
      >
        <Stack gap="sm">
          <Group gap="xs" align="flex-end" wrap="nowrap">
            <TextInput style={{ flex: 1 }} label="Goes first" value={o.players[0]} onChange={(e) => player(0, e.currentTarget.value)} data-autofocus />
            <Tooltip label="Swap who goes first">
              <ActionIcon variant="default" size="lg" mb={1} onClick={() => setO({ ...o, players: [o.players[1], o.players[0]] })} aria-label="Swap">
                <IconArrowsLeftRight size={16} />
              </ActionIcon>
            </Tooltip>
            <TextInput style={{ flex: 1 }} label="Goes second" value={o.players[1]} onChange={(e) => player(1, e.currentTarget.value)} />
          </Group>
          <Autocomplete
            label="Lexicon"
            description="Downloaded if it isn't on this computer yet"
            data={lexica}
            value={o.lexicon}
            onChange={(v) => setO({ ...o, lexicon: v.toUpperCase() })}
            maxDropdownHeight={240}
          />
          <Select label="Variant" data={variants} value={o.variant} onChange={(v) => v && setO({ ...o, variant: v })} allowDeselect={false} />
          <Select label="Challenge rule" data={rules} value={o.challenge} onChange={(v) => v && setO({ ...o, challenge: v })} allowDeselect={false} />
          {error && (
            <Alert color="red" p="xs">
              {error}
            </Alert>
          )}
          <Group justify="flex-end" gap="xs">
            <Button variant="default" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" loading={starting}>
              Start
            </Button>
          </Group>
        </Stack>
      </form>
    </Modal>
  );
}
