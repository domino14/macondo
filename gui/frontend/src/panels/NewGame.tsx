import { useEffect, useState } from "react";
import { ActionIcon, Alert, Button, Group, Modal, Select, Stack, TextInput, Tooltip } from "@mantine/core";
import { IconArrowsLeftRight } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { NewGameOptions } from "../../bindings/github.com/domino14/macondo/gui/models";
import { isWeb } from "../phone";
import { useApp } from "../store";
import { TilesSelect, usualTiles } from "./TilesSelect";

// A new game's options, as the shell's `new` takes them from its settings:
// the players, lexicon, variant and challenge rule. The last ones chosen
// are kept in the settings file.
type Options = { players: [string, string]; lexicon: string; variant: string; challenge: string };

const variants = [
  { value: "classic", label: "Classic" },
  { value: "wordsmog", label: "WordSmog" },
  { value: "classic_super", label: "Super (21×21)" },
  { value: "wordsmog_super", label: "WordSmog Super (21×21)" },
  { value: "omgnums", label: "OMGNums (equations)" },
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
  const last = useApp((s) => s.newGameOptions);
  const setNewGameOptions = useApp((s) => s.setNewGameOptions);
  const fromLast = (): Options => ({
    players: [last.players?.[0] ?? "Player 1", last.players?.[1] ?? "Player 2"],
    lexicon: last.lexicon,
    variant: last.variant || "classic",
    challenge: last.challenge || "double",
  });
  const [o, setO] = useState<Options>(fromLast);
  const [lexica, setLexica] = useState<string[]>([]);
  // The lexica whose tiles the user has to say, with those said before
  // ("" for none); and those said here.
  const [ask, setAsk] = useState<Record<string, string>>({});
  const [said, setSaid] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [started, setStarted] = useState(false);

  useEffect(() => {
    if (!opened) return;
    setError(null);
    setStarted(false);
    setO(fromLast());
    GameService.Lexica()
      .then((l) => {
        setLexica(l);
        setO((o) => (o.lexicon || !l.length ? o : { ...o, lexicon: l[0] }));
      })
      .catch(() => setLexica([]));
    setSaid({});
    GameService.LexiconList()
      .then((l) => setAsk(Object.fromEntries((l ?? []).filter((x) => x.askTiles).map((x) => [x.name, x.tiles]))))
      .catch(() => setAsk({}));
  }, [opened]);

  // OMGNums: equations, no lexicon; its rule is double challenge.
  const omg = o.variant === "omgnums";
  const asks = !omg && o.lexicon in ask;
  const tiles = asks ? said[o.lexicon] || ask[o.lexicon] || usualTiles : "";
  const start = async () => {
    setStarting(true);
    setError(null);
    const err = await newGame({ players: o.players, lexicon: o.lexicon, tiles, variant: o.variant, challenge: o.challenge });
    setStarting(false);
    if (err === undefined) return; // the game shown kept: the dialog stays
    if (err) {
      setError(err);
      return;
    }
    setNewGameOptions(new NewGameOptions({ players: [...o.players], lexicon: o.lexicon, variant: o.variant, challenge: o.challenge }));
    // A lexicon other than the default becomes it (it is on disk now):
    // positions and games without one, and the shell, use the last played.
    // OMGNums plays none.
    if (!omg && lexica.length && o.lexicon !== lexica[0]) GameService.SetDefaultLexicon(o.lexicon).catch(() => {});
    setStarted(true);
    onClose();
  };

  const player = (i: 0 | 1, name: string) => {
    const players: [string, string] = [...o.players];
    players[i] = name;
    setO({ ...o, players });
  };

  return (
    // Started, the focus goes to the new game's rack (Turn), not back to
    // the button that opened this.
    <Modal opened={opened} onClose={onClose} title="New game" centered returnFocus={!started}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          start();
        }}
      >
        <Stack gap="sm">
          <Group gap="xs" align="flex-end" wrap="nowrap">
            <TextInput style={{ flex: 1 }} label="First player" value={o.players[0]} onChange={(e) => player(0, e.currentTarget.value)} data-autofocus />
            <Tooltip label="Swap the first and second players">
              <ActionIcon variant="default" size="lg" mb={1} onClick={() => setO({ ...o, players: [o.players[1], o.players[0]] })} aria-label="Swap">
                <IconArrowsLeftRight size={16} />
              </ActionIcon>
            </Tooltip>
            <TextInput style={{ flex: 1 }} label="Second player" value={o.players[1]} onChange={(e) => player(1, e.currentTarget.value)} />
          </Group>
          {/* A Select, searchable: an Autocomplete's list holds only what
              matches its text, which is the lexicon chosen. */}
          {!omg && (
            <Select
              label="Lexicon"
              description={isWeb ? "Fetched the first time it is used" : "Downloaded if it isn't on this computer yet"}
              data={!o.lexicon || lexica.includes(o.lexicon) ? lexica : [o.lexicon, ...lexica]}
              value={o.lexicon || null}
              onChange={(v) => v && setO({ ...o, lexicon: v })}
              searchable
              allowDeselect={false}
              nothingFoundMessage="No such lexicon"
              maxDropdownHeight={240}
              comboboxProps={{ floatingStrategy: "fixed" }}
            />
          )}
          {asks && (
            <TilesSelect
              label="Tiles"
              description={`Macondo doesn't know ${o.lexicon}: pick the tiles it plays with. It remembers them.`}
              value={tiles}
              onChange={(t) => setSaid({ ...said, [o.lexicon]: t })}
            />
          )}
          <Select label="Challenge rule" data={rules} value={o.challenge} onChange={(v) => v && setO({ ...o, challenge: v })} allowDeselect={false} />
          <Select
            label="Variant"
            description={omg ? "A crossword game of equations: no lexicon, racks of eight, a bingo of eight for 40" : undefined}
            data={variants}
            value={o.variant}
            onChange={(v) => v && setO({ ...o, variant: v, challenge: v === "omgnums" ? "double" : o.challenge })}
            allowDeselect={false}
          />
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
