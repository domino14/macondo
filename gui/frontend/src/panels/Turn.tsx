import { useEffect, useRef, useState } from "react";
import { Button, Group, Paper, Text, TextInput, Textarea } from "@mantine/core";
import { useApp } from "../store";
import { guide } from "../guide/targets";
import { ChallengeDialog, TimePenalties } from "./Challenge";
import { isPhone } from "../phone";
import { splitRack, tileKeysNote, typedTiles, without } from "../tiles";
import { editLocked } from "../limits";

// The turn shown, to edit: the rack of the player on turn, and the moves
// other than a play (a play is typed on the board).
export function Turn() {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  const { setRack, pass, exchange, setSwap } = useApp.getState();
  const pos = game?.positions[turn];
  const [rack, setRackText] = useState("");
  const swap = useApp((s) => s.swap);
  const [challenging, setChallenging] = useState(false);
  useEffect(() => {
    setRackText(without(pos?.rack ?? "", pos?.drawn ?? ""));
    setSwap(null);
  }, [pos?.rack, pos?.drawn, turn, game]);
  // A new game, or a move just made: the rack is typed next (selected,
  // so that typing replaces one the game dealt). With none to type (the
  // game over), the wish goes, not to take the focus later.
  const rackInput = useRef<HTMLInputElement>(null);
  const focusRack = useApp((s) => s.focusRack);
  useEffect(() => {
    if (!focusRack) return;
    rackInput.current?.focus();
    rackInput.current?.select();
    useApp.getState().rackFocused();
  });
  if (!game || !pos) return null;
  const who = game.players[pos.onTurn] ?? `Player ${pos.onTurn + 1}`;
  if (pos.waiting) return <FinalPass onChallenge={() => setChallenging(true)} challenging={challenging} onClose={() => setChallenging(false)} />;
  if (!pos.playing) {
    return (
      <Paper withBorder p="xs">
        <Text size="sm" c="dimmed">
          The game is over here. Go back to a turn to play something else from it.
        </Text>
        <TimePenalties game={game} />
      </Paper>
    );
  }
  const prev = turn > 0 ? game.turns[turn - 1] : null;
  const here = game.turns[turn];
  const keys = tileKeysNote(game.alphabet.map((a) => a.letter));
  const after = game.turns.length - turn - 1;
  const challenged = prev?.kind === "play" ? word(prev.move.split(" ")[0], pos.tiles ?? []) : "";
  // No rack to set: the game's owner refuses it, or it's the other
  // player's turn in a game shown to one player (their rack hidden).
  const rackSettable = !editLocked(game, "rack") && !(pos.held && !pos.rack);
  return (
    <Paper {...guide("turn-panel")} withBorder p="xs">
      <Text size="sm" mb={6}>
        <b>{who}</b> to play.{" "}
        {isPhone
          ? "Tap a square, then the tiles on your rack; tap the square again to turn the arrow. Submit plays."
          : game.variant === "omgnums"
            ? "Click a square and type an equation: - * / for − × ÷, [ and two digits for 10 to 20 (or 1, 3 for a 13 on the rack); a blank for what the rack lacks, Enter plays."
            : "Click a square and type a word; Shift with a letter (or Blank) for a blank, Enter plays."}
        {!isPhone && keys && ` ${keys}.`}
      </Text>
      {here && (
        <Text size="sm" c="dimmed" mb={6}>
          Played here: <span style={{ fontFamily: "monospace" }}>{here.move}</span> ({here.score > 0 ? "+" : ""}
          {here.score}). Another move here starts a variation; this line stays{after > 0 ? `, with the ${after} turn${after > 1 ? "s" : ""} after it` : ""}.
        </Text>
      )}
      <Note turn={turn} note={here?.note} />
      {rackSettable && (
        <form
          {...guide("rack")}
          onSubmit={(e) => {
            e.preventDefault();
            setRack(pos.onTurn, rack);
          }}
        >
          <Group gap="xs" wrap="nowrap">
            <TextInput
              size="xs"
              style={{ flex: 1 }}
              ref={rackInput}
              aria-label="Rack"
              placeholder="Not known: type it, or just play"
              value={rack}
              onChange={(e) => setRackText(typedTiles(e.currentTarget.value, game.variant === "omgnums"))}
              // Tiles spaced out in monospace; the placeholder, a sentence, as text.
              styles={{ input: rack ? { fontFamily: "monospace", letterSpacing: 2 } : undefined }}
            />
            <Button size="xs" variant="default" type="submit" disabled={!!busy || rack === without(pos.rack ?? "", pos.drawn ?? "")}>
              Set rack
            </Button>
          </Group>
        </form>
      )}
      <Group {...guide("other-moves")} gap="xs" mt={6}>
        <Button size="xs" variant="default" onClick={pass} disabled={!!busy}>
          Pass
        </Button>
        {swap === null ? (
          <Button size="xs" variant="default" onClick={() => setSwap("")} disabled={!!busy}>
            Exchange…
          </Button>
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (swap) exchange(swap);
            }}
          >
            <Group gap={4} wrap="nowrap">
              <TextInput
                size="xs"
                w={110}
                autoFocus={!isPhone}
                inputMode={isPhone ? "none" : undefined}
                aria-label="Tiles to exchange"
                placeholder={isPhone ? "Tap rack tiles" : "Tiles"}
                value={swap}
                onChange={(e) => setSwap(typedTiles(e.currentTarget.value, game.variant === "omgnums"))}
                onKeyDown={(e) => e.key === "Escape" && setSwap(null)}
              />
              <Button size="xs" type="submit" disabled={!swap || !!busy}>
                Exchange
              </Button>
              {isPhone && (
                <Button size="xs" variant="default" onClick={() => setSwap(null)}>
                  Cancel
                </Button>
              )}
            </Group>
          </form>
        )}
        {game.challenge !== "void" && (
          <Button size="xs" variant="default" onClick={() => setChallenging(true)} disabled={!!busy || prev?.kind !== "play"}>
            Challenge {challenged}…
          </Button>
        )}
      </Group>
      <ChallengeDialog opened={challenging} onClose={() => setChallenging(false)} />
    </Paper>
  );
}

// The turn after a player went out: the other can challenge the play, or
// let it stand (the final pass), which ends the game and counts their
// tiles to the one who went out.
function FinalPass({ onChallenge, challenging, onClose }: { onChallenge: () => void; challenging: boolean; onClose: () => void }) {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  const pass = useApp((s) => s.pass);
  const pos = game?.positions[turn];
  if (!game || !pos) return null;
  const name = (p: number) => game.players[p] ?? `Player ${p + 1}`;
  const who = name(pos.onTurn);
  const out = name(1 - pos.onTurn);
  const prev = turn > 0 ? game.turns[turn - 1] : null;
  const here = game.turns[turn];
  const played = prev?.kind === "play" ? word(prev.move.split(" ")[0], pos.tiles ?? []) : "";
  const scores = new Map(game.alphabet.map((a) => [a.letter, a.score]));
  const rack = pos.rack ?? "";
  const tiles = splitRack(rack).reduce((n, l) => n + (scores.get(l) ?? 0), 0);
  // Letting it stand here again would be the move the line has.
  const stood = here?.kind === "pass" || here?.kind === "end";
  const after = game.turns.length - turn - 1;
  return (
    <Paper {...guide("turn-panel")} withBorder p="xs">
      <Text size="sm" mb={6}>
        <b>{out}</b> went out{played && ` with ${played}`}. <b>{who}</b> can challenge it, or let it stand: the game ends, and{" "}
        {game.transferred ? (
          <>
            {out} gains the tiles left on {who}'s rack{rack && <span style={{ fontFamily: "monospace" }}> {rack}</span>} (+{tiles}), which {who} loses
            (−{tiles}).
          </>
        ) : (
          <>
            {out} gets twice the tiles left on {who}'s rack{rack && <span style={{ fontFamily: "monospace" }}> {rack}</span>} (+{2 * tiles}).
          </>
        )}
      </Text>
      {here && (
        <Text size="sm" c="dimmed" mb={6}>
          Played here: <span style={{ fontFamily: "monospace" }}>{here.move}</span> ({here.score > 0 ? "+" : ""}
          {here.score}).{" "}
          {stood ? "The play stood." : `Another move here starts a variation; this line stays${after > 0 ? `, with the ${after} turn${after > 1 ? "s" : ""} after it` : ""}.`}
        </Text>
      )}
      <Note turn={turn} note={here?.note} />
      <Group {...guide("other-moves")} gap="xs">
        <Button size="xs" variant="default" onClick={pass} disabled={!!busy || stood}>
          Let it stand
        </Button>
        {game.challenge !== "void" && (
          <Button size="xs" variant="default" onClick={onChallenge} disabled={!!busy || prev?.kind !== "play"}>
            Challenge {played}…
          </Button>
        )}
      </Group>
      <ChallengeDialog opened={challenging} onClose={onClose} />
    </Paper>
  );
}

// The word a play made, read off the board: from its first square
// ("8G" across, "G8" down) to the first empty square.
function word(coords: string, tiles: { row: number; col: number; letter: string }[]): string {
  const across = /^\d/.test(coords);
  const m = across ? coords.match(/^(\d+)([A-Z])$/) : coords.match(/^([A-Z])(\d+)$/);
  if (!m) return "";
  let row = Number(across ? m[1] : m[2]) - 1;
  let col = (across ? m[2] : m[1]).charCodeAt(0) - 65;
  const at = new Map(tiles.map((t) => [`${t.row},${t.col}`, t.letter.toUpperCase()]));
  let w = "";
  for (let l = at.get(`${row},${col}`); l; l = at.get(`${row},${col}`)) {
    w += l;
    if (across) col++;
    else row++;
  }
  return w;
}

// The note on the move made from here, to write or change; saved with
// the game (a GCG keeps it). With no move made here yet (note undefined),
// a draft, kept for the move to come and saved on it when it's made.
function Note({ turn, note }: { turn: number; note?: string }) {
  const setNote = useApp((s) => s.setNote);
  const busy = useApp((s) => s.busy);
  const line = useApp((s) => s.game?.line);
  const draft = useApp((s) => s.noteDraft);
  const setNoteDraft = useApp((s) => s.setNoteDraft);
  const drafting = note === undefined;
  const drafted = drafting && draft && draft.line === line && draft.turn === turn ? draft.text : "";
  const [text, setText] = useState(note ?? "");
  useEffect(() => setText(note ?? ""), [note, turn]);
  const changed = !drafting && text.trim() !== (note ?? "").trim();
  return (
    <Group {...guide("note")} gap="xs" align="flex-end" wrap="nowrap" mb={6}>
      <Textarea
        size="xs"
        style={{ flex: 1 }}
        autosize
        minRows={2}
        maxRows={6}
        // Words of the game (plays, racks) aren't English: no correcting.
        spellCheck={false}
        autoCorrect="off"
        autoCapitalize="off"
        aria-label={drafting ? "Note on the move made here" : "Note on this move"}
        placeholder={drafting ? "A note on the move you make here: it's saved with the move" : "A note on this move"}
        value={drafting ? drafted : text}
        onChange={(e) => (drafting ? setNoteDraft(e.currentTarget.value) : setText(e.currentTarget.value))}
        onKeyDown={(e) => {
          // Ctrl+Enter saves; Enter alone makes a new line.
          if (!drafting && e.key === "Enter" && (e.ctrlKey || e.metaKey) && changed) setNote(turn, text);
          // Esc undoes changes to a note; it leaves a draft as it is.
          if (e.key === "Escape") {
            if (drafting) e.currentTarget.blur();
            else setText(note ?? "");
          }
          e.stopPropagation();
        }}
      />
      {changed && (
        <Button size="xs" variant="default" onClick={() => setNote(turn, text)} disabled={!!busy}>
          Save note
        </Button>
      )}
    </Group>
  );
}
