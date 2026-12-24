// The app's right-hand side while a game against the computer is on, in
// place of the moves and the searches: whose turn it is, what the computer
// played, and the moves other than a play (Pass, Exchange, Challenge). The
// game is analyzed once it's over, the usual panels back.
import { useState } from "react";
import { Alert, Button, Group, Loader, Paper, Stack, Text, TextInput } from "@mantine/core";
import { IconPlayerStop, IconRefresh } from "@tabler/icons-react";
import { useApp } from "../store";
import { Players } from "../panels/Players";
import { Scorecard } from "../panels/Scorecard";
import { Unseen } from "../panels/Unseen";
import { ChallengeDialog } from "../panels/Challenge";
import { PlayCard } from "../panels/PlayCard";
import { play, stop, useBot } from "./bot";
import { isPhone } from "../phone";
import { Moves } from "../panels/Moves";
import { Clocks } from "./Clocks";

const mono = { fontFamily: "monospace" };

// PlayPanel: wide, the players, scorecard and unseen tiles are at the
// left already (the app's navbar); else they're here too.
// With hints, the moves panel too, of the player's turns (the game's
// limits hold it to them).
export function PlayPanel({ wide }: { wide: boolean }) {
  const game = useApp((s) => s.game);
  const hints = useBot((s) => s.hints);
  if (!game) return null;
  return (
    <>
      {!wide && <Players />}
      <Clocks />
      <TurnCard />
      <PlayCard />
      {hints && (
        <div style={{ flex: 2, minHeight: 240 }}>
          <Moves />
        </div>
      )}
      {!wide && (
        <div style={{ flex: 1, minHeight: 120 }}>
          <Scorecard />
        </div>
      )}
      {!wide && <Unseen />}
    </>
  );
}

function TurnCard() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  const swap = useApp((s) => s.swap);
  const { pass, exchange, setSwap, setTurn } = useApp.getState();
  const { seat, thinking, error } = useBot();
  const [challenging, setChallenging] = useState(false);
  const end = game.positions.length - 1;
  const pos = game.positions[end];
  const name = (p: number) => game.players[p] ?? `Player ${p + 1}`;
  const bot = name(seat);
  const last = game.turns[game.turns.length - 1];
  const botsLast = [...game.turns].reverse().find((t) => t.player === seat);

  if (turn !== end) {
    return (
      <Paper withBorder p="xs">
        <Text size="sm" mb={6}>
          You're looking at move {turn + 1} of the game.
        </Text>
        <Button size="xs" onClick={() => setTurn(Number.MAX_SAFE_INTEGER)}>
          Back to the game
        </Button>
      </Paper>
    );
  }

  if (pos.onTurn === seat) {
    return (
      <Paper withBorder p="xs">
        {thinking ? (
          <Stack gap={6}>
            <Group gap="xs" justify="space-between" wrap="nowrap">
              <Group gap="xs" wrap="nowrap">
                <Loader size="xs" />
                <Text size="sm">
                  <b>{bot}</b> is thinking…
                </Text>
              </Group>
              <Button size="xs" variant="default" leftSection={<IconPlayerStop size={14} />} onClick={stop}>
                Stop
              </Button>
            </Group>
            <Text size="xs" c="dimmed">
              Meanwhile you can shuffle your rack and try plays on the board.
            </Text>
          </Stack>
        ) : (
          <Stack gap={6}>
            <Text size="sm">
              <b>{bot}</b> to play{error ? "" : ", stopped"}.
            </Text>
            {error && (
              <Alert color="red" p="xs">
                {error}
              </Alert>
            )}
            <Group>
              <Button size="xs" leftSection={<IconRefresh size={14} />} onClick={play}>
                {bot}'s move
              </Button>
            </Group>
          </Stack>
        )}
      </Paper>
    );
  }

  // The player's turn.
  const challengeable = game.challenge !== "void" && last?.player === seat && last.kind === "play";
  return (
    <Paper withBorder p="xs">
      <Stack gap={6}>
        {botsLast && (
          <Text size="sm">
            <b>{bot}</b> {botsLast.kind === "play" ? "played" : botsLast.kind === "exchange" ? "exchanged" : botsLast.kind === "pass" ? "passed" : "had"}{" "}
            {botsLast.kind !== "pass" && <span style={mono}>{botsLast.move}</span>}
            {botsLast.kind === "play" && ` for ${botsLast.score}`}
            {botsLast.bingo && ", a bingo"}.
          </Text>
        )}
        {pos.waiting ? (
          <>
            <Text size="sm">
              <b>{bot}</b> went out. {challengeable ? "Challenge the play, or let it stand: " : "Let it stand: "}the game ends, and {bot} gets twice the tiles left on your rack.
            </Text>
            <Group gap="xs">
              {challengeable && (
                <Button size="xs" variant="default" onClick={() => setChallenging(true)} disabled={!!busy}>
                  Challenge…
                </Button>
              )}
              <Button size="xs" onClick={pass} disabled={!!busy}>
                Let it stand
              </Button>
            </Group>
          </>
        ) : (
          <>
            <Text size="sm">
              <b>Your turn.</b>{" "}
              {isPhone
                ? "Tap a square, then the tiles on your rack; tap the square again to turn the arrow. Submit plays."
                : "Click a square and type a word (Shift for a blank); Enter plays."}
            </Text>
            <Group gap="xs">
              <Button size="xs" variant="default" onClick={pass} disabled={!!busy}>
                Pass
              </Button>
              {swap === null ? (
                <Button size="xs" variant="default" onClick={() => setSwap("")} disabled={!!busy || pos.inBag < 7}>
                  Exchange…
                </Button>
              ) : (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (swap) void exchange(swap);
                  }}
                >
                  <Group gap={4} wrap="nowrap">
                    <TextInput
                      size="xs"
                      w={110}
                      autoFocus
                      aria-label="Tiles to exchange"
                      placeholder="Tiles"
                      value={swap}
                      onChange={(e) => setSwap(e.currentTarget.value.toUpperCase())}
                      onKeyDown={(e) => e.key === "Escape" && setSwap(null)}
                    />
                    <Button size="xs" type="submit" disabled={!swap || !!busy}>
                      Exchange
                    </Button>
                  </Group>
                </form>
              )}
              {challengeable && (
                <Button size="xs" variant="default" onClick={() => setChallenging(true)} disabled={!!busy}>
                  Challenge…
                </Button>
              )}
            </Group>
            <Text size="xs" c="dimmed">
              {pos.inBag} in the bag.
            </Text>
          </>
        )}
      </Stack>
      <ChallengeDialog opened={challenging} onClose={() => setChallenging(false)} />
    </Paper>
  );
}

// GameOver: the result, when a game against the computer has just ended,
// over the usual panels (shown again).
export function GameOver() {
  const game = useApp((s) => s.game);
  const finished = useBot((s) => s.finished);
  const openAnalysis = useApp((s) => s.openAnalysis);
  if (!game || !finished) return null;
  const end = game.positions[game.positions.length - 1];
  if (end.playing || end.waiting) return null;
  const [a, b] = end.scores;
  const name = (p: number) => game.players[p] ?? `Player ${p + 1}`;
  const lost = game.lostOnTime;
  const result =
    lost !== null && lost !== undefined
      ? `${name(1 - lost)} wins: ${name(lost)} lost on time (${end.scores[0]}–${end.scores[1]}).`
      : a === b
        ? `A tie, ${a}–${b}.`
        : `${name(a > b ? 0 : 1)} wins, ${Math.max(a, b)}–${Math.min(a, b)}.`;
  return (
    <Alert color="teal" p="xs" title="Game over" withCloseButton onClose={() => useBot.setState({ finished: null })}>
      <Stack gap={6}>
        <Text size="sm">{result} The computer's racks are shown now.</Text>
        <Group gap="xs">
          <Button size="xs" onClick={() => openAnalysis(true)}>
            Analyze the game
          </Button>
          <Button size="xs" variant="default" onClick={() => useBot.setState({ dialog: true })}>
            Play again
          </Button>
        </Group>
      </Stack>
    </Alert>
  );
}
