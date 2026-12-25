import { useMemo } from "react";
import { Button, Group, Paper, Text, Tooltip } from "@mantine/core";
import { IconPin } from "@tabler/icons-react";
import { grid, leave, play, score } from "../editor/placement";
import { usePicks } from "../picks";
import { rackToPlay, useApp, waitsForComputer } from "../store";
import { isMac } from "../phone";
import { splitRack } from "../tiles";
import { guide } from "../guide/targets";

// The play about to be made: the one being placed on the board, or the
// move picked in a list (a move list, a sim, an analysis); what it scores
// and, simmed, its chances; and Submit, Pin and Cancel (Enter,
// Shift+Enter and Esc do the same); placing one, Blank, which asks for the
// blank's letter (as Shift with it does, for keyboards that don't say). In the right panel, over the moves,
// and atop a panel that covers it and picks plays (the game's analysis,
// the pre-endgame's explorer). Nothing while there's no play.

// usePlacing is the play being placed on the board, and its score: null
// with no tile placed; its play null while the tiles placed aren't one, or
// one dropped is still asked its letter.
export function usePlacing() {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const arrow = useApp((s) => s.arrow);
  const placed = useApp((s) => s.placed);
  const asking = useApp((s) => !!s.blankFor && !!s.blankAt);
  const pos = game?.positions[turn];
  const scores = useMemo(() => new Map((game?.alphabet ?? []).map((a) => [a.letter, a.score])), [game]);
  return useMemo(() => {
    if (!game || !pos || (placed.length === 0 && !asking)) return null;
    if (asking) return { play: null, score: null };
    const g = grid(pos.tiles ?? [], game.dim);
    const p = play(g, placed, arrow?.down ?? false);
    const bingo = game.bingoTiles ? { tiles: game.bingoTiles, bonus: game.bingoBonus } : undefined;
    return { play: p, score: p ? score(g, placed, p, game.bonuses, scores, bingo) : null };
  }, [game, pos, arrow, placed, asking, scores]);
}

export function PlayCard({ style }: { style?: React.CSSProperties } = {}) {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const arrow = useApp((s) => s.arrow);
  const placed = useApp((s) => s.placed);
  const selected = useApp((s) => s.selected);
  const busy = useApp((s) => s.busy);
  const sim = useApp((s) => s.sim);
  const { commitPlay, cancelPlay, commitMove, select, pinPicks, pinPlay, clickRackTile } = useApp.getState();
  const placing = usePlacing();
  const picks = usePicks();
  if (!game) return null;
  const pos = game.positions[turn];
  const picked = !arrow ? selected : null;
  // Several moves can be pinned, not made.
  const several = !!picked && picks.length > 1;
  if (!picked && !arrow && !placing) return null;
  const simmed = picked && sim && sim.line === game.line && sim.turn === turn ? sim.plays.find((p) => p.move.move === picked.move) : undefined;

  let what;
  if (several) {
    what = (
      <Text size="sm">
        <b>{picks.length} plays picked</b>
      </Text>
    );
  } else if (picked) {
    what = (
      <Text size="sm">
        <b style={{ fontFamily: "monospace", whiteSpace: "nowrap" }}>{picked.move.trim()}</b> · {picked.score} ·{" "}
        {simmed ? `${simmed.win.toFixed(1)}% to win` : `equity ${picked.equity.toFixed(1)}`}
      </Text>
    );
  } else if (placing?.play) {
    what = (
      <Text size="sm">
        <b style={{ fontFamily: "monospace", whiteSpace: "nowrap" }}>
          {placing.play.coords} {placing.play.word}
        </b>{" "}
        · {placing.score}
      </Text>
    );
  } else if (placing) {
    what = (
      <Text size="sm" c="orange">
        Not a play yet
      </Text>
    );
  } else {
    what = (
      <Text size="sm" c="dimmed">
        Type a word {arrow!.down ? "down" : "across"}, or click your tiles one at a time; click the arrow to turn it
      </Text>
    );
  }
  // A rack known whole, with no blank left on it, has none to play.
  const { rack, drawn } = rackToPlay(game, pos);
  const noBlank = !!rack && !drawn && !splitRack(leave(rack, placed)).includes("?");
  // On the computer's turn a play is only tried, for the next.
  const waits = waitsForComputer(game, pos);
  const canPlay = !waits && (picked ? true : !!placing?.play);
  return (
    <Paper {...guide("play-bar")} style={style} withBorder px="sm" py={6} bg="var(--mantine-color-default-hover)">
      <Group gap="xs" justify="space-between" wrap="wrap" style={{ rowGap: 6 }}>
        <div style={{ flex: "1 1 130px", minWidth: 0 }}>{what}</div>
        <Group gap={6} wrap="nowrap">
          <Tooltip label={waits ? "On your turn: the computer is to move" : several ? "Pick one play to make it" : "Make this play (Enter)"} openDelay={400}>
            <Button size="xs" onClick={() => (picked ? commitMove(picked) : commitPlay())} disabled={!canPlay || several || !!busy}>
              Submit
            </Button>
          </Tooltip>
          {!picked && (
            <Tooltip label={noBlank ? "No blank on this rack" : "Play a blank here: pick its letter, or type it (Shift with a letter does the same)"} multiline w={260} openDelay={400}>
              <Button size="xs" variant="default" onClick={() => clickRackTile("?")} disabled={noBlank || !arrow}>
                Blank
              </Button>
            </Tooltip>
          )}
          {pos.rack && (
            <Tooltip label={`Keep ${several ? "them" : "it"} among the plays the sim and the pre-endgame always look at (Shift+Enter)${picked ? `. ${isMac ? "⌘" : "Ctrl"}-click more plays to pin them together` : ""}`} multiline w={260} openDelay={400}>
              <Button size="xs" variant="default" leftSection={<IconPin size={14} />} onClick={() => (picked ? pinPicks() : pinPlay())} disabled={!canPlay}>
                Pin{several && ` ${picks.length}`}
              </Button>
            </Tooltip>
          )}
          <Tooltip label="Esc" openDelay={400}>
            <Button size="xs" variant="default" onClick={() => (picked ? select(null) : cancelPlay())}>
              Cancel
            </Button>
          </Tooltip>
        </Group>
      </Group>
    </Paper>
  );
}
