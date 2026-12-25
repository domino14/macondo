import { useEffect, useRef, useState } from "react";
import { Alert, Button, Stack, Text } from "@mantine/core";
import { IconAlertTriangle, IconDownload } from "@tabler/icons-react";
import { Events } from "@wailsio/runtime";
import { Lexicon } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { LeavesInfo } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";

// Said above the moves where the engine lacks the game's leave values,
// with a button to download them: the game loading should have, so there
// was no network, say. Without them equity is just the score, or is valued
// with another lexicon's leaves.
export function LeavesNotice() {
  const game = useApp((s) => s.game);
  const [info, setInfo] = useState<LeavesInfo | null>(null);
  const [fetching, setFetching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The leaves used when last asked, and for which: others for the same
  // game mean the moves listed were valued without them.
  const last = useRef<LeavesInfo | null>(null);
  const take = (l: LeavesInfo) => {
    const was = last.current;
    last.current = l;
    setInfo(l);
    if (was && was.own === l.own && was.using !== l.using) relist();
  };
  const ask = () => GameService.Leaves().then(take, () => setInfo(null));
  useEffect(() => {
    setError(null);
    ask();
  }, [game]);
  // Downloaded from the settings, meanwhile.
  useEffect(
    () =>
      Events.On(Lexicon, (e) => {
        if (e.data.stage === "done") ask();
      }),
    [],
  );
  if (!info || (info.using && !info.missing)) return null;
  const fetch = () => {
    setFetching(true);
    setError(null);
    GameService.FetchLeaves()
      .then(take, (e) => setError(String((e as { message?: string })?.message ?? e)))
      .finally(() => setFetching(false));
  };
  const heuristic = info.variant === "omgnums";
  const name = heuristic ? "OMGNums" : info.lexicon;
  return (
    <Alert color="yellow" p="xs" icon={<IconAlertTriangle size={16} />} style={{ flexShrink: 0 }}>
      <Stack gap={6} align="flex-start">
        <Text size="xs">
          {info.missing ? `The leave values for ${name} aren't on this computer: ` : `There are no leave values for ${name}: `}
          {info.using
            ? `plays are valued with ${info.using}'s instead.`
            : heuristic
              ? "the tiles a play keeps are valued by a rough rule."
              : "plays are valued by score alone, not by the tiles they keep."}
        </Text>
        {info.missing && (
          <Button size="compact-xs" variant="default" leftSection={<IconDownload size={12} />} onClick={fetch} loading={fetching}>
            Download them
          </Button>
        )}
        {error && (
          <Text size="xs" c="red" style={{ wordBreak: "break-word" }}>
            {error}
          </Text>
        )}
      </Stack>
    </Alert>
  );
}

// The moves listed go, valued with other leaves; those of the turn shown
// are listed again, unless a search has the engine (Auto lists them by
// itself, except in a game with limits).
function relist() {
  const s = useApp.getState();
  const here = s.movesTurn !== null && s.movesTurn === s.turn;
  useApp.setState({ moves: [], movesTurn: null });
  const running = s.sim?.running || s.endgame?.running || s.infer?.running || s.peg?.running || s.analysis?.running;
  if (here && (!s.autoMoves || s.game?.limits) && !running) s.genMoves();
}
