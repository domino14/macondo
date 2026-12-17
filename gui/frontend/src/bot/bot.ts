// Playing the computer (gui/bot.go): who it plays, and its moves, made as
// soon as it's on turn at the end of its game. Kept here, beside the app's
// store, which knows nothing of it but the game views it adopts. A game
// against the computer is shown in mode play (GameView.mode) while it's
// on; once it's over it's an ordinary game. A lab (labs.ts): nothing here
// shows unless play is on.
import { create } from "zustand";
import { Events } from "@wailsio/runtime";
import { BotGame } from "../../bindings/events";
import { BotService, GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { BotPlayer, GameView, NewGameOptions } from "../../bindings/github.com/domino14/macondo/gui/models";
import { isWeb } from "../phone";
import { useApp } from "../store";

type Bot = {
  // active: the open game is against the computer, which plays seat at
  // level (thinking for seconds a move, at the best); thinking while it
  // does. finished: the game the computer played has just ended (its
  // players and its number of turns then), until another is shown.
  active: boolean;
  finished: { players: string; turns: number } | null;
  seat: number;
  level: string;
  seconds: number;
  // hints: the player can generate moves and sim on their turns.
  hints: boolean;
  // minutes: each player's time on the game's clock, 0 for none.
  minutes: number;
  thinking: boolean;
  error: string | null;
  // dialog: the Play the computer dialog is open.
  dialog: boolean;
};

export const useBot = create<Bot>(() => ({ active: false, finished: null, seat: 1, level: "best", seconds: 10, hints: false, minutes: 0, thinking: false, error: null, dialog: false }));

// usePlaying: a game against the computer is on (not over), shown for
// playing it (PlayPanel) rather than analyzing.
export function usePlaying(): boolean {
  return useApp((s) => s.game?.mode === "play");
}

function playing(): boolean {
  return useApp.getState().game?.mode === "play";
}

function over(game: GameView): boolean {
  const end = game.positions[game.positions.length - 1];
  return !!end && !end.playing && !end.waiting;
}

const thinkingLabel = "The computer is thinking";

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

// startBotGame starts a game (as the New game dialog does) with the
// computer playing as player says: why it couldn't, null, or undefined if the user
// kept the game shown.
export async function startBotGame(o: NewGameOptions, player: BotPlayer): Promise<string | null | undefined> {
  // The game is the computer's from its first view, so that its rack
  // never shows (Expect).
  try {
    await BotService.Expect(player);
  } catch (e) {
    return message(e);
  }
  const err = await useApp.getState().newGame(o);
  if (err !== null) {
    await BotService.CancelStart().catch(() => {});
    return err;
  }
  // The new game has replaced the one before. A move the computer is
  // still making belongs to the game before, and so does a move that
  // failed, maybe stopped while the new game was being made.
  gameNo++;
  failedAt = null;
  useBot.setState({ error: null });
  await refresh();
  // Its move, if it goes first (the game was shown before it was known
  // to be the computer's here).
  void maybeMove();
  return null;
}

// leave makes the game an ordinary one: no one plays for the computer.
export async function leave() {
  await BotService.Leave();
  useBot.setState({ active: false, thinking: false, error: null });
  // Its racks show now: the game as it is.
  const shown = useApp.getState().game;
  if (!shown) return;
  try {
    const game = await GameService.SwitchLine(shown.line);
    if (game) useApp.getState().adopt(game);
  } catch (e) {
    useApp.setState({ error: message(e) });
  }
}

// stop stops the computer thinking: it doesn't move until asked (play).
export function stop() {
  BotService.Stop().catch(() => {});
}

// play asks the computer to move, if it's on turn at the end of its game.
export function play() {
  useBot.setState({ error: null });
  void maybeMove(true);
}

// refresh reads whether the open game is the computer's.
async function refresh() {
  try {
    const st = await BotService.State();
    useBot.setState({ active: st.active, seat: st.seat, level: st.level, seconds: st.seconds || useBot.getState().seconds, hints: st.hints, minutes: st.minutes, thinking: st.thinking });
  } catch {
    useBot.setState({ active: false });
  }
}

function botsTurn(game: GameView | null): number | null {
  if (!game) return null;
  const end = game.positions.length - 1;
  const pos = game.positions[end];
  const { active, seat } = useBot.getState();
  if (!active || !pos || !(pos.playing || pos.waiting) || pos.onTurn !== seat) return null;
  return end;
}

// maybeMove makes the computer's move where it's on turn; after an error,
// only when asked again (again). failedAt is the line and turn of the
// last move that failed. gameNo counts the games started here, so that a
// move that returns after another game replaced its own is ignored. moving counts
// the moves not yet returned: a new move waits for them, and the last one
// to return tries again for the game shown.
let failedAt: string | null = null;
let gameNo = 0;
let moving = 0;
async function maybeMove(again = false) {
  await refresh();
  const game = useApp.getState().game;
  const turn = botsTurn(game);
  if (turn === null || useBot.getState().thinking || moving > 0) return;
  const key = `${game?.line}:${turn}`;
  if (!again && failedAt === key) return;
  const mine = gameNo;
  moving++;
  useBot.setState({ thinking: true, error: null });
  useApp.setState({ busy: thinkingLabel });
  try {
    const after = await BotService.Move(turn);
    if (mine !== gameNo) return;
    failedAt = null;
    if (after) useApp.getState().adopt(after);
  } catch (e) {
    if (mine !== gameNo) return;
    failedAt = key;
    useBot.setState({ error: message(e) });
  } finally {
    moving--;
    useBot.setState({ thinking: false });
    if (useApp.getState().busy === thinkingLabel) useApp.setState({ busy: null });
    // The game shown is a newer one, whose move this one held up.
    if (mine !== gameNo) void maybeMove();
  }
}

// Each game shown: the computer's move, if it's on turn. Later, so that
// the edit that showed the game is done with (it clears busy).
if (!isWeb) {
  // A game lost on time, ended by its clock (botclock.go).
  Events.On(BotGame, (e) => useApp.getState().adopt(e.data));
  useApp.subscribe((s, prev) => {
    if (s.game !== prev.game) {
      setTimeout(() => void maybeMove(), 0);
      // The game the computer played just ended: its result is shown
      // (GameOver) until another game is.
      const players = s.game?.players.join("\n") ?? "";
      const f = useBot.getState().finished;
      if (prev.game?.mode === "play" && s.game && s.game.mode !== "play" && over(s.game)) {
        useBot.setState({ finished: { players, turns: s.game.turns.length } });
        void refresh();
      } else if (f && (!s.game || s.game.mode === "play" || f.players !== players || f.turns !== s.game.turns.length)) {
        useBot.setState({ finished: null });
      }
    }
    // No analysis of the game while it's on (the panels that start one are
    // hidden; the menu's Analyze game is answered here).
    if (s.analysisOpen && !prev.analysisOpen && playing()) {
      useApp.setState({ analysisOpen: false, error: "No analysis while you play the computer: the game is analyzed once it's over." });
    }
  });
}
