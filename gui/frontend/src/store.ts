import { create } from "zustand";
import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import type { GameView, GenMove } from "../bindings/github.com/domino14/macondo/gui/models";

export type View = "top" | "3d";
export type BoardStyle = "minimal" | "classic";

// The board's look, remembered on this computer.
type Look = { style: BoardStyle; tileColor: string; boardColor: string };
const lookKey = "macondo.board.look";
function savedLook(): Look {
  const d: Look = { style: "classic", tileColor: "orange", boardColor: "jade" };
  try {
    return { ...d, ...JSON.parse(localStorage.getItem(lookKey) ?? "{}") };
  } catch {
    return d;
  }
}
function saveLook(l: Look) {
  try {
    localStorage.setItem(lookKey, JSON.stringify(l));
  } catch {
    // Not remembered; the look still applies.
  }
}

type State = {
  game: GameView | null;
  // The position shown: how many of the game's turns have been played.
  turn: number;
  moves: GenMove[];
  movesTurn: number | null;
  selected: number | null;
  view: View;
  look: Look;
  busy: string | null;
  error: string | null;

  load: (source: string) => Promise<void>;
  openFile: () => Promise<void>;
  setTurn: (turn: number) => void;
  step: (delta: number) => void;
  genMoves: () => Promise<void>;
  select: (i: number | null) => void;
  toggleView: () => void;
  setLook: (l: Partial<Look>) => void;
  clearError: () => void;
};

export const useApp = create<State>((set, get) => ({
  game: null,
  turn: 0,
  moves: [],
  movesTurn: null,
  selected: null,
  view: "top",
  look: savedLook(),
  busy: null,
  error: null,

  load: async (source) => {
    set({ busy: "Loading " + source, error: null });
    try {
      const game = await GameService.Load(source);
      set({ game, turn: game ? game.positions.length - 1 : 0, moves: [], movesTurn: null, selected: null });
    } catch (e) {
      set({ error: message(e) });
    } finally {
      set({ busy: null });
    }
  },

  openFile: async () => {
    try {
      const path = await GameService.OpenFile();
      if (path) await get().load(path);
    } catch (e) {
      set({ error: message(e) });
    }
  },

  setTurn: (turn) => {
    const g = get().game;
    if (!g) return;
    const t = Math.max(0, Math.min(turn, g.positions.length - 1));
    if (t !== get().turn) set({ turn: t, moves: [], movesTurn: null, selected: null });
  },

  step: (delta) => get().setTurn(get().turn + delta),

  genMoves: async () => {
    const { game, turn, busy } = get();
    if (!game || busy) return;
    set({ busy: "Generating moves", error: null });
    try {
      const moves = await GameService.Moves(turn, 40);
      if (get().turn === turn) set({ moves, movesTurn: turn, selected: null });
    } catch (e) {
      set({ error: message(e) });
    } finally {
      set({ busy: null });
    }
  },

  select: (i) => set({ selected: i }),
  toggleView: () => set({ view: get().view === "top" ? "3d" : "top" }),
  setLook: (l) => {
    const look = { ...get().look, ...l };
    saveLook(look);
    set({ look });
  },
  clearError: () => set({ error: null }),
}));

// A failed call's reason, without the "RuntimeError:" the runtime puts
// before errors from Go.
function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
