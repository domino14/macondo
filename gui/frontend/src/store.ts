import { create } from "zustand";
import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import type { GameView, GenMove } from "../bindings/github.com/domino14/macondo/gui/models";

export type View = "top" | "3d";

type State = {
  game: GameView | null;
  // The position shown: how many of the game's turns have been played.
  turn: number;
  moves: GenMove[];
  movesTurn: number | null;
  selected: number | null;
  view: View;
  busy: string | null;
  error: string | null;

  load: (source: string) => Promise<void>;
  openFile: () => Promise<void>;
  setTurn: (turn: number) => void;
  step: (delta: number) => void;
  genMoves: () => Promise<void>;
  select: (i: number | null) => void;
  toggleView: () => void;
  clearError: () => void;
};

export const useApp = create<State>((set, get) => ({
  game: null,
  turn: 0,
  moves: [],
  movesTurn: null,
  selected: null,
  view: "top",
  busy: null,
  error: null,

  load: async (source) => {
    set({ busy: "Loading " + source, error: null });
    try {
      const game = await GameService.Load(source);
      set({ game, turn: game ? game.positions.length - 1 : 0, moves: [], movesTurn: null, selected: null });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ busy: null });
    }
  },

  openFile: async () => {
    try {
      const path = await GameService.OpenFile();
      if (path) await get().load(path);
    } catch (e) {
      set({ error: String(e) });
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
      set({ error: String(e) });
    } finally {
      set({ busy: null });
    }
  },

  select: (i) => set({ selected: i }),
  toggleView: () => set({ view: get().view === "top" ? "3d" : "top" }),
  clearError: () => set({ error: null }),
}));
