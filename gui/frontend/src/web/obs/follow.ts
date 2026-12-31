// The overlay's work: it follows an annotated game through the events
// Woogles sends its OBS sources, and searches the position it's to show, by
// the tiles in the bag: a sim, a pre-endgame with 1 or 2, an endgame with
// none. With 2 the solver can take a minute to have anything to show, so a
// short sim goes first, and stays up until it does. The bar of who's favored
// goes by the same searches.
import { Events } from "@wailsio/runtime";
import { Endgame, Peg, Sim } from "../../../bindings/events";
import { GameService } from "../../../bindings/github.com/domino14/macondo/gui";
import type { EndgameUpdate, GameView, PegUpdate, Position, Settings, SimUpdate } from "../../../bindings/github.com/domino14/macondo/gui/models";
import type { Options } from "./options";
import { endgameResults, moveKey, pegResults, simResults, type Results } from "./results";
import { endgameChances, outcome, pegChances, simChances, type Win } from "./win";

/** What the overlay shows: a note (nothing to analyze yet, or why not),
 * and an analysis: whose, their rack, its results. With both, the analysis
 * is of the turn before, still up while the next rack isn't in. win is who's
 * favored, as last known in this game. */
export type Shown = { note: string; player: string; rack: string; results: Results | null; win: Win | null };

const nothing: Shown = { note: "", player: "", rack: "", results: null, win: null };

// The most tiles in the bag solved as a pre-endgame; more are simmed.
const pegBag = 2;
// The seconds the sim before a pre-endgame may take.
const firstLook = 10;
// The events of a change come in bursts (a move, then the racks): read the
// game once they stop.
const settleMs = 300;
const retryMs = 5000;
const retryMostMs = 60000;

// The turns that are a player's move, in the record.
const moves = new Set(["play", "exchange", "pass"]);

type Update = { kind: "sim"; u: SimUpdate } | { kind: "peg"; u: PegUpdate } | { kind: "endgame"; u: EndgameUpdate };

// The search under way or done: the position it's of (key), whose it is,
// and the last report with plays in it. busy until its last search ends;
// solve starts the pre-endgame to follow the sim, while there is one to.
type Search = { id: string; busy: boolean; solve: (() => Promise<unknown>) | null; key: string; turn: number; player: number; names: string[]; rack: string; played: string | null; last: Update | null };

export function follow(o: Options, put: (name: string, data: Uint8Array) => string, settings: Settings, show: (s: Shown) => void) {
  let gameID = "";
  let gcg = "";
  let search: Search | null = null;
  let note = "Connecting…";
  // The bar, and the game and the turns made it's of.
  let win: (Win & { id: string; turn: number }) | null = null;
  // The engine's searches are numbered; those up to stale are over with.
  let stale = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let starting: Promise<unknown> = Promise.resolve();
  let working = false;
  let failures = 0;
  let again = false;

  const draw = () => {
    if (!search) return show({ ...nothing, note, win });
    let results: Results | null = null;
    const { last, played, names, player } = search;
    if (last?.kind === "sim") results = simResults(last.u, o.rows, played);
    if (results && last?.kind === "sim" && search.busy && !last.u.running) results.status = "Sim · solving the pre-endgame…";
    if (last?.kind === "peg") results = pegResults(last.u, o.rows, played);
    else if (last?.kind === "endgame") results = endgameResults(last.u, o.rows, played, [names[player], names[1 - player]]);
    show({ note, player: names[player], rack: search.rack, results, win });
  };

  // The bar follows the search: the best play's chances, then the move
  // made's. It stays as it is until the search has them.
  const favor = () => {
    if (!search?.last) return;
    const { last, played, player, names, turn, id } = search;
    const c = last.kind === "sim" ? simChances(last.u, played) : last.kind === "peg" ? pegChances(last.u, played) : endgameChances(last.u, played);
    if (c) win = { id, turn, names, first: player === 0 ? c.win : 100 - c.win, sure: c.sure, old: false };
  };

  const onUpdate = (next: Update) => {
    if (!search || next.u.id <= stale) return;
    if (next.u.error) {
      fail(next.u.error);
      return;
    }
    if (next.kind === "peg" && next.u.same && search.last?.kind === "peg") {
      next = { kind: "peg", u: { ...next.u, plays: search.last.u.plays } as PegUpdate };
    }
    failures = 0;
    // A search started over, or following another, has the last one's plays
    // shown until its first.
    if (!search.last || found(next)) search.last = next;
    favor();
    if (!next.u.running) {
      const { solve } = search;
      search.solve = null;
      search.busy = !!solve;
      if (solve) starting = solve().catch(fail);
    }
    draw();
  };
  Events.On(Sim, (e) => onUpdate({ kind: "sim", u: e.data }));
  Events.On(Peg, (e) => onUpdate({ kind: "peg", u: e.data }));
  Events.On(Endgame, (e) => onUpdate({ kind: "endgame", u: e.data }));

  // A game that couldn't be read, or a search that failed: said, and tried
  // again, less and less often.
  function fail(e: unknown) {
    console.error("analysis overlay:", e);
    search = null;
    gcg = "";
    if (win) win = { ...win, old: true };
    note = "Analysis unavailable, trying again…";
    draw();
    refresh(Math.min(retryMs * 2 ** failures++, retryMostMs));
  }

  const stopAll = async () => {
    await Promise.all([GameService.StopSim(), GameService.StopPeg(), GameService.StopEndgame()]);
    const ids = [await GameService.SimState(), await GameService.PegState(), await GameService.EndgameState()].map((u) => u?.id ?? 0);
    stale = Math.max(stale, ...ids);
  };

  const clear = async (why: string) => {
    note = why;
    search = null;
    draw();
    await stopAll();
  };

  function refresh(ms = settleMs) {
    clearTimeout(timer);
    timer = setTimeout(work, ms);
  }

  // One at a time: a change that comes while the game is read or a search
  // starts is seen to after.
  async function work() {
    if (working) {
      again = true;
      return;
    }
    working = true;
    try {
      do {
        again = false;
        await update();
      } while (again);
    } catch (e) {
      fail(e);
    } finally {
      working = false;
    }
  }

  async function update() {
    const id = gameID;
    if (!id) {
      gcg = "";
      win = null;
      return clear("No game assigned");
    }
    const text = await fetchGCG(id);
    if (id !== gameID) return void (again = true);
    if (text === gcg) return; // a change to something else (the standings, say)
    // Load stops the search, which mustn't start another on the new game.
    if (search) search.solve = null;
    await starting;
    const done = !!search?.last && !search.busy;
    const game = await GameService.Load(put("followed.gcg", new TextEncoder().encode(text)));
    if (!game) throw new Error("no game");
    await analyze(id, game, done);
    // Only now: a game that failed is read again.
    gcg = text;
  }

  async function analyze(id: string, game: GameView, done: boolean) {
    const turns = game.turns ?? [];
    const positions = game.positions ?? [];
    const now = positions[turns.length];
    let turn = turns.length;
    // Another game, or moves taken back.
    if (win && (win.id !== id || win.turn > turns.length)) win = null;
    if (o.after) {
      do turn--;
      while (turn >= 0 && !(moves.has(turns[turn].kind) && positions[turn].playing));
      if (turn < 0) return clear("Waiting for the first move");
      if (!known(positions[turn])) return clear(`${name(game, positions[turn].onTurn)}'s rack wasn't recorded`);
      note = "";
    } else if (!now.playing || !known(now)) {
      note = now.playing ? `Waiting for ${name(game, now.onTurn)}'s rack` : "Game over";
      // The last analysis stays up, if it's of the turn just played: with
      // the move made marked. Load stopped its search.
      const made = turns[turns.length - 1];
      if (search && search.key.startsWith(id + " ") && search.turn === turns.length - 1 && made && moves.has(made.kind)) {
        search.played = moveKey(made.move);
        favor();
        if (!search.last) search = null;
      } else if (search && !(search.key.startsWith(id + " ") && search.turn < turns.length)) {
        search = null;
      }
      // The scores say who won, but for a last play still to be let stand.
      if (!now.playing && !now.waiting) {
        win = { id, turn: turns.length, names: [name(game, 0), name(game, 1)], first: outcome(now.scores[0] - now.scores[1]), sure: true, old: false };
      }
      return draw();
    } else {
      note = "";
    }
    const pos = positions[turn];
    const played = o.after ? moveKey(turns[turn].move) : null;
    const key = `${id} ${turn} ${JSON.stringify([pos.tiles, pos.rack, pos.scores, game.lexicon, played])}`;
    // The same position, the change being elsewhere (the next rack, where
    // the last move is what's shown): a finished search stands, one cut
    // short starts over.
    const same = search?.key === key ? search.last : null;
    if (same && done) {
      search!.played = played;
      favor();
      return draw();
    }
    await stopAll();
    search = { id, busy: true, solve: null, key, turn, player: pos.onTurn, names: [name(game, 0), name(game, 1)], rack: pos.rack, played, last: same };
    draw();
    const maxTime = o.time;
    if (pos.inBag === 0) {
      await GameService.Endgame(turn, { ...settings.endgame!, maxTime, solvePlayed: o.after });
      return;
    }
    const peg = () => GameService.Peg(turn, { ...settings.peg!, maxTime, skipPlayed: !o.after }, []);
    if (pos.inBag === 1) {
      await peg();
      return;
    }
    const first = pos.inBag <= pegBag;
    if (first) search.solve = peg;
    await GameService.Sim(turn, { ...settings.sim!, maxTime: first ? Math.min(firstLook, maxTime || firstLook) : maxTime }, []);
  }

  const connect = () => {
    const es = new EventSource(o.events);
    es.onmessage = (e) => {
      const d = JSON.parse(e.data) as { game_id?: string };
      gameID = o.gameID || d.game_id || "";
      refresh();
    };
    es.onerror = () => {
      // Woogles restarting, or the network: what's shown stays up.
      es.close();
      setTimeout(connect, retryMs);
    };
    // Woogles sends a slot's game as soon as it's asked, and nothing for a
    // slot without one.
    es.onopen = () => {
      setTimeout(() => {
        if (!gameID && !search) {
          note = "No game assigned";
          draw();
        }
      }, 2000);
    };
  };
  draw();
  connect();
}

const found = (n: Update) => (n.kind === "endgame" ? !!n.u.best : !!n.u.plays?.length);

const name = (game: GameView, player: number) => game.players?.[player] || `Player ${player + 1}`;

// Whether the record has the whole rack: the app tops up one it knows in
// part at random, which is no position to show an analysis of.
const known = (p: Position) => p.rack !== "" && p.drawn === "";

async function fetchGCG(id: string): Promise<string> {
  const r = await fetch("/api/game_service.GameMetadataService/GetGCG", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ gameId: id }),
  });
  if (!r.ok) throw new Error(`game ${id}: HTTP ${r.status}`);
  const { gcg } = (await r.json()) as { gcg?: string };
  if (!gcg) throw new Error(`game ${id}: no record`);
  return gcg;
}
