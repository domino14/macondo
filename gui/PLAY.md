# Playing the computer

The desktop app is for analysis: any position, any rack, every search.
Playing the computer turns that around: the human sees only their own
rack, the game only goes on (no racks set, no moves taken back), the
searches are off or held to the human's own turn, and later there's a
clock. This file is the plan for building that a pull request at a time,
on master, without showing users anything half done. Work on the next
unchecked step, and check it off in the pull request that finishes it.

## The gate: labs

Unfinished features are *labs* (`labs.go`): off unless the `labs`
setting names them, in `config.yaml` (`labs: play`), as `MACONDO_LABS=play`
or with the shell's `setconfig labs play`. Nothing turns one on by
default, in a release or in a build from source.

- The frontend reads them once (`src/labs.ts`, `useLabs`). Every way into
  playing the computer (the toolbar, the menu, the dialog) renders only
  when `play` is on; the rest is reachable only from a game against the
  computer.
- The backend checks too: `BotService` starts no game while `play` is
  off. With no game against the computer the game's owner hooks do
  nothing, so with the lab off the app is master's.
- Tests turn the lab on themselves, not from the environment, so CI
  runs the gated code.
- Pull requests behind the gate add no change log entry; the one that
  lifts it adds the feature's entry.
- Lifting it: delete `Play` from `Labs` and the checks of it.

## Decisions

- **The gate is explicit.** Builds from source have every lab off too, so
  contributors see what users see.
- **The viewer's seat is a feature of its own**, not hidden in playing
  the computer: a game shown as one player sees, their rack at every
  turn and the tiles unseen to them. It suits annotating your own game,
  where you knew only your rack, and playing the computer is one use.
- **Hints** (a new game option, off by default): Generate and sims, of
  the last position only, on the human's turn, with their rack. A game
  that used them is marked so (a note in its record); a reader can ignore
  the mark.
- **The clock** is optional, and off by default. Over time costs 10
  points per minute or part of one (Woogles' and NASPA's rule), and a
  player 10 minutes over loses.
- **The clock is the backend's.** It's kept in Go, with an injected
  `now`; the frontend ticks between the snapshots it's sent. Each move's
  time left goes into `GameEvent.millis_remaining`, so saved games keep it.
- **The computer's thinking time** comes from its clock once there is
  one, by the bot Lambda's rule (`cmd/lambda/main.go`: the clock shared
  over the turns it expects to be left, capped), moved where both can use
  it.

## Steps

### 0. Groundwork (no gate; nothing users see, but 0c)

- [x] **0a. Labs.** `labs.go` (the `labs` setting, `GameService.Labs`),
  `src/labs.ts`, this plan.
- [x] **0b. A game's owner.** A game may carry an owner that sees each
  view before the frontend, may refuse a search of a position, and may
  refuse an edit; analysis games have none. Edits reach it by kind (a
  move at the end, a rack set, a move taken back, a rule changed, ...)
  rather than as a function it tries on a copy. Tested with a fake owner.
- [x] **0c. The viewer's seat** (users see it: a change log entry).
  `GameView` gains the seat it's shown to (none: the player on turn, as
  now; `viewer.go`). At the other player's turns a position shows the
  viewer's rack (`Held`) and the tiles unseen to them, and none of the
  other's rack, whatever the record knows; the other's moves show no
  rack, and their exchanges a count. The last position, the game over,
  is as it is. The eye by each player's name (`Players`) shows the game
  as they saw it, or as the player on turn again.
- [x] **0d. The right column, by mode.** `App.tsx`'s right column becomes
  its own component (`GamePanels`), given a mode: `GameView.mode`, which a
  game's owner may set in `show` ("" for analysis, the only mode so far).
  The store gains `adopt`, to show a game view made elsewhere. No change
  in what's shown.
- [x] **0e. Limits.** A game's owner says in `show` what it refuses
  (`GameView.limits`): the kinds of edit, with why; the searches allowed;
  the one position they're allowed at, and why not elsewhere. The app
  offers only the rest (`src/limits.ts`): the board's rack box and the
  Turn panel's rack follow `rack`, and the Moves panel offers only the
  searches allowed, and none away from that position. (The rack is the
  position's, so the viewer's seat, 0c, holds it to the player's own.) The
  Turn panel's rack box is gone, too, where the rack shown is hidden (0c).

### 1. Playing the computer (behind `play`)

- [x] **1a. `BotService`.** Join, Expect, Move, Stop, Leave; the
  computer's levels; both racks dealt into the record after each move;
  challenging phonies off. Its game's owner (0b) lets only the human's
  moves on, at the end, on their turn, from the rack dealt them (and
  notes); shows the game to the human's seat (0c), in mode `play`, with
  limits (0e) of no searches; refuses every look; and lets the game go
  when it's over, which is then an analysis game. Starts nothing while
  `play` is off. Its bindings. The owner gained what this needed:
  `claimed`, `over`, `expectOwner`, the viewer as an edit, an edit's rack.
  Still to do: a game saved or restored mid-game (Snapshot, the app
  restarted) comes back as an analysis game, the computer's racks shown.
- [x] **1b. The play layout.** The dialog (who goes first, lexicon,
  challenge rule, level, thinking time), the toolbar's entry, the play
  panel (whose turn, the computer's last move, Pass, Exchange, Challenge,
  thinking, Stop), the board's rack not editable, and at the game's end
  the usual panels, the computer's racks, Analyze the game, Play again.
  All behind `useLabs().play` (`src/bot/`). The layout follows the game's
  mode (`play`, from its owner); the result card stays until another game
  is shown, the game then an ordinary one.
- [x] **1c. Narrow windows.** Below three columns the play panel holds the
  scores, scorecard and unseen tiles; the phone layout's tabs are Play
  and Game while the game is on, the result card above them, and its
  header has the toolbar's Play. In both layouts the looks the owner
  refuses (Analyze game, Copy CGP, Save as GCG) are disabled, or say why
  from the menus.
- [x] **1d. Hints.** The new game option (`BotPlayer.hints`); with it, the
  play panel has the Moves panel, held by the game's limits (0e) to the
  human's turn at the game's end, Generate and Sim (and pinning a play,
  `MoveAt`); the owner refuses every other search. A sim knows of the
  computer's rack only what it saw (`ToCGP(true)`). A move made after a
  hint there gets a note (`hintMark`), kept while the game is on.

### 2. The clock (behind `play`)

- [x] **2a. The clock's rules** (`clock.go`): each player's time, whose
  is running, over time and its penalty (10 a minute or part), the loss
  past 10 minutes over (when it comes: `untilExpiry`); and
  `Session.SetTimeLeft`, a move's `millis_remaining`. Tests on a fake
  `now`. Nothing uses them yet: 2b does.
- [x] **2b. The clock in the game.** `Session.EndOnTime` (its own commit,
  in `session/`): a game lost on time ends with its time penalties, the
  other player the winner whatever the scores; the record says so by
  itself (a game whose last move is a time penalty is over, and one not
  otherwise over was lost on time: `EndedOnTime`), so its GCG loads the
  same. Then `botclock.go`: the new game option (no clock, the default;
  or minutes each); the time of the player on turn at the end runs, the
  computer's while it thinks; each move's time left in its event; at the
  end, each player's penalty; past 10 minutes over, a timer ends the game
  there and then, and the app hears of it (the `bot-game` event). The
  clocks count down in the play panel between views
  (`GameView.clock`), and the game-over card says who lost on time
  (`GameView.lostOnTime`).
- [x] **2c. A shared time budget** (no gate). The Lambda's rule for a
  turn's share of the clock moved out of `cmd/lambda` where the app can
  use it, its behaviour unchanged: `ai/bot.TurnsLeft`, `TurnShare`.
- [x] **2d. The computer's thinking time from its clock** (2c), where
  the game has one: its turn's share of its time left
  (`ai/bot.TurnShare`), 1 s to 180 s (`botClockMinTurn`,
  `botClockMaxTurn`); the fixed time a move where it hasn't. The best
  level only: the others answer at once.

### 3. Done

- [ ] **3a.** Lift the gate: `play` leaves `Labs`, the change log gets
  the feature's entry, and the guide a page on it.
