# Unreleased

- **See what a sim read.** After a sim with **Read their leave** on, its
  details have a **Read** tab: each tile's chance, the likeliest leaves,
  the tiles kept together, and any leave looked up, as the Inference panel
  has them. **See the read** above the plays opens it. Before, that took a
  second read of its own.

- **A CGP's last move is used from the start.** Load a position whose CGP
  says what the opponent just played (`-lm J11.(WO)E 6`) and the tiles they
  put down are highlighted, **Infer** reads what they kept, and a sim can
  compare with no read. Before, all three needed a move made in the app.

- **A CGP's last move is checked when it loads.** One missing its
  parentheses (`J11.WOE 6`) is put right if its score says which tiles it
  played through. One that doesn't fit the board is left out, and a note
  says why. Before, the position loaded and its sims failed.

- **Fixed: the app could hang after a sim that failed to start**, the next
  game or sim loading forever.

# v1.1.2 (January 1, 2027)

- **Late sims no longer credit some plays with wins they can't have.**
  When a sim's rollouts emptied the bag, it searched only the endgames
  within 60 points, and played out the rest without anyone blocking a
  comeback bingo. In four positions we checked, a play that never wins
  was given a win % of 8 to 25. Sims now search endgames within 100
  points. In a test of 980 plays with 1 to 7 tiles in the bag, 6 had been
  off by more than 5 points of win %, and now none are.

  Sims take longer with 7 or fewer tiles in the bag: typically about 3
  seconds instead of 1 in that test. Analyzing a game again can change the
  size of mistakes late in it.

- **Live analysis for streams.** The web version has a page to add to OBS
  as a browser source. It follows a game as it's annotated on Woogles, and
  shows the best plays in the current position, who's favored to win as a
  live win % bar, or both. Woogles' OBS Builder will offer it once Woogles
  has this version.

# v1.1.1 (December 30, 2026)

## Sims, reads, endgames and pre-endgames

- **A sim's All plays can show only the plays close to the best.** Turn on
  **Only plays within** 1% (or as many as you like) of the best win %, then
  sort by Mean or Bingo % to choose between them: on the opponent's plies,
  the plays that give them the least; on yours, those that score most next.

- **A sim can read with the Inference panel's settings.** Under **Read
  their leave** in Simulation settings, turn on **Use the inference
  settings**, and every sim reads as Infer would: its mini-sims, plays,
  plies, refinement rounds and temperature. Before, that took Infer, then
  **Sim with this read**, at every move.

- **Solve endgame says who wins.** Beside the best move, a badge has how
  the game ends for the player on turn: Win +12 in green, Tie in orange or
  Loss -8 in red. The move's own number, the spread it gains, is now gray.

## The board and the app

- **More cross-tables games open.** Some failed with "encoding line must be
  first line in file if present", in the app and the shell, because their
  GCG names its lexicon before its character encoding. They now load.

- **Exchanged tiles don't come straight back.** In a game against the
  computer, the tiles you or the computer drew in an exchange could include
  the ones just exchanged. New tiles are now drawn before those go back in
  the bag. The random racks shown in other games follow the same rule.

- **A game with an impossible exchange gives an error.** Opening a game
  whose record exchanges more tiles than the bag held could crash. The app
  now says what's wrong with the record. Nor can you make an exchange with
  too few tiles in the bag where only part of a rack is known.

- **A letter typed on a faded rack isn't made a blank.** Where a rack
  wasn't known and the random one shown had a blank, a letter that rack
  lacked was placed as the blank, though its own tile was still unseen.
  It's now the ordinary tile, unless you ask for a blank or none of that
  letter is left.

# v1.1.0 (December 25, 2026)

## Analysis

- **See a game as one player saw it.** The eye by a player's name shows
  the game from their side: their rack at every turn, the tiles unseen to
  them, and none of their opponent's racks, so you can go over your own
  game knowing only what you knew. Click it again to see every rack.

- **A phony challenged off in a pre-endgame isn't called the best move.**
  In a game already won or lost, it (and any other turn passed) was graded
  as costing nothing, with a spread of 0. It's now graded by the points it
  gives up, estimated with a sim. Analyses already saved keep their old
  grade until you analyze the game again.

## Sims, reads, endgames and pre-endgames

- **A sim's details can show every reply it saw.** The Replies tab stopped
  at 15 moves a list. **Load more** goes on down it, and **Only their
  bingos** leaves just the opponent's bingos, likeliest first and best
  scoring first. They're the ones the sim's rollouts played: a longer sim
  finds more.

- **Several plays can be pinned at once.** Ctrl-click (⌘-click on a Mac)
  plays in a list to pick more than one, then press **Pin** or
  Shift+Enter.

- **A sim that reads their leave no longer ends with no results.** With
  **Read their leave** on and a time limit, a long read could use up all
  the time, leaving every play with no win %, equity or rollouts. The read
  now takes at most half of it.

## The board and the app

- **Play the computer.** Play, in the desktop app's toolbar, starts a game
  against Macondo at its best, HastyBot or one of Woogles' weaker levels.
  Its rack stays hidden until the game is over; then the game is yours to
  analyze.

  You can play with a clock, of 5 to 60 minutes each, and with hints:
  moves and sims from your own rack, on your turns. While the computer
  thinks, you can shuffle your rack and try plays on the board. The next
  game starts with the same choices.

  Finish a game before you close the app: opened again, an unfinished one
  is an ordinary game, with the computer's rack shown.

- **Tiles can be dragged.** Drag one along the rack to rearrange it, and
  the others make way; drag it to a square to play it, and from there to
  another square or back to the rack. It works in every board style, in 3D
  too, and by touch.

- **A play's score shows on the board**, beside its word, as soon as its
  tiles make a play. A play picked in the list has it too.

- **Tiles on the board leave their places on the rack empty**, as on
  Woogles, instead of the rack closing up.

- **Clicking another square keeps the tiles you've placed**, as on
  Woogles. Esc or ↓ takes them back.

- **A random rack's blank is used.** Typing a letter that a faded rack
  doesn't have, but has a blank for, placed the letter's own tile and left
  the blank on the rack.

- **The toolbar fits its window.** With a game open in a window narrower
  than about 1,400 pixels, its buttons ran over the lexicon and the
  arrows. Now they lose their labels as the room runs out, and then the
  ones the menu has too are left to the menu.

- **A game ended by six scoreless turns shows as over.** The app showed
  its last position as though the game were still being played.

- **A game lost on time loads as over.** A GCG whose last move is a time
  penalty, given before the game had otherwise ended, loads as a
  finished game, not one still being played.

- **The guide is shorter and plainer.** It has the same chapters and
  steps, with less to read in each. The notes on what a pre-endgame
  assumes are shorter too.

## The shell

- **A sim can take every play there is again.** `sim` of more than about
  5,000 plays failed with `line-too-long`. With more than 1,000, it no
  longer keeps heat maps, play stats and tile stats, which would take
  gigabytes of memory.

# v1.0.10 (December 23, 2026)

## Variants

- **OMGNums: six scoreless turns don't end a game nobody has opened.**
  Until a play is on the board, the players can pass and exchange as many
  times as they like. An opening play challenged off doesn't count.

## Analysis

- **A turn's best plays show their score and leave**, in columns with
  headings. Analyses already saved show them too.

- **The count of bingos missed says what it's of.** "1 of 2 bingos missed"
  is now "Bingo was best 2 times · 1 missed": a bingo played when
  something else was best was never counted, which looked like a mistake.

- **A move as good as the best play isn't a missed bingo.** It was called
  one whenever the best play was a bingo, even if it cost nothing. One
  that lost only points still is. Analyses already saved follow this too.

- **A folder's games are analyzed in their numbers' order.** G2 comes
  before G10, as in a file manager; it was G1, G10, G11, G2. So are games
  picked together, and a folder analyzed in the shell.

## Sims, reads, endgames and pre-endgames

- **The pre-endgame's Explore opens on the play the game has there.**
  With no play picked, it opened on the best play, while the move played,
  pinned in the list, could be taken for the one whose results were
  shown. Where the game has no move, it still opens on the best play. The
  line above the results now names the play they're of.

## The board and the app

- **A blank can be typed without Shift.** While placing a play, **Blank**,
  beside Submit, asks for the blank's letter, whether or not the rack is
  known. A capital letter is a blank too, even if the keyboard doesn't say
  Shift is held (a phone's, say, on a remote desktop); with Caps Lock on,
  it still takes Shift.

- **Submit a play from the sim's details.** Submit, beside the play's name,
  makes the play shown, from All plays or any other tab; so does Enter.

- **New games in a lexicon Macondo doesn't know the name of.** One copied
  into the lexica folder (WOW24, say) couldn't be played in a new game or
  made the default. The app now asks which tiles it plays with, English
  unless you pick others, and remembers; Settings can change them. One
  made here from a word list needn't be asked about.

- **Your own leave values for such a lexicon.** Settings can add a `.klv2`
  file to a lexicon that Woogles doesn't publish, one made here from a word
  list too, and take it away again.

# v1.0.9 (December 22, 2026)

## The board and the app

- **A play at an empty bag is no longer refused over the other player's
  tiles.** Where a rack wasn't known, a play needing a tile the app had
  guessed was the other player's could fail with "the racks … don't fit
  the game".

- **A lexicon's leave values are downloaded with it.** A game in a
  lexicon not on the computer downloaded its words but not its leave
  values, so a play's equity was just its score. A game now gets them as
  it loads, for the lexica already downloaded too. If they can't be had,
  the moves panel says so, with a button to try again, and Settings
  shows which lexica lack them.

  This affected the desktop app wherever nothing else had downloaded
  them (the shell, volunteering, or Download in Settings). If your
  moves' equity was about the same as their score, sims, reads and game
  analyses were made without leave values too: analyze again the games
  you kept.

- **The moves listed show the one that was played.** Generate moves, and
  Auto, mark the move the game has there and keep it in view with its
  rank by static equity, even when it isn't among the best moves listed.
  In a sim's plays, which already kept it in view, it now has the same
  mark.

## The shell

- **`aiplay` no longer passes in a long endgame.** An endgame it
  couldn't search to its full depth in the minute it has ended in a
  pass. It now searches a few plies deeper at a time and plays the best
  move of the deepest search it finished, and it searches deep enough
  for lines with passes and one-tile plays to reach the game's end.

# v1.0.8 (December 19, 2026)

## Variants

- **OMGNums' center square triples its tile.** The star is a blue
  Triple Piece square, as in the game's rules; it used to double the
  tile on it.

## The board and the app

- **Save saves to the GCG you opened.** A game opened from a GCG file
  now saves back to that file without asking where, as one saved as a
  GCG already did. **Save as GCG…** (Ctrl+Shift+S, ⇧⌘S) still asks for
  a new file.

- **Saving over a GCG on Windows copes with "Access is denied".** Where
  another program has the file open, the app tries again for a moment,
  then writes over the file in place. If it still can't, it says why,
  and no longer leaves a `.gcg.tmp` file behind, unless that's the only
  whole copy of the game; then it says where it is.

- **Auto lists the moves at every turn.** Check Auto above the moves and
  the best moves by static equity are listed here and at each turn you
  go to, with no need to click Generate moves. The app remembers it. As
  with Generate moves, listing another turn's moves ends the last sim's
  details.

- **A variation counts the tiles left at the end.** When a player went
  out in a variation of a finished game, it read "game over" without
  the points for the other player's tiles. It now waits for the final
  pass, as the main line does, which adds them; a variation already
  saved without them does too.

# v1.0.7 (December 17, 2026)

## Variants

- **OMGNums, the crossword game of equations.** New Game's OMGNums
  variant, or `set variant omgnums` in the shell, starts a game of it:
  numbers and operators for tiles, equations for words, 8-tile racks and
  a 40-point bingo. Type an equation on the board as a word: `-`, `*`
  and `/` type −, × and ÷, a ± plays as + or − (and keeps a small ± in
  its corner on the board, so it isn't taken for the 2-point tile), and
  `[` and two digits type a tile of 10 to 20. The engine lists its moves
  and sims them, a game's analysis sims every turn, and its games save as
  GCG. There's no endgame, pre-endgame or inference search for it yet.

## Analysis

- **Game analysis numbers every turn by round.** As the scorecard
  does: the turns that couldn't be analyzed now read "Round 14
  (Player_2)" where they said "Turn 28", and so do the turn the
  volunteer screen is analyzing and the turn an explanation is of.

- **A batch no longer fails a game with "database is locked".** Saving
  a game's analysis while the app read the library could fail with
  SQLITE_BUSY; the library now lets reads and a write go on together,
  and a write waits for another to finish.

## The board and the app

- **Entering a game no longer loses track of the tiles.** A move made
  from a rack you hadn't typed could use tiles the other player was known
  to hold (from a rack you typed for them earlier), so the game had more
  of a tile than the set has. Moves after that then failed with "cannot
  remove the tiles … from the bag", and the game couldn't be saved. Such
  a move is now refused, and the message says which tiles the other
  player holds.

- **Save saves to the same file again.** Once a game is saved as a GCG,
  Save (Ctrl+S, ⌘S on a Mac) writes it to that file again without
  asking where, the line you saved there even when another is shown.
  **Save as GCG…** (Ctrl+Shift+S, ⇧⌘S) still asks for a new file.

- **The app no longer hangs gray when stopped from a terminal.** Ctrl+C
  in the terminal that started the app, or a kill, quits it at once,
  and a game with changes not saved is reopened as it was at the next
  start. So does a window whose page stopped answering, which before
  stayed gray and couldn't be closed.

- **Two-letter tiles play from the flat board's rack.** Clicking a tile
  such as Spanish CH or LL on the flat board's rack played nothing; it
  now plays the tile.

# v1.0.6 (December 15, 2026)

## Analysis

- **Woogles' analysis comes with the game.** A Woogles game opened in
  Macondo shows the analysis Woogles' volunteers made of it, if it has
  one, so there's no need to analyze it again.

- **Cross-tables' games can be found again.** Cross-tables' new site
  broke the search. It works again, and finds the games between two
  players, or games by words played in them, listing each game's
  tournament, round and date. Links to a game's new address on
  cross-tables load it too.

- **More GCGs load.** Many GCGs written by other programs or by hand
  that Macondo refused now load: 364 of 399 random cross-tables games,
  up from 335.

## The board and the app

- **Make a lexicon from your own word list.** Settings → **Make a
  lexicon from a word list…** turns a text file of words, one to a line,
  into a lexicon in about a second. A game in a lexicon you don't have
  asks for its word list rather than failing to load. English letters
  only, for now.

- **The Analysis Board keeps your work.** It now has the Library of
  analyzed games, and Save (Ctrl+S) keeps a game in your browser, in the
  Library's new Saved tab; **Download as GCG** still gives you the file.
  The open game survives a reload, and leaving with unsaved changes asks
  first.

- **On Woogles, the Analysis Board looks like Woogles and leads back.**
  Opened from Woogles, it draws your Woogles board and tile styles, and
  **Back to Woogles** returns to the page you came from.

- **A sim's heat map on a phone.** **Show on board** tucks the sim's
  details behind a bar so the heat map shows; tap the bar to bring them
  back. Switching the heat map's ply no longer says the engine is busy.

- **Quicker move lists.** The move list and a sim's starting plays ask
  the engine for only the moves they show, not thousands.

- **A new icon**: the yellow butterfly on a green tile, in the app and
  on the website.

## The shell

- **The shell's history is private and keeps no API keys.** It was in
  `/tmp/readline.tmp`, which other users of the computer could read; it
  is now in Macondo's config folder, readable by you alone, and lines
  that set an API key aren't saved. The config file, which holds the
  keys, is now yours alone too. If you used the shell before, delete
  `/tmp/readline.tmp`.

- **Puzzles are made faster.** `puzzlegen` reads the engine's moves in
  about a third of the time it did.

# v1.0.5 (December 14, 2026)

## Analysis

- **Game analysis shows how each pre-endgame was solved.** A
  pre-endgame turn of the report says how deep its endgames were solved
  (and, when its time ran out first, the depth it reached of the one
  asked for), how many endgames it solved, how long it took, the orders
  of the bag each play was valued over, and whether it played the later
  turns the pessimistic or the practical way. Each play shows the orders
  it wins of those, and opens to its record, how it does by the tile it
  draws, and every order of the bag it wins, draws or loses, as the
  pre-endgame panel shows them. (Analyses made before this have the
  plays' orders, but no account of the search.)

- **An order of the bag shows its progress.** Solving one order of a
  pre-endgame, from its list or on its own, now shows how many of the
  replies it has solved, the endgames and the time, then the endgame
  that decides it, as the pre-endgame itself does.

## Sims, reads, endgames and pre-endgames

- **Word maps after a super game.** A super game (21x21, four blanks)
  can't have a word map, and once one was open, the engine played that
  lexicon's other games without theirs too, finding moves several times
  slower, until it restarted. Now only the super game goes without.

## The board and the app

- **The guide doesn't get stuck on a step you've done.** Some steps
  asked again for what they needed once you'd done them: playing IF
  moved the board on from the example's position, Infer opened its panel
  over the moves, comparing with no read closed it, and the step waited
  for its needs to be set up again before you could go on. A step's
  needs are now what it takes to start it, and it's done when what it
  asks is done. Nor does a step you've done go on pointing at a button
  your doing replaced or covered (Simulate, once it's Stop).

- **A turn shows the rack before its play, as game viewers do.** Going
  through a game, each turn shows the board as it was before the move
  and the whole rack it was made from; the next turn plays it, marked as
  the last play, and shows the next player's rack. Before, a turn showed
  its move on the board already, in the play's color, with what it kept
  (the arrow down by the rack took it off). Woogles, cross-tables and
  Quackle show a game this way, and the Analysis Board opened from
  Woogles now shows the turn Woogles was showing.

- **Bonus square labels can be hidden.** A switch in the visual
  settings (the palette) hides the labels on the bonus squares: the 3D
  boards show none, and the Woogles board shows a square's when you
  point at it, as Woogles does.

- **Clearer names.** The toolbar's tooltips are short names with their
  keys (Visual settings, Engine details, Settings…). The menu on Windows
  and Linux is in the Mac's menu bar's order, under its headings (File,
  Game, View, Help); its **Macondo guide** shows its key, F1, and
  **Analyze game** is named as its button is. "Full view" is now **Full
  screen**. The Woogles board, seen from above only, no longer shows a
  disabled Top/3D switch.

- **New game starts from the lexicon last used.** Start a game in a
  lexicon other than the default, and it becomes the default: the next
  New game opens on it, as do positions and games that don't name a
  lexicon, and the shell.

- **Fixing a rack clears what was found for the old one.** Set a rack
  again, before its move or after it was made, and the sim, read,
  endgame, pre-endgame or explanation of the old rack goes (stopped if
  it was running), rather than staying with plays from tiles no longer
  there. A rack corrected after its move also carries what the move now
  leaves on to the player's next rack, in place of the old leave. A
  rack that doesn't fit the move played there (a typo) asks before it
  ends the game at that move, deleting the moves from there.

- **No comparison where there's nothing to read.** With **Compare with
  no read** on, a sim of the opening (or after a pass, a bingo, or with
  the bag empty) simmed the plays twice, both without a read, and could
  call the noise between the two a change. It now sims once and says
  why there's no read.

- **Fewer changes from noise in comparisons.** A comparison tested each
  play on its own at 99%, so in a table of twenty plays one would move
  by chance in about one sim in six. The test now covers the whole
  table: a change shown in green or red is beyond the noise at 99% for
  all the plays together.

- **The Macondo icon on Windows.** The app's program now carries its
  icon, so the taskbar, a pinned button and Explorer show it rather than
  a blank one.

- **Side panels don't cover the board.** Game analysis, the sim's
  details, the read, the pre-endgame and the explanation open beside
  the board, which makes room for them, rather than over its right
  edge.

- **J and Q sit level with the other letters.** On the 3D boards their
  tails lifted them above the others; now the tails hang below the
  line.

## Macondo in a browser

- **Back to game.** The Analysis Board opened from a Woogles game now
  opens in the same tab, with a **Back to game** link at the top left
  (in the menu on a phone) that returns to the game, at the turn you
  left it.

- **Phones.** On a phone, a play made on the board or picked from the
  moves has Submit, Pin and Cancel under the board; tiles to exchange
  are tapped on the rack; the header says "To play" in a game going on,
  not "Game over"; and notices sit at the bottom, off the board. The
  move and sim tables keep every column (the leave, the rollouts, the
  margins) and scroll sideways, the move staying at the left.

- **More on phones.** Opening **Load a game** no longer zooms an
  iPhone in on its search box, and a pinch zooms in and out with any
  dialog open (it couldn't, so a zoomed-in dialog couldn't be closed);
  its list of suggestions ends above the keyboard, to scroll through.
  **About** has a close button. The moves and sim lists start at their
  top at each turn, not as far down as the last turn's was scrolled. The
  menu no longer offers the guide, which doesn't run in the phone
  layout (nor in a desktop window under 768 pixels wide), so it did
  nothing.

- **Fewer requests for files.** The engine no longer asks the site for
  files the board's data doesn't have (a word map, a lexicon's own
  pre-endgame table), each of which held up a search for a round trip.

- **More threads, where the browser undercounts.** The board's engine
  takes one thread fewer than the cores the browser reports, and some
  browsers report fewer than the computer has (4, say, of 16). Settings
  now has a **Threads** choice, from 1 to 16, that takes effect when the
  page loads again.

- **Bigger tables on a computer.** The endgame tables now default to a
  quarter of the engine's memory: 512 MB of the default 2 GB, 1 GB of
  4 GB. (The endgame's default was held at 256 MB.)

- **The engine panel shows the word maps.** Its details now say, for
  each lexicon, whether the engine has a word map, which makes finding
  moves and simming several times faster, how it got it, or why it has
  none (a phone with too little memory to make one, say). In a browser
  they also show the engine's memory.

- **Word maps from the site.** Where the site serves a lexicon's word
  map (Woogles, for the lexica in use), the board reads it instead of
  making one, which takes about six times the memory. Phones now get
  word maps (they had too little memory to make one), so their sims run
  several times faster; a computer gets its map from the browser's
  cache after the first visit, not made again at each one. A computer
  still makes the maps the site doesn't serve, where they fit.

## Installing and updating

- **Installing, in any window and from the menu.** A copy of the app
  that isn't installed offers to install itself, and to update, in a
  narrow window too (under 768 pixels wide, as a tiling desktop's often
  is), which didn't show the offer. The menu has **Install Macondo…**
  whenever the copy running isn't installed, to install after closing
  the offer. On Linux, installing links the app as `macondo-gui` in
  `~/.local/bin`, beside the shell's `macondo`, whether the app or the
  shell installs it.

# v1.0.4 (December 13, 2026)

## Analysis

- **Game analysis can read.** A new analysis setting, **Read their
  leave** (off by default), has each sim of Analyze game and of the
  library's batches first read what the opponent kept from their last
  play, and deal their racks from the read rather than at random, with
  as many mini-sims as you choose (1,000 by default). The report says
  whether the analysis read, and what each turn's read found or why
  there was none (the first move, a pass). A batch that reads analyzes
  again the games analyzed without reads. Volunteering doesn't read.

- **The library keeps the game with its analysis.** Analyze a game from
  a GCG file, then move or delete the file, and the library still opens
  the game, from the copy it kept, and says so. (Analyses made before
  this keep no copy.)

- **Game analysis says it's saved in the Library**, not "in the
  analysis store as" the file's path, which read as if the file had been
  changed.

- **Game analysis numbers turns as the scorecard does**: by round, both
  players' turns in one, not 1, 3, 5… for the first player.

- **Analyze game looks like a button.** Beside the scorecard's title it
  read as a label; it has the other action buttons' look now.

- **Game analysis names the letters a play goes through.** A play
  through tiles on the board was written with dots, `A10 ...AT`; now
  it's `A10 (CAR)AT`, as in the rest of the app and the shell: the
  played and best moves, the top plays and the endgame lines, in the app
  and the shell's `analyze`. Analyses saved before keep their dots.

- **A game analysis's sims say what came after each play.** A sim
  turn's plays in the report open (the arrow at the end of the row) to
  what the rollouts scored after the play, ply by ply: each side's
  points and bingo %, and what each side made over the plies, added up;
  with the rollouts' time, and how often the bag emptied and those
  endgames were won. A play that empties the bag, scored by solving
  every endgame it can lead to, is marked exact and opens to how many
  endgames it loses and ties. Analyses keep this now, those sent to
  Woogles too.

- **A game analysis's endgame line is a table.** An endgame turn shows
  its best line a move to a row, whose it is and what it scored, as the
  endgame panel does; click a move to see the line up to it on the
  board.

- **A game analysis keeps a phony's tiles on its player's rack.** A
  phony challenged off puts its tiles back on its player's rack; the
  analysis dealt them only on the turn right after, then forgot them. It
  deals them until they're played, as sims do.

- **Find games opens on Woogles.** The library's Find games tab lists
  Woogles first, and opens on it; Cross-tables comes second.

## Sims, reads, endgames and pre-endgames

- **See what a read changes.** A sim that reads the opponent's leave can
  compare: it sims the same plays first with their racks at random, then
  from the read, and the sim's table shows each play's win % both ways
  and the change (green: the read helps it; red: it hurts; ≈: within the
  sims' noise), with the places it moved; click Δ to sort by it. Above
  the table: whether the read changes the pick, which tiles the read
  makes likelier or less likely, and why the plays the decision is
  between moved (their reply scores less, they bingo less often, …).
  The Inference panel's **Compare with no read** does it with its read;
  **Simulation settings → Compare with no read**, in every sim that
  reads. It takes twice the time.

- **The guide shows a read changing the best play.** A new example, from
  a game at the 2019 NSC, walks through reading a cheap play and
  comparing the sims with and without the read.

- **Read no longer hangs after a phony comes off.** Read on the move
  after a phony was taken off showed "Reading… 0 s" for good, and Stop
  did nothing. It says why there's nothing to read, names the phony's
  tiles, which are known to be on their rack (and which sims deal), and
  offers to read their play before instead, a two-turn read for this
  once.

- **A sim's All plays table sorts.** In the sim's details, click a
  column (win %, mean, std. dev., bingo %, rollouts) to sort the plays
  by it at the ply shown, again for the other way, or Play for the sim's
  order: sort by the opponent's mean at ply 2 to find the most defensive
  play.

## The board and the app

- **Menus.** On the Mac, the menu bar: File has New Game, Open,
  Library, Find Games, Save as GCG and Copy Position as CGP; Game has
  Game Analysis and Volunteer; Help has the guide, the keyboard
  shortcuts and the release notes; Settings is under Macondo (⌘,). On
  Windows and Linux the same actions are in a menu (≡) at the end of the
  toolbar, and Ctrl+L opens the library and Ctrl+, the settings.

- **Open a game by dropping it on the app's icon** on the Mac, or with
  Open With in the Finder: GCG and CGP files.

- **A light mode.** The look's menu sets the app dark (as it was), light,
  or as the computer is. The Lagoon board has light colors of its own,
  the Woogles board Woogles' light mode; Studio is as it was.

- **The Woogles style is Woogles' own board.** It is drawn in the page
  from Woogles' styles, its blanks included, rather than in 3D, so it is
  seen from above only. It is also the board where a computer has no
  WebGL.

- **The unseen tiles: bigger, sorted, counted.** They're larger and
  bolder; a menu beside them sorts them alphabetically or with the
  vowels first, on a line of their own, as on Woogles (the choice is
  kept); and under them, how many vowels, consonants and blanks are
  left.

- **The cursor goes to the rack.** Starting a game, or making a move,
  puts the cursor in the rack's box, so the next rack can be typed at
  once; click a square to type a word on the board instead.

- **The play to make is in the right panel.** The bar under the board
  (the play picked or being placed, Submit, Pin, Cancel), which could
  cover the rack, is a card over the moves now, and atop the game
  analysis and the pre-endgame explorer. Enter, Shift+Enter and Esc work
  as before.

- **Moves line up.** The move lists (the moves panel's, a sim's, a game
  analysis's, an endgame's lines, the games report's) put a move's
  coordinates and its word in columns of their own, so the words start
  at the same place on every row.

- **Find games from the load box.** Click it for the loaded game's
  players' other games; type a name to find Woogles players (pick one
  for their games and the games they annotated), and, if you ask,
  cross-tables' annotated games; or paste a game's address or a CGP as
  before. Browse all games opens the full finder.

- **Woogles games show usernames.** The players of a game from Woogles
  are shown by their usernames, as on Woogles, not their real names: on
  the board, in reports, in a read, and in the volunteer history. Other
  games still show real names where the record gives them.

- **A GCG downloaded from Woogles gets its game's challenge rule.** The
  file keeps the game's Woogles ID but not its rule, which the app
  guessed; it asks Woogles for it now, as for a game loaded from Woogles
  itself. Offline, it guesses as before.

- **The lexicon badge says what's guessed.** For a game whose record
  doesn't give its challenge rule, the badge's tooltip said the rule was
  "a guess" in a way that read as if the lexicon were; it says it's the
  challenge rule.

- **Saving a game with variations asks which line to save.** A GCG holds
  one line of the game; Save as GCG (and saving on quitting) now asks
  which, the line shown picked, instead of saving the line shown without
  saying so. The line saved is then shown.

- **Setting a rack once the bag is empty.** With the bag empty, a rack
  set for the player on turn gives the opponent the rest of the unseen
  tiles. It used to clash with the rack the game had dealt the opponent
  where the record didn't know theirs: the opponent read as having gone
  out with their last play, and the move couldn't be played.

- **CGPs with dashed options open in their lexicon.** A CGP whose
  options are written `-lex OSPD1` (as the engine writes them) opened in
  NWL23; it opens in its own lexicon now, in the app and the shell's
  `load cgp`.

- **A missing lexicon says where it was looked for.** "could not get
  lexicon X" names the folder the word graph should be in, when it isn't
  there and Woogles doesn't publish it.

- **New game names its players "First player" and "Second player"**,
  not "Goes first" and "Goes second", and puts the challenge rule right
  after the lexicon; the variant, seldom changed, comes last.

- **The "Read as" notice is opaque.** The note that a GCG was read in
  the default lexicon let the board show through it, and was hard to
  read over it.

- **Macondo in a browser.** The app now also runs in a web page, as
  Woogles' Analysis Board: the engine and the app built as WebAssembly,
  the searches on the computer's own threads. It opens finished or
  annotated Woogles games, and cross-tables' annotated games, to sim,
  solve endgames and pre-endgames and read racks, with a phone layout
  and up to 4 GB for the engine (the settings' Engine memory). What
  needs the desktop app (the library, explanations, value nets,
  volunteering) is left out. (Note: the Woogles end of this has
  not been released yet, but it will come)

- **Opening a game asks first when yours has changes not saved.** Loading
  another game (from the Load box, the library, the guide's examples or a
  file opened with Macondo) or starting a new one replaced the game shown
  without a word, and edits not saved as a GCG were lost. Now Macondo
  asks whether to save it first, drop the changes, or keep it.



## Installing and updating

- **GCG and CGP files open with Macondo on Windows and Linux.**
  Installing adds Macondo to Explorer's Open with for them, and makes it
  what a double-click opens where no other app does; on Linux the app
  tells the desktop the file types it opens when it starts, so the file
  manager offers it. A file opened while Macondo runs goes to its window,
  rather than starting a second Macondo.

# v1.0.3 (December 2026)

## Analysis

- **Many games' analyses on one page.** The library's Report tab shows
  the turns of every game a batch, a player or a search finds, one game
  after another, as the shell's `analyze-batch` prints them, with each
  player's totals over the games: turns, best moves, small, medium and
  large mistakes, average mistake index, the rating it suggests and the
  bingos missed. Show only the chosen player's turns, or only the
  mistakes; click a turn to open its game there. A batch's row, and the
  Games tab, have a button for it.

- **Find games on cross-tables and Woogles.** The library's Find games
  tab lists cross-tables' annotated games, by player and lexicon, and
  Woogles' games: those annotated lately, those a user annotated, a
  user's played games, and a user's collections. Open a game, or pick
  games from any page and either site and analyze them as a batch.

- **Analysis settings.** Analyze game and the library's batches have a
  settings panel: the pre-endgame solved with up to 1, 2 or 3 tiles in
  the bag, how the opponent plays in it (pessimistic or practical), its
  endgames' depth and time per turn; the endgame's depth and time per
  turn; and, under Advanced, the sims. Volunteering keeps Woogles'
  settings.

- **Deeper endgames in analyses.** A game's analysis, volunteering's
  too, solves endgames 14 plies deep (it was 7), up to 5 minutes a turn
  (it was 3); a turn stopped by its time answers with the last depth it
  finished.

- **Choose, game by game, whose moves a batch analyzes.** Analyzing one
  player's moves, List the games shows, for each of the batch's games,
  how many of the opponent's moves have their whole rack recorded; tick
  a game to analyze both players' moves in it. Games whose opponent's
  racks are all recorded, such as Woogles games, start ticked.

- **Moves recorded from part of a rack are skipped.** The app's
  analyses no longer judge a move whose record gives only some of the
  rack it was made from, as a game typed from a scoresheet often does.

- **Delete a batch.** A batch in the library can be deleted with its
  games' analyses, or alone, its games staying in the library.

- **Explanations after a sim that stopped early.** A sim that stops once
  the best play is clear lists its pick first, and the pick counts final
  spread a little as well as win %, so a play it couldn't tell apart may
  show a slightly higher win %. The explainer told the model the plays
  were in win-% order when that sim's budget ran out before any play was
  preferred; it now says the first is the sim's pick. The sim's help
  explains the pick.

## Sims, reads, endgames and pre-endgames

- **Pre-endgames where both sides solve.** `peg -model practical` (in the
  app's pre-endgame settings, How the opponent plays) has you and your
  opponent each solve the pre-endgame from what you can see, at every turn,
  rather than assuming an opponent who knows the bag. `peg export` writes
  a pre-endgame's results, order by order, to a file. The app's
  pre-endgame panels name the model a result is for; hover over it for
  what it means.

- **Pre-endgame explanations, reworded and finished.** An order's
  explanation in the app says who plays what, what the player on turn
  doesn't know, and whose result each one is. An order whose line has a
  later turn of yours with tiles in the bag now goes on to the endgame
  after it and the final score; it used to stop at that turn.

- **Pre-endgames use every thread to the end.** The last play of a solve,
  often a pass, was left to one thread; the others now help with its
  replies. Up to three times faster where that was most of the time.

## The board and the app

- **Going out waits for the final pass.** Under a challenge rule other
  than void, a play that went out showed "Game over" with nothing to do,
  so the rack points were never added, and the exported GCG lacked them.
  The opponent's turn now offers Let it stand or Challenge…, and a record
  that stops just after a player went out ends with the rack points.

- **Challenge bonuses written into a play's score.** Quackle and many
  scoresheets add a challenge bonus to the play's score, so the play
  looked misscored by 5 or 10 points. The misscore notice now asks
  whether it was challenged, and if so gives the play its board score
  and the bonus on its own line, the totals unchanged.

- **Woogles games keep their challenge rule.** A game loaded from
  Woogles gets its real challenge rule rather than a guess.

- **A game's lexicon, where its record names none.** A GCG without a
  `#lexicon` line is read as the default lexicon. A game whose tiles fit
  others too (a CSW game read as NWL23) now says so when it loads, with
  a button to read it as another; one whose tiles don't fit the default,
  such as a German game, names the lexicons they fit and offers to load
  it as one. A batch has a lexicon for such games, and its game list
  shows each game's lexicon, to change it game by game.

- **Cross-tables games load whatever the default lexicon.** A
  cross-tables game is read in its page's dictionary from the start; with
  a non-English default lexicon, every one used to fail to load.

- **Quitting asks first.** Closing the window with changes not saved as
  a GCG offers Save…, Quit without saving or Cancel.

- **Errors you can see.** They float at the top of the window until
  closed; in the right-hand panel, a side panel opened over them hid
  them.

- **See what changed.** After an update, the header offers "See what
  changed in" the new release: the notes of every release since the one
  you last ran. About → Release notes has them all.

- **A rack that doesn't fit the move played cuts the game there.** In a
  game loaded from a record, setting a rack the move played couldn't
  have come from used to be refused. Now, as in Quackle and Woogles'
  editor, the game ends at that turn with the rack you set, to play on
  from; load the game again to get its later moves back. A rack that
  fits, such as the whole rack where the record has part of it, is set
  in place as before.

- **Keyboard shortcuts, and a list of them.** The keyboard button at the
  top of the app (or the ? key) lists every shortcut. New ones, some
  from Quackle: Ctrl+G generates the moves, Ctrl+T makes the best of
  them, Ctrl+M starts a sim (with the bag empty, solves the endgame) or
  stops the search running, Ctrl+Enter submits a play as Enter does,
  Shift+Enter pins it to the move list instead, and Ctrl+B, Ctrl+F,
  Ctrl+Home and Ctrl+End go through the game. On a Mac, Ctrl is ⌘, but
  for Ctrl+M (Control+M).

- **Moves of the tiles you know.** Where you've set only some of a
  player's rack, as when annotating from a scoresheet, Generate moves
  lists the plays of those tiles alone, so a play you know was made is
  easy to find by its score. The rest of the rack is still drawn at
  random for sims and the other searches, which need a whole rack.

- **A note before its move.** The note box shows on a turn before its
  move is made, two lines tall; a note written there is saved with the
  move you make. Notes are no longer auto-corrected or spell-checked.

- **The last play stands out.** The Lagoon board shows the last play's
  tiles in a darker shade, as Studio does; on Studio's black tiles the
  last play is a dark gray rather than a light one.

- **Endgames are solved.** The app and the guide say endgames are
  solved, not searched; the sims' setting is now "Solve endgames from".

## The shell

- **Rack tables are kept on macOS.** With `RackTables true`, the engine
  couldn't save a rack table over 2 GB on a Mac, so it made it again,
  about 35 seconds on every core, on every run. It now saves it once.

## Installing and updating

- **Linux on older CPUs.** v1.0.2's Linux app wouldn't start on a CPU
  without AVX2 ("CPU ISA level is lower than required"). It now runs on
  any x86-64-v2 CPU, as the engine and the shell already did.

# v1.0.2 (December 2026)

- **The speed test works on a new computer.** Volunteering's speed test
  sims an NWL23 position, and where NWL23 hadn't been downloaded yet it
  failed with "No nwl23 lexicon found". It now downloads NWL23 first.
- **A play in a game's analysis can be submitted or pinned.** Pointing at
  one of a turn's best plays shows it on the board; clicking it now keeps
  it there with Submit and Pin, which used to vanish as the pointer left
  the list. Submitting it makes a variation.
- **No console windows on Windows.** The engine opened a black console
  window whenever the app started it, and so did the app's check of the
  installed version. Both now run without one; the app reads the
  installed version from a file instead of asking Macondo's shell.

# v1.0.1 (December 2026)

- **Updating finishes.** Once an update was installed, its "Restart now"
  button kept spinning and could not be clicked. It can now. Updating from
  v1.0.0 to this release still shows the spinning button (v1.0.0's notice
  does the updating): the update is installed by then, so quit Macondo and
  open it again.

# v1.0.0 (December 2026)

Macondo is now a desktop app, on a new engine.

- **A new engine, written in Zig.** Every search (move generation, sims,
  reads, endgames, pre-endgames, the bots and the value nets) moved from Go
  to a new engine, `macondo-zig`, which Macondo drives over SIU, an open
  protocol for crossword game engines. It is more than twice as fast as
  v0.14, and as fast as MAGPIE in every mode: move generation, sims,
  endgames and pre-endgames all run at MAGPIE's speed, and in our
  measurements slightly faster.
- **The desktop app**, for macOS, Windows and Linux:
    - A 2D and 3D board; games loaded from GCG files, Woogles and
      cross-tables, or entered by hand (racks, exchanges, passes,
      challenges, notes, variations), exported to GCG or PNG.
    - Live views of every search: sims with heat maps, score histograms,
      replies and follow-ups; reads; endgame lines stepped through on the
      board; pre-endgames with an explorer for each play's outcomes.
    - Game analysis and the library of analyzed games, volunteer mode,
      the AI explainer, and the value nets' column in the move list.
    - Settings for lexica, value nets, the engine and the explainer, shared
      with the shell.
- **Easy installation.** Download the app for your computer and open it:
  it installs itself, without administrator rights, and updates itself.
  Lexica (word graphs and leave values), value nets and ONNX Runtime are
  downloaded the first time they are needed.
- The value nets run inside the engine, on your CPU or on a Triton server.
- Pre-endgame values (like Quackle's, but fitted in two rounds of 50,000 of
  Macondo's own games) on by default, in move evaluation, sims and reads.
- The pre-endgame solver stops early on plays that can't do better, and
  finds results many times faster.
- Sims in analysis search the endgames of their rollouts when the bag is
  nearly empty.
- The shell still ships beside the app, for autoplay, scripting and
  puzzles.

# v0.14.0 (Nov 18, 2026)
- **Sims about 2.2x faster**, with the same results, from movegen work
  ported from or prompted by MAGPIE. Sims also stop sooner by default: they
  use best-arm identification (ported from MAGPIE), which takes about 28%
  less time per sim at the depths the bots use, at the same strength.
- **Much faster endgames:** MAGPIE's speedups (up to twice as fast on one
  thread) and a new parallel search (PV splitting), now the default for
  multi-threaded solves. A transposition-table bug that sometimes gave
  wrong endgame values is fixed.
- **Transformer value nets** replace the CNN, with a net for each lexicon:
  against HastyBot, `macondo-tf` (NWL23) wins 58.42%, `macondo-tf-csw`
  (CSW24) 58.55% and `macondo-tf-spanish` 58.21% (the CNN: 52.5%). One
  forward pass per candidate plays as well as a 2-ply sim. The nets are
  downloaded from Hugging Face when first used.
- **Better reads:** inference now computes a complete probability for every
  leave the opponent could have kept, with its sharpness fitted to real
  games, and sims draw the opponent's rack from it.
- **Sims search their endgames** with one or two tiles in the bag, instead
  of playing them out with static moves, which got the winner wrong in
  about one close endgame in twelve.

# v0.13.0 (Apr 25, 2026)
- Up to 4x (!)faster Monte Carlo simulations, thanks to John O'Laughlin for implementation of faster algorithms.
- Improve inference algorithm to be more Bayesian and mathematically correct; results in a 52%+ win-rate vs EliteBot (BestBot)
- Fix n-peg bug for n >= 1; can now solve pre-endgames exhaustively even for plays that leave tiles in the bag. Note that it is very slow.
- Pre-endgame speedups, up to twice as fast in some cases
- Speed improvements to endgame of up to ~20% (using smaller word graphs built on demand)

# v0.12.0 (March 2, 2026)
- CNN can beat HastyBot ~52.6% of the time
- Move explainability with Generative AI (`help explain`)
- 3D board renderer (`help render`)
- A variations system to allow us to try out different lines (`help var`)
- ABDADA endgame algorithm can speed up endgames by 1.5x or more
- Built-in full game analysis (`help analyze`) and a volunteer mode for donating computing power to analyze Woogles games (`help volunteer`)

# v0.11.0 (June 22, 2025)
- A CNN that can beat HastyBot ~51.5% of the time. See the README for how to use it.
- Heat maps and in-depth sim stats (`help sim`)
- A more accurate inference algorithm using Monte Carlo sims(`help infer`)
- Improved NWL/CSW leaves

# v0.10.0 (November 22, 2024)
- Heat maps (in CLI) and in-depth sim stats for Monte Carlo
- Multiple variations support for endgame (see option `-multiple-vars`)
- Argument support for Lua scripts
- More correct statistical tests for Monte Carlo stopping condition
- Spanish rules and lexicon support
- CSW24 support
- Default lexicon set to NWL23

# v0.9.0 (April 3, 2024)
- Generic N-in-the-bag pre-endgame, with N up to 6
    - When a pre-endgame play shows up as a win for a given set of tiles in the bag, it is always a sure win in this case, provided we play our best endgame.
    - For bag-emptying plays, it is always correct.
    - For non-bag-emptying plays, it is almost always correct. A bug fix in the future will make it always correct.
        - The issue is if the bag is still not empty by the time it is our turn again. Macondo will not solve the inner/recursive pre-endgame exactly, but will instead optimize and find any win for ourselves. This is wrong.
    - Overall it is very slow for N > 1, especially if we're examining non-bag-emptying plays. See `help peg` for more options.
- Endgame speedups of 2x or more in some cases:
    - Endgame LazySMP implementation can now use 8-10 threads or so for best performance, due to aspiration search in multithreaded mode
    - Added PVS/Negascout for an extra speed boost to the endgame
- Many other bug fixes and improvements to memory usage, speed, etc.

# v0.8.0 (Jun 26, 2023)
- Made LazySMP implementation a bit better (can now use around 6 threads for best
endgame performance)
- Fully exhaustive 1-in-the-bag pre-endgame implementation.

# v0.7.0 (Jun 16, 2023)
- Many bug fixes from the last refactor
- Significant (can be 20X or more) speed increase in endgame engine for complex endgames.
- Allow endgames to be multi-threaded. (Use up to 3-4 threads. Any more makes it slower).

# v0.6.0 (Mar 19, 2023)
- Significant refactoring
- Support multi-letter tiles (for Catalan)
- Use KWG and KLV files instead of old gaddag/olv leave files
    - Requires use of wolges for now (https://github.com/andy-k/wolges) for kwg/klv file generation
- Speed up Monte Carlo sim by about 40%; make it zero-allocation

# v0.5.0 (Mar 8, 2023)
- Macondo is now in beta. It still is command-line only, however.
- Add an "infer" command that attempts to infer what your opponent kept
- Add inference-based Monte Carlo simming
- Add a new simming bot for autoplay and other uses

# v0.4.13 (Jan 28, 2023)
- Changes to puzzle maker for liwords; add a total equity loss limit
- Remove obsolete protobuf fields
- A few bug fixes

# v0.4.9 (Aug 20, 2022)

- Drastic optimizations to speed, allocation, and memory usage
- Experimental win% calculation

# v0.4.5 (rc)

- Add challenge rules and `challenge` command to the shell to handle these.
- Add end-of-game pass/challenge if challenge rule is not VOID.

# v0.4.4 (May 24, 2020)

- Add opp score to autoplay log
- Add bingo tracking in autoplay log and stats
- Create code for configurable pre-endgame heuristic values. Current heuristics are blank but can be iterated on.
- Create utility functions to return all words created by a play, and to validate a play's legality (not word legality but rule legality)
- Fix a few GCG import and export issues

# v0.4.3 (May 7, 2020)

This is a code organization release with no new features.

protobuf files have been moved around for ease for importing by other projects.

# v0.4.2 (May 6, 2020)

Bug fix and enhancement release

- Include NWL18 gaddag by permission
- Changed the semantics of `add` by only allowing it to add on to a list of plays, but not commit the play
- Added a `commit` command, which does what `add` used to do
- Refactored game history with protobuf to fix various bugs and hacks. It is much cleaner now.
- Added a lot of helpful options to `autoplay` command
- Add a `sim continue` command to allow a sim to continue from where it left off
- Add a `sim trim` command to delete bottom performers of a simulation.
- Add an `export` command to allow saving to a .gcg file
- `add` and `commit` commands are less picky about including the "through" letters in the play, as opposed to requiring a `.` character for these letters
- Add a `setlex` command to set the lexicon of a game after loading it
- Add color board display for terminals that support it
- Fix bug where character encoding for GCGs containing CRLF characters was misparsed
- Various other usability fixes

# v0.4.1 (Apr 9, 2020)

Bug fix release

- Fixed shell `sim` command so we can do 3-ply and above
- Display endgame results in a nicer format
- Allow `add exchange ABC` and `add pass` commands to exchange and pass
  without move generation
- Default to info-level logging (turn on debug with DEBUG=1 environment variable)
- Keep text on board within a small horizontal range for smaller windows

# v0.4.0 (Apr 7, 2020)

The first pre-alpha version.

- Added Monte Carlo simming
- Added `autoplay` to the shell interface
