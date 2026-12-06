# Game analysis and the library

- [Back to Manual](/macondo/manual)
- [Back to Main Page](/macondo)

## A game's analysis

In the app, **Analyze game** (beside the scorecard) compares every move of
the game shown with the best the engine finds: a sim while there are more
than seven tiles in the bag, a longer one down to two, the pre-endgame with
one, the endgame with none. The report gives each player's mistakes by
size, their mistake index (0.2 for a small mistake, 0.5 for a medium one, 1
for a large one; lower is better) and the rating it suggests, their chances
across the game, and each turn's best plays. The shell's `analyze` makes
the same analysis.

## The library

An analysis of a game loaded from a GCG file, Woogles, cross-tables or a
web address, unedited, is kept in Macondo's analysis store, `analysis.db`
in the data folder, which the shell's `analyze` and `analyze-batch` share.
The game shows its analysis again whenever it's loaded.

The **Library** button at the top opens what the store holds:

- **Games:** every game analyzed, the latest first, with each player's
  mistake index. Search by player, file name or game ID, or pick a batch or
  a player. **Open** loads the game with its analysis; the bin deletes the
  analysis (never the game's file).
- **Batches:** a batch analyzes games one after another and keeps each in
  the library under the batch's name. Give it a name and its games, one
  per line: a GCG file or a folder of them (every `.gcg` inside, subfolders
  too), `woog:<id>` or a Woogles game's or annotated game's address,
  `xt:<id>` for cross-tables, or a GCG's web address. It can analyze both players' moves
  or only those of the player you name (as the games name them). A game
  already in the library joins the batch as it is, unless you ask for it
  to be analyzed again. Nothing else can be searched while a batch runs;
  stopped, the games done stay in the library, and the one under way isn't
  kept. Each batch lists its players with their games, average mistake
  index and the rating it suggests.
- **Players:** a player's games, with their average mistake index, the
  rating it suggests and the last ten games' average, and a chart of their
  mistake index game by game, in the order analyzed, with the average of
  the last five. A game clicked on the chart opens.

Games you analyze for Woogles as a volunteer aren't kept here: their
analyses are on Woogles (see [Volunteering](/macondo/manual/volunteering.html)).
