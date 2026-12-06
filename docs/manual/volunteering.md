# Volunteering

- [Back to Manual](/macondo/manual)
- [Back to Main Page](/macondo)

## What is it?

Woogles players can ask for a computer analysis of their games: each turn
simmed (or, near the end, solved), the best play found, and what the move
made cost. Those analyses are made by volunteers' computers. When you
volunteer, Macondo asks Woogles for a game waiting to be analyzed, analyzes
it, sends the analysis back to Woogles, where the players see it, and asks
for the next. When no game is waiting, it asks again every 30 seconds.

Woogles takes analyses only from Macondo's releases.

## Your Woogles API key

Woogles knows your computer's analyses by your API key. Get it on Woogles,
under Settings, API. Macondo keeps it as `woogles-api-key` in its
`config.yaml`.

## Is my computer fast enough?

The speed test sims an opening position for five seconds and says how many
moves a second your computer simmed; at least 75,000 is recommended. If
yours makes fewer, closing programs that keep the processor busy may help,
as may plugging in a laptop; a slower computer still helps, but each game
takes it longer.

## In the app

The **Volunteer** button at the top opens the volunteer page: your API key,
how many of your computer's cores the analysis uses, the speed test, and
**Start volunteering**.

While it volunteers, the app shows the game being analyzed: the board at
the turn under analysis with the move made there, the sim's leading plays
beside it as they come in (point at one to see it on the board), and each
turn analyzed, with the best play and what the move made cost. Nothing else
can be done in the app until you stop. **Stop volunteering** stops after the
game under way, which is finished and sent first, or at once, which hands
the game back to Woogles for another volunteer. If nothing is being
analyzed, it stops at once.

The analyses are kept on Woogles, not on your computer: the page's
**History** notes only which games you analyzed. It lists them the latest first:
when, the players, the lexicon, the turns and the time each took, with the
total of games and time. A game's ID opens its analysis on Woogles. A game
that couldn't be analyzed (a corrupt record, or a turn that failed twice)
is listed too; Woogles was told why, and it isn't given to another
volunteer to fail the same way. The history is `volunteer-history.jsonl`,
beside the app's settings.

## In the shell

```
macondo> setconfig woogles-api-key YOUR_API_KEY
macondo> speedtest
macondo> volunteer
```

`volunteer -threads 4` analyzes on 4 threads (by default, all your cores).
`volunteer stop` stops after the game under way. Unload any game first
(`unload`); the shell refuses its own searches while a game is analyzed.
