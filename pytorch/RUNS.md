# Run ledger

One line per model or experiment in the value-net program, newest last.
The narrative and the numbers' provenance are in `experiments.md`; this is
the map. Every match is 100,000 game pairs vs HastyBot, NWL23 unless noted,
FastMlBot ranking HastyBot's top 50 plays by the net; "± " is the 95%
interval half-width of the per-pair win share (1.96 standard errors; the
SE of a 100k-pair match is 0.09, of the difference of two matches 0.13). Spread is FastMlBot's average final spread per game. Matches before 11/7 had static endgames on both sides; see "Endgames" below. Every match before 12/2 ran with two autoplay input bugs; see "Autoplay input fixes" below.

## Data sets (turn logs in `~/data`, gzipped)

| name | games | how generated | used by |
|---|---|---|---|
| file 5 (`autoplay-softmax-v-hasty-5`) | ~? | June 2025 temperature bot vs HastyBot, NWL18 (deleted 11/5) | heads2 (table labels) |
| fresh | 27M | temperature bot vs HastyBot, NWL18, greedy endgames (deleted 9/27) | fresh |
| nwl23 a+b+c | 54M | temperature bot (top 50, softmax T=1 while bag>60) vs HastyBot, NWL23; quick 2-ply endgames for the temperature bot only (deleted 11/5) | nwl23, nwl23s, nwl23st, stream |
| open | 27M | HastyBot vs HastyBot, first K~Exp(2) plies softmax(T=3) over top 50, then greedy; static endgames | open, streamopen, nwl23p3 (alone, 3 positions per game) |
| open2 | 27M | same as open, generated 9/28 | streamopen |
| open3 | 27M | same as open, generated 10/23 | nwl23big, nwl23l12 |
| csw24open, csw24open2 | 27M each | same as open in CSW24, generated 10/19 on the MAGPIE movegen branch | every CSW24 run |
| csw24open3 | 27M | same, generated 10/20 | csw24big, csw24huge, csw24l12, csw24l12huge, csw24rel, csw24l12rel |
| csw24open4 | 27M | same, generated 10/22 | csw24huge, csw24l12huge |
| file2017open | 27M | same as open in FILE2017 (Spanish, 28 letters), generated 10/22-24 | spanish (3 positions per game) |
| nwl23qe | 27M | same as open, but close endgames (bag empty, spread within 60) played with the quick 2-ply search (cap 250 ms); MAGPIE build with the HastyBot fix, generated 11/5-6 (~440 games/s on 12 threads) | nwl23qe |
| nwl23ms | 27M | same as open (static endgames) on the MAGPIE build, generated 11/7: the build control for nwl23qe | nwl23ms |

Labels in every run since `result`: the mover's true game result (WDL) and
spread to the end, one position per game drawn uniformly from turns 1..30
(from the last sampled ply for openings games), empty-bag draws skipped.
The producer replays half of all games transposed.
Every HastyBot-vs-HastyBot set above has static endgames, although its
config asks for quick 2-ply ones: autoplay skipped HastyBot's quick
endgame until it was fixed. The net-vs-net games had real ones. Every
shipped net before nwl23qe learned from static endgames.

## Models

A rerun of nwl23big with a new seed played it level (49.97 ± 0.16, nwl23bigb below), so differences between runs beyond the match interval come from the recipe, not from training noise.

| tag | date | data | recipe change under test | steps | paired win rate | spread | notes |
|---|---|---|---|---|---|---|---|
| tf | 9/19 | file 5, table labels | transformer instead of CNN | 79.5k | 52.33 ± 0.22 | | = CNN plateau (52.5) |
| 1head | 9/20 | file 5 | value head only, 25k steps | 25k | 50.98 ± 0.18 | -9.3 | short-run control |
| heads | 9/20 | file 5 | + spread/wdl/opp heads, nominal weights | 25k | 51.76 ± 0.18 | -5.8 | heads help at equal steps |
| heads2 | 9/21 | file 5 | gradient-balanced aux heads (share 0.15) | 79.5k | 53.19 ± 0.18 (NWL18), 53.31 ± 0.18 (NWL23) | -2.7 | best before spatial heads |
| gen1 | 9/22 | file 5 | rollout labels (16x2-ply, net at leaf) | | 52.03 ± 0.18 | -4.6 | uniform opp racks: optimistic |
| result | 9/22 | 5.4M pos | true result, one pos/game | | 50.98 ± 0.18 | -10.7 | too little data |
| fresh | 9/24 | fresh 27M (20M pos) | true result, WDL primary | 49k | 53.10 ± 0.18 | -2.6 | |
| nwl23 | 9/26 | nwl23 54M (36.4M pos) | + quick endgames, NWL23, more games | 53k | 53.13 ± 0.18 | -1.4 | more games: no gain |
| **nwl23s** | 9/27 | nwl23 (36.4M pos) | **+ four per-square placement heads** (share 0.1) | 53k | **57.17 ± 0.18** (replication 57.13 ± 0.40) | +1.2 | archive `~/data/results/nwl23s-spatial-heads` |
| nwl23s + decided rule | 9/28 | same model | bot ranks decided games by expected final spread | | 57.00 ± 0.18 | +8.5 | rule is win-neutral, +7.3 spread; on for every match since |
| nwl23st | 9/28 | nwl23 (36.4M pos) | + per-batch transpose 0.5 | 53k | 57.30 ± 0.18 | +9.1 | +0.30 over decided-rule nwl23s (2.3 SE, p ~ 0.02); dropped at the time as not significant, see the 10/1 correction |
| open | 9/28 | open 27M (17.9M pos) | sampled-openings games (clean labels), cache | 25k | 56.07 ± 0.18 | +7.2 | half the positions and steps of nwl23s; not a verdict on the scheme |
| **stream** | 9/29-30 | nwl23 54M, streamed | 6 passes, fresh turn per game per pass, no cache | 101k | **57.55 ± 0.18** | +9.3 | best so far; +0.55 (SE 0.13, 4 SE) over nwl23s + decided rule (twice the steps, fresh positions) |
| **streamopen** | 9/30-10/1 | open+open2 54M, streamed | same as stream on openings games (batch 256x8 --compile) | ~100k | **57.65 ± 0.18** | +9.5 | +0.10 (SE 0.13) vs stream: the opening scheme makes no measurable difference |
| streamopen top 100 | 10/1 | same model | bot ranks the top 100 plays instead of 50 (`MACONDO_ML_TOPN=100`) | | 57.64 ± 0.18 | +9.0 | no gain over 50 candidates (57.65), at 1.9x the match time; keep 50 |
| streamopen + energy extras | 10/4 | same model | top 50 + 10 lowest/10 highest ΔE plays outside it (`MACONDO_ML_ENERGY_EXTRA=10`) | | 57.44 ± 0.18 | +9.2 | no gain (-0.21, 1.6 SE); extras unfloored |
| simft | 10/9 | streamopen + 485k sim-label groups | fine-tune 10k steps, listwise rank loss (SE-aware teacher, tau 2, weight 1) | 10k | 57.48 ± 0.18 | +8.8 | -0.17 vs streamopen; no gain |
| simft2 | 10/10 | same | rank-share 1 (gradient-balanced), tau 1 | 10k | 57.18 ± 0.18 | +8.4 | -0.47 (3.6 SE): full-list ranking hurts |
| own | 10/10-11 | open+open2 54M, streamed | streamopen recipe from scratch + 2 ownership heads (self_own/opp_own, `-ownership`, `MACONDO_OWNERSHIP=1`) | 101k | 57.65 ± 0.18 | +9.3 | identical to streamopen (57.65): ownership adds nothing |
| simft3 | 10/15 | streamopen + 1.26M sim groups (top 16, full labels) | pair loss (best vs each, gap/SE weight), rank-share 1, tau 1, 5070 Ti | 10k | 56.97 ± 0.18 | +6.3 | -0.68 (5.2 SE) vs streamopen: worse |
| simft4 | 10/15 | streamopen + 1.26M sim groups (top 16, full labels) | top-4 listwise loss (SE-aware target on the sim's top 4), rank-share 1, tau 1, 5070 Ti | 10k | 57.52 ± 0.18 | +8.9 | -0.13 (1 SE) vs streamopen: level; sim distillation closed |
| nvnft | 10/16 | streamopen + 3M net-vs-net games (streamopen self-play) 50/50 with 3M open2 games | fine-tune 11k steps, lr 1e-4, final weights, 5070 Ti (4,180 pos/s) | 11k | 57.07 ± 0.18 | +8.9 | -0.49 (3.8 SE) vs hastyft: worse vs Hasty, but beats hastyft head to head 50.30 ± 0.16 (3.7 SE) and streamopen 50.37 ± 0.16 (4.6 SE) |
| hastyft | 10/16 | streamopen + 3M fresh HastyBot games (control) 50/50 with the same 3M open2 games | same as nvnft | 11k | 57.56 ± 0.18 | +9.2 | -0.09 vs streamopen: level (more Hasty data, no change) |
| nvnscr | 10/16 | 3M net-vs-net games only, from scratch | streamopen recipe, 20k steps (~20 passes), best val; shared the GPU with a match 11:45-14:45 | 20k | 54.45 ± 0.18 | +5.0 | -0.94 vs hastyscr (vs Hasty); loses head to head too, 49.64 ± 0.17 (4 SE) |
| hastyscr | 10/16 | 3M HastyBot games only, from scratch (control) | same as nvnscr | 20k | 55.39 ± 0.18 | +5.9 | the Hasty-games control: better vs Hasty |
| student6 | 10/16-17 | MAGPIE's distillation of streamopen (6 layers, jvc56/MAGPIE@569cfe09) | imported (import_magpie_student.py, parity 4e-7), TensorRT fp16 | | 55.80 ± 0.18 | +7.1 | -1.85 vs streamopen vs Hasty; streamopen head to head 48.07 ± 0.17; generation only +6% faster (bottleneck is not the GPU) |
| csw24stream | 10/19-20 | csw24open + open2 54M, CSW24 | streamopen's recipe in CSW24 | 95k | 57.73 ± 0.18 | +9.4 | the CSW24 baseline; CSW24 matches from here on |
| macondo-tf in CSW24 | 10/20 | (the NWL23 net, streamopen) | baseline: the NWL23 net playing CSW24 | | 57.13 ± 0.18 | +9.0 | csw24stream beats it head to head only 50.13 ± 0.16 (n.s.) |
| csw24canon | 10/20 | same | no transposed games (`-transpose-games=false`) | 95k | 57.51 ± 0.18 | +8.9 | head to head vs csw24stream 49.92 ± 0.16: keep the game-level transpose |
| **csw24big** | 10/20-21 | csw24open..open3 81M | 81M games instead of 54M, 6 passes; producer died at 134k of 144k, best checkpoint (130k, learning rate ~1% of peak) used | 130k | **58.06 ± 0.18** | +10.3 | head to head vs csw24stream 50.62 ± 0.16 (7.7 SE): more games win; shipped as macondo-tf-csw |
| csw24flip | 10/21-22 | csw24open + open2 54M | per-batch transpose 0.5 on top of the game-level one | 95k | 57.60 ± 0.18 | +9.5 | head to head vs csw24stream 50.08 ± 0.16: no gain |
| csw24huge | 10/22-23 | csw24open..open4 108M | 108M games, 6 passes, from scratch | 192k | 57.66 ± 0.18 | +9.5 | head to head vs csw24big 49.58 ± 0.16: worse; more than 81M games does not pay |
| **nwl23big** | 10/23-24 | open + open2 + open3 81M, NWL23 | streamopen's recipe on 81M games (the csw24big change in NWL23) | 149k | **58.14 ± 0.18** | +10.5 | head to head vs streamopen 50.63 ± 0.16: replicates CSW24; shipped as macondo-tf |
| **csw24l12** | 10/24-26 | csw24open..open3 81M | 12 layers x 256 (8 heads) instead of 8 x 192; batch 128 x 16 to fit memory (same 2048) | 144k | **58.55 ± 0.18** | +10.9 | head to head vs csw24big 50.37 ± 0.16 (4.6 SE); best validation WDL 0.4894 vs 0.4897; matches ~1.6x slower |
| csw24l12huge | 10/26-28 | csw24open..open4 108M | csw24l12 on 108M games | 192k | 58.72 ± 0.18 | +11.7 | head to head vs csw24l12 50.08 ± 0.16: level (validation WDL level too); 108M does not pay at 12 x 256 either |
| **nwl23l12** | 10/28-29 | open + open2 + open3 81M, NWL23 | csw24l12's net (12 x 256) on nwl23big's games | 151k | **58.42 ± 0.18** | +11.1 | head to head vs nwl23big 50.64 ± 0.16 (8 SE); vs Hasty +0.28 over nwl23big (2.2 SE); best validation WDL 0.48770 vs 0.48784; replicates csw24l12 |
| csw24rel | 10/30-31 | csw24open..open3 81M | csw24big + a learned attention bias per head by square-to-square (row, column) offset (`--rel-bias`); ~22% slower to train | 144k | 58.27 ± 0.18 | +10.9 | head to head vs csw24big 50.24 ± 0.16 (3 SE): small gain, less than 12 x 256 (50.37); best validation WDL 0.4895 = csw24l12's 0.4894 |
| nwl23p3 | 10/31-11/1 | open 27M, NWL23 | nwl23big with 27M games and three distinct turns per game each pass (`-picks 3`) instead of 81M games and one: same rows, same steps | 151k | 58.36 ± 0.18 | +10.6 | head to head vs nwl23big 50.10 ± 0.16: level; validation WDL level (0.4879). A position from a game already sampled is worth as much as one from a new game, so expensive games (net vs net) need a third as many |
| nwl23bigb | 11/1-2 | open + open2 + open3 81M, NWL23 | none: nwl23big again (only the random initialisation and the drawn turns differ) | 149k | 58.16 ± 0.18 | +10.1 | head to head vs nwl23big 49.97 ± 0.16: two runs of one recipe play level, so a head-to-head ± of 0.16 is the yardstick for recipe changes |
| csw24l12rel | 11/2-4 | csw24open..open3 81M | csw24l12 + the csw24rel offset bias (`--rel-bias`); ~24% slower to train | 144k | 58.65 ± 0.18 | +11.5 | head to head vs csw24l12 49.98 ± 0.16: level; the bias helps 8 x 192 but not 12 x 256; best validation WDL 0.4893 vs 0.4894 |
| **spanish** | 11/4-5 | file2017open 27M, FILE2017 | the nwl23p3 recipe (8 x 192, `-picks 3`, ~48M rows a pass) in Spanish: 28-letter features (91 planes, 76 scalars) | 141k | **58.21 ± 0.18** | +12.7 | vs HastyBot in FILE2017; in line with the English 8 x 192 nets (nwl23big 58.14, csw24big 58.06), so the recipe carries over to another alphabet unchanged |
| nwl23qe | 11/6-7 | nwl23qe 27M, NWL23 | nwl23p3 with games whose close endgames were searched instead of played statically (MAGPIE build) | 151k | 57.97 ± 0.18 static endgames; **58.36 ± 0.18** both sides searching | +10.1 / +10.0 | head to head vs nwl23p3 49.48 ± 0.16 with static endgames, 50.11 ± 0.16 with both sides searching; see "Endgames" |
| nwl23ms | 11/7-8 | nwl23ms 27M, NWL23 | nwl23p3 on static-endgame games from the MAGPIE build: the build control for nwl23qe | | 57.46 ± 0.18 | | head to head vs nwl23p3 48.89 ± 0.16; a bad training run, not bad data (validation worsened after 88k; nwl23p3 beats it on nwl23ms's own held-out games) |
| nwl23qel12 | 11/8-10 | nwl23qe 27M, NWL23 | nwl23l12's net (12 x 256) on nwl23qe, `-picks 3`; final weights, validated on held-out nwl23qe games | 149k | 58.50 ± 0.18 | | both sides searching endgames; shipped nwl23l12 58.43 ± 0.18 under the same match; head to head vs nwl23l12 50.00 ± 0.16: level |
| nwl23qe54 | 11/12-13 | nwl23qe + nwl23qe2 54M, NWL23 | nwl23qel12 on 54M games, 3 passes | | 58.47 ± 0.18 searching; 58.20 static | | head to head vs nwl23qel12 50.13 ± 0.16: 54M adds nothing over 27M; ~0.2 worse than nwl23l12 when nobody searches |
| csw24qe54 | 11/13-14 | csw24qe + csw24qe2 54M, CSW24 | csw24l12's net on 54M searched-endgame games, 3 passes | 144k | 58.54 ± 0.18 | | both sides searching; shipped csw24l12 58.45 ± 0.18 under the same match; head to head 50.00 ± 0.16: level |
| nwl23preft | 11/16 | nwl23qe 27M, NWL23 | fine-tune of nwl23l12, 11k steps, lr 1e-4, final weights; producer draws 30% of games as pre-endgame games (`-pre-bag-max 6 -pre-share 0.3`: every turn with 1-6 tiles in the bag), so ~50% of rows are pre-endgame vs ~8% | 11k | 58.55 ± 0.18 | | both sides searching; head to head vs nwl23ctlft 50.06 ± 0.14 (100k pairs): no gain; see "Pre-endgame" |
| nwl23ctlft | 11/16 | nwl23qe 27M, NWL23 | the control for nwl23preft: the same fine-tune with the normal producer | 11k | | | head to head vs shipped nwl23l12 from close bag 1-3 positions 50.16 ± 0.31: level |

## Against the sim

Head-to-head matches between FastMlBot and `SIMMING_BOT_NO_EG` with a fixed
sim depth (`-fixedsimplies`, the same depth every turn), NWL23, game pairs.
For scale, the 2-ply sim alone scores 58.62 ± 1.61 vs HastyBot (1,250 pairs).

| net | sim | pairs | net's win % | spread | notes |
|---|---|---|---|---|---|
| streamopen | 2-ply, 100 plays | 1,250 | 49.04 ± 1.56 | | static endgames for both bots |
| nwl23l12 | 2-ply, 50 plays (`-simplays`) | 5,000 | 49.94 ± 0.78 | -0.6 | both rank the top 50 by equity and play quick 2-ply endgames (margin 60, cap 250 ms); level: the net matches a 2-ply sim with one forward pass per move |

## Bot changes that affect matches

| date | change | effect |
|---|---|---|
| 9/24 | quick 2-ply endgame search in autoplay bots (margin 60) | game generation only |
| 9/28 | decided-game rule (`ai/bot/mlrank.go`): when the best value is beyond ±0.97, near-ties ranked by spread after the play + predicted spread change; Triton client requests the spread head | win rate unchanged, +7.3 spread/game; every match from nwl23st on |

## Endgames

A net predicts the result of the game as it will be played out, endgame
included. Labels from static endgames fit a bot that plays its endgames
statically; labels from searched endgames fit a bot that searches them.
The bot that ships searches or solves its endgames, so games are generated
with the quick 2-ply endgame search and matches are played with it on for
both sides (`-quickendgame 2 -quickendgamemargin 60 -quickendgamecap 250`,
with a build that has the HastyBot fix; earlier builds left HastyBot
static whatever the flags).

| match, 100k pairs | static endgames, both sides | quick endgame search, both sides |
|---|---|---|
| nwl23qe (searched-endgame games) vs HastyBot | 57.97 ± 0.18 | **58.36 ± 0.18** |
| nwl23p3 (static-endgame games) vs HastyBot | 58.36 ± 0.18 | 57.90 ± 0.18 |
| nwl23qe vs nwl23p3, head to head | 49.48 ± 0.16 | 50.11 ± 0.16 |

Each net is strongest under the endgame play its labels came from, a swing
of ~0.85 vs HastyBot. Searched-endgame games end within 10 points more
often (11.8% vs 8.5%: the search plays to win, not to maximise spread);
score, bingos, turns and first-player win rate are unchanged.

With the 12 x 256 net, searched-endgame games give a net level with the
shipped static-data nets when both sides search (nwl23qel12, nwl23qe54,
csw24qe54 above), and ~0.2 worse when neither does. Nothing here beat the
shipped nets under the autoplay bugs; with them fixed, nwl23qe54 does when
both sides search (see "Autoplay input fixes").

## Autoplay input fixes

Every ML-vs-HastyBot match above ran on Go's autoplay with two bugs, fixed
12/2 (training data was not affected):

- The net's turns-since-the-opponent's-bingo feature was wrong on ~51% of
  turns: autoplay told the bots a move the move generator went on to reuse
  (1ee3ec77).
- Ranking moves for the net shuffled a paired game's fixed-order bag, so
  the two games of a pair drew different tiles (a93fb8e5): the pairs were
  only partly paired, which widens the spread of the results but doesn't
  bias them.

The nets' standings against each other were measured under the same bugs;
only the level moves. Matches since then run in the Zig engine:

| match | endgames | pairs | paired win rate | spread | notes |
|---|---|---|---|---|---|
| nwl23l12 vs HastyBot | static, both sides | 100k | 58.61 ± 0.18 | | 58.42 under the bugs |
| nwl23qe54 vs HastyBot | quick 2-ply (margin 60), both sides | 150k | **58.46 ± 0.14** | +10.0 | seed 20261203 |
| nwl23l12 vs HastyBot | quick 2-ply (margin 60), both sides | 150k | 58.15 ± 0.14 | +10.1 | the same seed: the same 150k deals |
| nwl23qe54 vs HastyBot | static, both sides | 100k | 58.10 ± 0.18 | +10.3 | the same deals as nwl23l12's static run (58.61): pair by pair -0.50 ± 0.19 (5.1 SE) |

Pair by pair over the shared deals, nwl23qe54 is ahead of nwl23l12 by
**+0.32 ± 0.16** (3.9 SE) when both sides search endgames, and behind by
**-0.50 ± 0.19** (5.1 SE) when neither does: a swing of ~0.8, as in
"Endgames" below. Each net is best under the endgame play of its training
games; about two thirds of deals give both nets the same pair result. With correct inputs, the searched-endgame net beats the shipped one
when both sides search, where under the bugs it was level (nwl23qe54 58.47
vs nwl23l12 58.43 above).

## Pre-endgame

Where does the net lose to search late in the game? Paired games from close
positions (1-6 tiles in the bag, spread within 60) taken from logged games;
each pair plays the position twice with the bots swapped, both sides solve
the endgame (`cmd/pegpairs`, on the `claude/preendgame-lab` branch). A
reaches such a position in ~45% of games.

| A | B | positions | A's win % | notes |
|---|---|---|---|---|
| nwl23l12 (net vs itself) | nwl23l12 | 4,474 | 50.13 ± 0.52 | null control: the harness is unbiased |
| net + pre-endgame solver at bag 1 | net | 4,474 | 50.49 ± 0.52 | positions that start at bag 1: 53.5 ± 2.7; ~5 s more per game |
| net + BestBot at bag 1-3 | net | 4,474 | 50.94 ± 0.54 | ~14 s more per game |
| net + BestBot at bag 1-6 | net | 4,474 | **51.34 ± 0.55** | the gain is spread over bags 1-6; ~45 s more per game |
| nwl23preft | nwl23ctlft | 4,474 | 50.78 ± 0.54 | did not replicate: 50.08 ± 0.53 on fresh positions |
| nwl23preft | nwl23ctlft | 11,298 (bag 1-3 only) | 49.89 ± 0.30 | fresh positions; the bag 1-3 slice of the runs above (~51) was luck |
| nwl23l12, switching to nwl23preft at bag 1-3 | nwl23l12 | 13,422 | 50.29 ± 0.31 | positions that start at bag 1-3: 50.07 ± 0.53 |
| nwl23preft (both sides nwl23ctlft at bag 1-6) | nwl23ctlft | 4,475 (bag 40-60) | 49.44 ± 0.58 | midgame check |

Timing (whether to empty the bag or keep tiles in it) is not where the net
loses: with 48 realistic playouts per candidate (the opponent's rack
redrawn, BestBot on both sides), BestBot's move beats the net's by
+0.49 ± 0.49 at bag 2 and -0.18 ± 0.53 at bag 3, and the class the net did
not choose (keep vs empty the bag) is 6-10 points worse on average.
At bags 2-3 the net's single move is as good as BestBot's, so the search
gain there comes from BestBot's later turns (the solver at bag 1), not
from the move at bag 2 or 3.

Oversampling pre-endgame positions gives the net more rows with the same
labels (the result of a HastyBot game) and changes nothing. The next step
is better labels: the pre-endgame solver's value for positions with one
tile in the bag, and BestBot playout values for two and three, as
fine-tuning targets for those positions, then the bag 1-3 test above
against the shipped net. A small pilot should size the label generation
first. The fallback with no training is the solver at bag 1 in the shipped
bot (+0.36 overall in close positions).

## Tools

- `cmd/mlproducer`: turn log -> training frames (`-labeler result -per-game`; `-picks K`; `-holdout-mod M -split train|val`).
- `pytorch/training.py`: trainer (cache mode and stream mode); `gen-openings.sh` (games) and `run-stream.sh` (training) drivers, `watch-tf-heads.sh` deploy and match (the step-by-step recipe is `TRAINING.md`; the drivers of earlier runs are in git history, see `SHELVED.md`). `run-stream.sh` probes the fastest of batch 128x16 / 256x8 / 256x8 `--compile` (same effective batch 2048) before training; `probe-<tag>-*.log` keep the timings.
- `cmd/mlreads` + `pytorch/reads_gallery.py`: where the net departs from equity, adjudicated by the 5-ply sim (`-ranks FILE`: histogram of the equity rank of the net's chosen plays); gallery https://claude.ai/artifact/1dy3cwMCdmcMwdYU2N5mSD.
- `pytorch/pairs-stats.py`: paired match statistics; `autoanalyze` in the shell prints the same.

Reproduction notes: `pytorch/results/nwl23s-spatial-heads/` (the spatial-heads result) and `pytorch/results/streamed/` (stream, streamopen).
