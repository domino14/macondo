# AI Explainability

- [Back to Manual](/macondo/manual)
- [Back to Main Page](/macondo)

## What is it?

Macondo has an experimental feature to allow you to explain a move with generative AI. If you are curious, the prompts used are in the `/explainer` directory.

See this position:

```
   A B C D E F G H I J K L M N O     ->              player1  ACDEPQU  400
   ------------------------------                    player2           440
 1|C O X A     B =   R O P I N G |
 2|  -   T   D I N G Y       -   |   Bag + unseen: (16)
 3|    - t     Z O ' A I N E E   |
 4|'     A       V     F O W T H |   E E G I I I L L N O O R R S S U
 5|      S -     A     F O E   U |
 6|  L E K E "   T   M Y     " T |
 7|    R E L A T I V E     '   I |
 8|A R E D       N       '   B A |
 9|    '       ' g '       ' R   |
10|  "       "       "     W O   |   Turn 0:
11|        -           -   H A   |
12|'     -       '       - I D ' |
13|    -       '   '       M E   |
14|  -       "       "       N   |
15|=     '       =       J U S T |
   ------------------------------
```

You can load it as follows:

```
macondo> load cgp COXA2B2ROPING/3T1DINGY5/3t2ZO1AINEE1/3A3V2FOWTH/3S3A2FOE1U/1LEKE2T1MY3T/2RELATIVE4I/ARED3N5BA/7g5R1/12WO1/12HA1/12ID1/12ME1/13N1/11JUST ACDEPQU/ 400/440 0 lex CSW24;
```

### Running AI Explainability

To get started, you'll need an API key from one of the providers Macondo
supports:

- **DeepSeek** (`deepseek`): [platform.deepseek.com](https://platform.deepseek.com/api_keys)
- **Google Gemini** (`gemini`): [ai.google.dev](https://ai.google.dev/gemini-api/docs)
- **OpenAI** (`openai`): [platform.openai.com](https://platform.openai.com/api-keys)
- **Anthropic** (`anthropic`), Claude: [platform.claude.com](https://platform.claude.com)
- **OpenRouter** (`openrouter`), which serves most vendors' models behind one
  key: [openrouter.ai](https://openrouter.ai/keys)
- **llama.cpp** (`llamacpp`), a model on your own computer: no key (see
  [Using a local model](#using-a-local-model))

Configure Macondo with your provider and API key:

```
macondo> setconfig genai-provider deepseek
macondo> setconfig deepseek-api-key your-api-key-here
```

Each provider defaults to a cheap model that explains well: `deepseek-flash`,
`gemini-3.1-flash-lite`, `gpt-6-luna`, `claude-haiku-5-5`, and a free model on
OpenRouter. You can pick another:

```
macondo> setconfig deepseek-model deepseek-v4-pro
macondo> setconfig openai-model gpt-6.1-terra
macondo> setconfig anthropic-model claude-opus-5-5
```

Once configured, load a position and run:

```
macondo> explain
```

After the explanation, Macondo says which model answered, the tokens it
used, and an estimate of what it cost at the provider's list prices. An
explanation typically sends about 12,000 tokens (the prompt is sent again
each time the model looks something up) and gets about 1,200 back, which
costs well under a cent with the default models. The cost is only an
estimate: providers discount prompts they have seen recently, and DeepSeek
charges half outside its peak hours (which the estimate does count). Gemini
doesn't report its tokens when the model uses tools, so for Gemini the
estimate is reckoned from the prompt's length and is a floor.

### In the app

In the Macondo app, the **Explain** button above the moves explains the
position shown. If a sim of the position has finished (or you stopped it),
that sim is explained; otherwise the app sims first, by the simulation
settings, and when those read the opponent's rack it also sims once without
the read, as `explain -infer` does. The explanation opens beside the board,
with the model, its tokens and the estimated cost at the end. Under it you
can explain again, compared with another play the sim simmed, and see
exactly what was sent to the model.

The gear's **Explanation settings** pick the provider and model, each with
its price and what a typical explanation costs at it (OpenRouter's prices
come from its live list of models, every one of which that can use tools can
be picked). A provider's API key can be entered there; it is kept in the
same `config.yaml` that `setconfig` writes. The settings also say whether to
compare the best play with the move made there.

#### Additional Options

The explain command supports several options to customize the analysis:

```
macondo> explain -plies 3 -stop 95
macondo> explain -opprack AEINRST
macondo> explain -plies 4 -stop 95 -opprack TESTING
```

**Options:**
- `-plies <n>`: Number of simulation plies (default: 5)
- `-opprack <rack>`: Set opponent's rack for simulation
- `-stop <n>`: Stop simulation at n% confidence level (default: 99)
- `-vs <play>`: Explain why the best play beats this one (`off` to disable)
- `-infer`: Read the opponent's rack from their last play and simulate with and without it
- `-infer-time <n>`: Seconds to spend inferring (default 20); implies `-infer`
- `-show-prompt`: Also print the full prompt that was sent
- `-show-previous-prompt`: Print the last prompt and response, without running anything
- `-prompt-out <file>`: Write the prompt to a JSON file instead of calling a model, with the tools' answers filled in (see below)

For more details, use `help explain` or `help setconfig` within Macondo.

### Reading the opponent's rack

`explain -infer` infers what the opponent is holding from the play they just
made, then simulates twice — once sampling their rack from that read, once
ignoring it — and explains the first while using the second to say what the
read changed:

```
### What the opponent's last play gave away
Their last play was run through an inference: every rack they could be holding,
weighted by how likely it is that a good player would have made that play from
it. 2622 leaves came out of it, with the top three holding 9% of the weight
(effective sample size 157.2).

Most likely racks:
  EST          3.7% of the posterior
  EIS          3.4% of the posterior
  ...

Tiles they are likelier or less likely to hold than chance would give them:
  E    +0.41 tiles more than chance  (24.0% of the read vs 10.4% of the unseen pool, 7 unseen)

What the read changed:
  The recommendation is D4 BRE(A)DING either way.
  D4 BRE(A)DING wins 65.25% with the read and 66.96% without it (-1.71).
```

Deviations are reported in **tiles of a rack**, not as ratios. A tile at three
times its expected share is startling until you notice that still amounts to a
twentieth of a tile; the difference a player can act on is "about half a tile
more vowel-heavy than random".

None of this reaches the explanation unless it earns its place. The read has to
say something — some tile has to deviate by enough to describe — *and* it has
to have changed the analysis, either by recommending a different play or by
moving the recommended play's win% by more than a point. Statistical
significance alone isn't enough: two well-converged sims have narrow intervals,
and in a position that is already won the win probabilities saturate and their
intervals shrink to almost nothing, so a swing from 97.9% to 97.0% clears the
statistical bar while changing nothing about how to play.

A read that changes which play is best is the most instructive case there is,
and gets its own treatment: the same position has two different right answers
depending on whether you believe the read.

Expect `explain -infer` to be slow — a 20-second inference plus two full
simulations. If there's nothing to infer from, you get an ordinary explanation
and a note saying why.

### Why is this better than the move I made?

When you step through a loaded game, `explain` compares the best play against
the play you actually made on that turn, taken from the game history. Instead
of "here is why this play is good" you get "here is why this play beats yours":

```
macondo> load ~/games/vs_jesse.gcg
macondo> turn 12
macondo> explain
Comparing against the play you made: 15G I(L)IA (use -vs off to skip)
```

Your play is simulated even when it wouldn't otherwise have made the cut, so a
bad move still gets a real answer rather than a shrug, and it gets the same
follow-up and board analysis the best play gets. Macondo works out the
head-to-head itself - win%, equity, score, leave value, what the opponent gets
back, and which follow-up chances each play has that the other doesn't - and
tells the model when the difference is *not* statistically established, so a
coin-flip between two plays doesn't get dressed up as a lesson.

Use `-vs <play>` to ask about some other play, and `-vs off` for a plain
explanation. If the play you made was the best one, Macondo says so and
compares it against the runner-up instead.

### How it works

Behind the scenes, Macondo runs a full simulation and then does the analysis itself before saying a word to the model:

- **Facts, not tables.** The candidate plays, the leaves, the next two plies, and the sampled follow-up plays are computed as data (`explainer/facts.go`). Judgments the model used to be asked to make - is this a setup? does the top play sacrifice equity for win%? is this really a pre-endgame? - are decided in Go, against the board, and handed over as answers.
- **Big chances are found, not filtered by probability.** A follow-up is called out when it is a real jump over an ordinary turn *and* comes up often enough to be worth expected points, measured against what a normal next turn is worth in that exact position. A 6% chance at 130 points is the sort of thing a strong player builds a turn around; an 11% chance at 23 is not. Ranking by probability alone buries the first behind the second.
- **Concept cards.** The Scrabble knowledge lives in `explainer/concepts/`, one card per idea, each with a trigger. A position with a full bag never sees the pre-endgame card; a position with no blank in play never sees the blank-notation card. Only what applies gets sent.
- **Board dynamics.** The simulation already records every future play it sampled. Macondo buckets those by row and column, so the model can say "this play leaves column A quiet, where a bingo lane runs to the triple" - from measured data rather than from reading a picture of a board.

Because the prompt is assembled rather than written, reading the exact text that produced an explanation is the practical way to debug a bad one. `explain -show-prompt` prints it next to the answer, and `explain -show-previous-prompt` prints the last one and its response — that still works after you have moved on to another position. Both dumps are divided by `========` banners, and each banner labels everything below it up to the next one: Macondo's own notes first, then the tool definitions, the system message and the user message exactly as sent, then the reply. The division is by section rather than by any per-line marker, because the prompt is itself markdown — a heading like `## What to say` is part of the system message and really is sent.

The tool definitions are included because the request carries them in a field of their own rather than in the message text, and their descriptions are substantive: what stops the model inventing a follow-up play is a sentence in `get_our_future_play_metadata`'s description, not anything in the prompt. Sections run in the order the API carries them — tools, system, then messages.

One thing the dumps can't show is the tool-call round trips. The agent SDK owns that loop, so the conversation the model finally answers from also contains its own tool-call messages and the JSON our tools returned.

Set `MACONDO_NO_LLM=1` to print the assembled prompt instead of calling an API at all.

To ask a model that Macondo doesn't call itself, use `explain -prompt-out <file>`. It runs the same simulation and writes the prompt as JSON: `system`, `user`, `best_play`, `comparison`, `concepts`, and `lookups` (how many tool answers it carries). A model run elsewhere has no tools, so Macondo calls each tool itself (through the tool's own `Execute`) on every play and leave the prompt shows: each candidate play, each candidate's leave, and each follow-up play in the tables. It appends what came back to the user message under "Lookups". The system message's tools section is swapped for one that says where those answers are (`explainer/tools_offline.md`; the live one is `tools_live.md`). The only thing lost is a lookup of a play or leave that appears nowhere in the prompt. For example, with Claude Code:

```
claude -p "$(jq -r .user turn12.json)" --system-prompt "$(jq -r .system turn12.json)" --tools ""
```

#### Gemini 2.5 Pro Experimental response:

This should print something like the following after a few seconds:

Model response: Okay, let's break down this position. The simulation identifies `12K QU(ID)` as the strongest play. Here's why:

*   **Excellent Future Potential:** Although this play doesn't score the most points this turn (28 points vs. 30 for `12J EQU(ID)`), it sets you up much better for your *next* turn. Your average score after playing `12K QU(ID)` is projected to be 44.5 points, significantly higher than any other option (which range from 32 to 35 points). This is largely due to the excellent leave.
*   **Strong Leave Quality:** Playing `QU(ID)` leaves you with ACDEP. This gets rid of the restrictive Q and U tiles while keeping a balanced mix of vowels (A, E) and useful consonants (C, D, P). Compared to leaves like DEQU or ACQU from other considered plays, ACDEP offers much more flexibility for future scoring and bingo opportunities. The bag is balanced (8 vowels, 8 consonants), so this slightly consonant-heavy leave (2V/3C) should draw well.
*   **Setup Opportunity:** The detailed stats show a specific high-scoring follow-up: `15G PREAD(JUST)`. This play scores 57 points and has a solid 11.5% chance of being available next turn if you draw an R. This possibility contributes significantly to the high average score projected for your next turn.
*   **Winning Chances:** These factors combine to give `12K QU(ID)` the highest win percentage by a considerable margin (37.8% vs. 24-30% for the others). While you're currently 40 points behind, this play maximizes your chances to score well next turn and overtake your opponent, without drastically increasing your opponent's immediate scoring threats (their average score and bingo % are standard).

### Models

Bigger models explain a little better and cost many times more. A cheaper
model's response is usually almost as good, as in this one from a Flash
model:

#### Gemini 2.0 Flash response:

Model response: In this position, `12K QU(ID)` performed best. This is why:

*   The play `12K QU(ID)` has a significantly higher win % than the other plays, leading the closest play, `5D (S)CAP(A)`, by over 7%. We are behind by 40 points, and at this stage in the game (16 tiles left in the bag) it is more important to focus on improving our win % and less on equity (score + rack).

*   The play `12K QU(ID)` leaves the tiles ACDEP in the rack, which has a more balanced leave (3 consonants, 2 vowels). The fact that there are equal numbers of consonants and vowels left in the bag makes this balanced leave even more valuable.

*   There is a setup opportunity following `12K QU(ID)`. The play `15G PREAD(JUST)` has a 13.52% chance of being played next turn, given the right draw of R. This is a high-scoring play for 57 points, which could help close the 40-point gap.

### Using OpenAI

You can easily switch to OpenAI by updating your configuration:

```
macondo> setconfig genai-provider openai
macondo> setconfig openai-api-key your-openai-key-here
```

#### gpt-4.1 response

Model response: In this position, **12K QU(ID)** is the best performing play. This is why:

- **Setup for a potential bingo:** By playing 12K QU(ID) and keeping the leave ACDEP, you have a strong shot at drawing the R to bingo with PREAD(JUST) for 57 points next turn. The data shows this specific bingo occurs **15.3% of the time**—quite high for a two-turn setup. This built-in setup opportunity is a major reason why this play leads in win percentage.
- **Maintains high bingo chances overall:** Even if you don't draw the R, your average bingo chance next turn remains above 24%. The ACDEP leave is well-balanced (three consonants, two vowels), and all the tiles are useful for making high-scoring plays or setting up additional bingos—much better than alternatives that leave harder-to-use tiles.
- **Keeps up volatility and scoring potential:** Since you are behind by 40 points with 16 tiles in the bag, you want plays that offer winning upside—not just steady scoring. 12K QU(ID) gives higher average and maximum scores on your following turn compared to others, and preserves flexibility for both bingos and strong non-bingo plays.

In short, QU(ID) at 12K wins because it keeps your comeback options open: it gives you direct access to a strong bingo setup, keeps good tiles for more bingos, and doesn't sacrifice average score.

#### Other models

You can use different models by updating your configuration:

```
macondo> setconfig openai-model gpt-6.2-sol
macondo> setconfig gemini-model gemini-3.8-flash
```

Or, for one explanation only, `explain -model <name>`.

### Using a local model

You can run explanations on your own GPU with llama.cpp. Start `llama-server` with a model that supports tool calling:

```
llama-server -hf unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS -c 32768 --no-mmproj --reasoning off
```

Then point Macondo at it:

```
macondo> setconfig genai-provider llamacpp
```

The server is expected at `http://127.0.0.1:8080/v1`. Use `setconfig llamacpp-base-url` for a different address, and `setconfig llamacpp-api-key` if you started the server with `--api-key`.

Leaving thinking on is allowed, but a reasoning model can take minutes per explanation on a consumer GPU.

Use `help setconfig` for more configuration options.
