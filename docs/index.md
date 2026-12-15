<p align="center">
  <img src="/assets/macondo.svg" alt="Macondo's icon: a yellow butterfly on a wooden tile, with an M where the score goes" width="160" height="160">
</p>

# Macondo

Macondo is a crossword board game AI and analysis app. It plays and
analyzes Scrabble-style games: it generates moves, simulates them, reads
what your opponent kept, solves endgames and pre-endgames, and analyzes
whole games.

**Macondo 1.0 is out.** It is a desktop app for macOS, Windows and Linux,
on a new engine written in Zig that is more than twice as fast as before.
See the [change log](/changelog.html) for what's new.

## Download

<style>
  .dl-row { display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }
  .dl-row a.dl {
    display: inline-block; padding: 10px 18px; border: 1px solid #b5e853;
    border-radius: 6px; text-decoration: none; text-align: center; min-width: 140px;
  }
  .dl-row a.dl.yours { background: #b5e853; color: #151515; font-weight: bold; }
  .dl-row a.dl small { display: block; font-size: 0.8em; opacity: 0.8; }
</style>

<p id="dl-release">The latest release is on
<a href="https://github.com/domino14/macondo/releases/latest">GitHub</a>.</p>

<div class="dl-row">
  <a class="dl" data-os="mac" href="https://github.com/domino14/macondo/releases/latest">macOS<small>Apple silicon and Intel</small></a>
  <a class="dl" data-os="windows" href="https://github.com/domino14/macondo/releases/latest">Windows<small>64-bit</small></a>
  <a class="dl" data-os="linux" href="https://github.com/domino14/macondo/releases/latest">Linux<small>x86-64</small></a>
</div>

Older releases and previews are on the
[releases page](https://github.com/domino14/macondo/releases).

{% raw %}
<script>
(function () {
  var suffixes = {
    mac: ["-osx-universal.dmg", "-osx-universal.zip"],
    windows: ["-win64.zip"],
    linux: ["-linux-x86_64.zip"]
  };

  function guessOS() {
    var p = (navigator.userAgentData && navigator.userAgentData.platform) ||
      navigator.platform || navigator.userAgent || "";
    if (/mac/i.test(p)) return "mac";
    if (/win/i.test(p)) return "windows";
    if (/linux|x11/i.test(p) && !/android/i.test(navigator.userAgent)) return "linux";
    return null;
  }

  var yours = guessOS();
  var links = document.querySelectorAll(".dl-row a.dl");
  links.forEach(function (a) {
    if (a.dataset.os === yours) a.classList.add("yours");
  });

  // The buttons link to the releases page until this fills in the files.
  fetch("https://api.github.com/repos/domino14/macondo/releases/latest")
    .then(function (r) { return r.ok ? r.json() : Promise.reject(r.status); })
    .then(function (release) {
      var note = document.getElementById("dl-release");
      note.innerHTML = 'Latest release: <a href="' + release.html_url + '">' +
        release.tag_name + "</a>, " +
        new Date(release.published_at).toLocaleDateString(undefined,
          { year: "numeric", month: "long", day: "numeric" }) + ".";
      links.forEach(function (a) {
        var ends = suffixes[a.dataset.os];
        for (var i = 0; i < ends.length; i++) {
          var asset = release.assets.find(function (x) { return x.name.endsWith(ends[i]); });
          if (asset) {
            a.href = asset.browser_download_url;
            a.title = asset.name + " (" + Math.round(asset.size / 1048576) + " MB)";
            return;
          }
        }
      });
    })
    .catch(function () { /* the links to the releases page stay */ });
})();
</script>
{% endraw %}

## Installing

Download Macondo for your computer, open it, and say yes when it offers to
install itself. That's all: Macondo downloads the word lists, leave values
and value nets it needs the first time it needs them, and tells you when a
new release is out and updates itself.

**macOS.** Open the `.dmg` and drag Macondo to Applications, then open it
from there. The first time, macOS says Macondo was not opened because Apple
could not check it for malicious software (Macondo is not signed with an
Apple developer account yet). Click "Done", then open System Settings →
Privacy & Security, scroll down to the message about Macondo, and click
"Open Anyway". macOS asks only once.

**Windows.** Right-click the zip and choose "Extract All...", then
double-click `macondo-gui` in the extracted folder. If Windows says
"Windows protected your PC", click "More info", then "Run anyway" (Macondo
is not signed with a code-signing certificate yet). Click "Install":
Macondo installs itself for your user, no administrator rights needed, and
adds itself to the Start menu.

**Linux.** Unzip it and double-click `macondo-gui` (or run `./macondo-gui`).
Click "Install" (or, if you closed the offer, "Install Macondo…" in the
menu): Macondo installs itself in `~/.local/share/macondo`, adds itself to
your desktop's applications, and links `macondo-gui` and the shell,
`macondo`, in `~/.local/bin`. The app needs GTK 4 and
WebKitGTK 6.0, which most current desktops have (Debian and Ubuntu:
`libgtk-4-1` and `libwebkitgtk-6.0-4`; Fedora: `gtk4` and `webkitgtk6.0`).

Each download has a `START-HERE.txt` with these steps.

### The shell

The download also holds Macondo's shell, `macondo`, for the terminal: it
does everything the app's engine does, plus autoplay, scripting and puzzle
generation. On macOS it is inside the app, at
`/Applications/Macondo.app/Contents/MacOS/macondo`. Type `help` in it for
its commands. See the [manual](/manual) for more.

## What Macondo does

- **A board in 2D or 3D.** Load games from GCG files, Woogles and
  cross-tables, or enter one yourself: type plays or click tiles, set
  racks, exchanges, passes, challenges, notes, variations. Export to GCG
  or PNG.
- **Move generation and Monte Carlo simulation**, live as it runs, with
  win %, heat maps, score histograms, replies and follow-ups for each play.
- **Reads:** what your opponent likely kept after their last play, and
  sims that draw their rack from the read.
- **An endgame solver** that finds the best lines and steps through them
  on the board.
- **A pre-endgame solver** for up to 6 tiles in the bag, with an explorer
  for each play's outcomes, draw by draw.
- **Game analysis:** every turn of a game graded against Macondo's best,
  with a mistake index for each player, kept in a library of your
  analyzed games.
- **Value nets** trained on many millions of games, run on your computer.
- **The AI explainer**, which explains in plain words why a play is good.
- **Volunteer mode:** lend your computer to analyze Woogles games.

## Screenshots

<style>
  figure.shot { margin: 24px 0; }
  figure.shot img { width: 100%; height: auto; border: 1px solid #333; }
  figure.shot figcaption { font-size: 0.9em; margin-top: 6px; }
</style>

<figure class="shot">
  <img src="/assets/screenshots/game-analysis.jpg" alt="Macondo's game analysis of a Woogles game, the board beside the analysis panel" width="1912" height="1019" loading="lazy">
  <figcaption>Game analysis: every turn graded against Macondo's best play, with each player's mistake index and their chances to win after each move. Turn 6 is open to the plays its sim compared.</figcaption>
</figure>

<figure class="shot">
  <img src="/assets/screenshots/read.png" alt="The Inference panel: a bar for each tile showing how likely the opponent kept it" width="744" height="521" loading="lazy">
  <figcaption>A read of the opponent: which tiles Zachary Dang likely kept after playing O6 REIF, measured over all 277 possible leaves.</figcaption>
</figure>

<figure class="shot">
  <img src="/assets/screenshots/sim-heat-map.png" alt="Sim details for a play, with a heat map over the board" width="1012" height="742" loading="lazy">
  <figcaption>Sim details for B13 TON: a heat map of where the opponent's replies put their tiles, over 10,005 rollouts.</figcaption>
</figure>

<figure class="shot">
  <img src="/assets/screenshots/endgame.png" alt="A finished game's analysis on another board style, an endgame turn open" width="1919" height="1024" loading="lazy">
  <figcaption>An endgame in a game's analysis, on another board style: with the bag empty, Macondo solves the position and shows the best line, starting with H1 STIVE.</figcaption>
</figure>

<figure class="shot">
  <img src="/assets/screenshots/board-3d.jpg" alt="The board in 3D on a wooden table, the rack on its stand and the unseen tiles beside the board" width="1600" height="1107" loading="lazy">
  <figcaption>The board in 3D, saved as a picture: the rack on its stand, the tiles not yet seen beside the board, and the blanks in red.</figcaption>
</figure>

## More

- [Manual / Documentation](/manual)
- [Change log](/changelog.html)
- [How it works](/howitworks.html)
- [The Macondo team](/team.html)
- [CGP file format](https://github.com/woogles-io/open-protocols/tree/master/cgp#readme)
- [Why the name Macondo?](/name.html)
- [Acknowledgements](/acknowledgements.html)
- [Source code on GitHub](https://github.com/domino14/macondo)
