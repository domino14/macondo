#!/usr/bin/env node
// Makes the Flat board's Woogles styles (gui/frontend/src/board/woogles.css)
// from a liwords checkout's own: compiles its SCSS with its Sass and keeps
// the rules of the board's squares, its tiles and its bonus labels, and the
// color tokens they read, for both color modes and every board and tile
// style. Run it again when liwords' board changes:
//
//   node gui/web/woogles-styles.mjs <liwords-ui folder>
//
// What it changes:
// - Everything is scoped to .woogles-board, the Flat board's root, which
//   carries liwords' classes (mode--dark, board--<style>, tile--<style>,
//   show-bonus-labels) where liwords puts them on <html> and <body>.
// - Sizes: liwords sizes a board tile at 34 px (a rack tile at 44 px) times
//   15 / --dim; here a tile is the board's square, var(--sq), so its
//   proportions stay liwords'.
// - Screen-size rules (@media) and animations other than the bonus labels'
//   are dropped: the Flat board sizes itself.
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ui = path.resolve(process.argv[2] || "");
if (!fs.existsSync(path.join(ui, "src/gameroom/scss/gameroom.scss"))) {
  console.error("usage: node gui/web/woogles-styles.mjs <liwords-ui folder>");
  process.exit(2);
}
const require = createRequire(path.join(ui, "package.json"));
const sass = require("sass");
const postcss = require("postcss");

const compile = (f) =>
  sass.compile(path.join(ui, f), {
    loadPaths: [path.join(ui, "src"), path.join(ui, "node_modules")],
    style: "expanded",
    silenceDeprecations: ["import", "global-builtin", "mixed-decls", "color-functions"],
    logger: sass.Logger.silent,
  }).css;

// The board's parts, and what of liwords' around them isn't wanted.
const keep = /\.(board-space|board-spaces|board-spaces-container|tiles?|bonus-label|center-square|rune|point-value|coord-label)(?![\w-])/;
const drop =
  /\.(preview|tentative-score|blank-selector|blank-bubble|tile-images|dragging|learn-space|learn-spaces|lab-[\w-]+|board-embed|board-editor[\w-]*|rack-editor[\w-]*|exchange[\w-]*|empty-rack|droppable|pool[\w-]*|zomgboard|puzzle[\w-]*|board-flipped|over-board|ant-[\w-]+|rack)\b|#|:hover .tile|\.tile:hover/;

// liwords' page-level classes (on <html> and <body>) -> the board root's.
const pageClasses = [
  [/html\.mode--dark\s*/g, () => ".mode--dark"],
  [/\.mode--dark\s+/g, () => ".mode--dark"],
  [/\.mode--default\s+/g, () => ""],
  [/body:not\(\.show-bonus-labels\)\s+/g, () => ":not(.show-bonus-labels)"],
  [/\.(board|tile)--([\w-]+)\s+/g, (_, kind, name) => `.${kind}--${name}`],
];
function scopeSelector(sel) {
  let s = sel.trim();
  let root = ".woogles-board";
  for (const [re, cls] of pageClasses) {
    s = s.replace(re, (...m) => {
      root += cls(...m);
      return "";
    });
  }
  return s ? `${root} ${s.trim()}` : root;
}

// liwords' sizes are for a 34 px board tile (44 px on the rack), which Sass
// writes as 510px / var(--dim, 15) (and 660px); other lengths (labels,
// offsets) are tuned for 34 px squares too. All become fractions of --sq.
function resize(prop, v) {
  v = v.split("510px / var(--dim, 15)").join("var(--sq)").split("660px / var(--dim, 15)").join("(var(--sq) * 44 / 34)");
  if (/^(border|box-shadow|outline)/.test(prop) || prop.startsWith("--")) return v;
  return v.replace(/(?<![\w.-])(\d+(?:\.\d+)?)px\b/g, (m, n) => (+n < 2 ? m : `calc(var(--sq) * ${n} / 34)`));
}

const out = postcss.root();
const used = new Set();
const game = postcss.parse(compile("src/gameroom/scss/gameroom.scss"));
game.walkRules((rule) => {
  if (rule.parent.type === "atrule" && /keyframes/.test(rule.parent.name)) return;
  if (rule.parent.type === "atrule") return; // @media and the like
  // board--default and tile--default hold liwords' placeholders ("ignore"):
  // liwords never sets those classes.
  const sels = rule.selectors.filter((s) => keep.test(s) && !drop.test(s) && !/\.(board|tile)--default\b/.test(s));
  if (!sels.length) return;
  const r = rule.clone({ selectors: [...new Set(sels.map(scopeSelector))] });
  r.walkDecls((d) => {
    d.value = resize(d.prop, d.value);
    for (const m of d.value.matchAll(/var\(--woogles-([\w-]+)/g)) used.add(m[1]);
  });
  // Pointer and drag behavior are liwords' own.
  r.walkDecls(/^(cursor|pointer-events|touch-action)$/, (d) => d.remove());
  if (r.nodes.length) out.append(r);
});
game.walkAtRules("keyframes", (k) => {
  if (k.params === "fadeIn") out.append(k.clone());
});

// The tokens: :root (light) and html.mode--dark, only those used.
const tokens = postcss.parse(compile("src/theme/tokens.scss"));
const head = postcss.root();
tokens.walkRules((rule) => {
  const dark = rule.selector.includes("mode--dark");
  if (!dark && rule.selector !== ":root") return;
  const r = postcss.rule({ selector: dark ? ".woogles-board.mode--dark" : ".woogles-board" });
  rule.walkDecls((d) => {
    const name = d.prop.replace(/^--woogles-/, "");
    if (d.prop.startsWith("--woogles-") && used.has(name)) r.append(d.clone());
  });
  if (r.nodes.length) head.append(r);
});

const here = path.dirname(fileURLToPath(import.meta.url));
const target = path.join(here, "../frontend/src/board/woogles.css");
const banner = `/* Woogles' board and tile styles, made from liwords' SCSS
   (woogles-io/liwords, AGPL-3.0) by gui/web/woogles-styles.mjs: don't edit
   by hand, run it again. Scoped to .woogles-board (the Flat board). */\n\n`;
fs.writeFileSync(target, banner + head.toString() + "\n\n" + out.toString() + "\n");
console.log(`${target}: ${out.nodes.length} rules, ${used.size} tokens`);
