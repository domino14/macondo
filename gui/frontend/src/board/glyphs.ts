import * as THREE from "three";
import { FontLoader } from "three/examples/jsm/loaders/FontLoader.js";
import { TextGeometry } from "three/examples/jsm/geometries/TextGeometry.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import droidBold from "three/examples/fonts/droid/droid_sans_bold.typeface.json";
import droidRegular from "three/examples/fonts/droid/droid_sans_regular.typeface.json";
import robotoMonoBold from "./assets/roboto_mono_bold.typeface.json";
import courierPrime from "./assets/courier_prime_regular.typeface.json";

// Letters are geometry from Droid Sans (every letter of the alphabets
// Macondo plays, accents included), bundled: nothing is fetched at run
// time. One geometry per text, size, depth and weight, shared by every
// tile, and centered on its origin. The Woogles style's are Woogles' own
// fonts: Roboto Mono (bold) on its tiles, Courier Prime for its
// coordinates (assets/README.md).
const fonts = {
  bold: new FontLoader().parse(droidBold as any),
  regular: new FontLoader().parse(droidRegular as any),
  mono: new FontLoader().parse(robotoMonoBold as any),
  courier: new FontLoader().parse(courierPrime as any),
};
export type GlyphFont = keyof typeof fonts;
const cache = new Map<string, THREE.BufferGeometry>();

export function glyph(text: string, size: number, depth = 0.02, weight: GlyphFont = "bold"): THREE.BufferGeometry {
  const key = [text, size, depth, weight].join("|");
  let g = cache.get(key);
  if (!g) {
    g = new TextGeometry(text, { font: fonts[weight], size, depth, curveSegments: 8 });
    g.center();
    cache.set(key, g);
  }
  return g;
}

// A capital's height in a font, as a share of the size.
const capHeights = new Map<GlyphFont, number>();
function capHeight(font: GlyphFont): number {
  let h = capHeights.get(font);
  if (h === undefined) {
    const g = new TextGeometry("H", { font: fonts[font], size: 1, depth: 0, curveSegments: 1 });
    g.computeBoundingBox();
    h = g.boundingBox!.max.y;
    g.dispose();
    capHeights.set(font, h);
  }
  return h;
}

// glyphOnLine is a text's geometry centered across and set on its line,
// as text is: its capitals' middle on the origin, whatever reaches above
// or below them (an accent, a cedilla, a Q's tail), so that the letters of
// a row of tiles stand on the same line. align puts its left or right edge
// on the origin instead.
const lineCache = new Map<string, THREE.BufferGeometry>();
export function glyphOnLine(text: string, size: number, font: GlyphFont, depth = 0.004, align: "center" | "left" | "right" = "center"): THREE.BufferGeometry {
  const key = [text, size, depth, font, align].join("|");
  let g = lineCache.get(key);
  if (!g) {
    g = new TextGeometry(text, { font: fonts[font], size, depth, curveSegments: 8 });
    g.computeBoundingBox();
    const b = g.boundingBox!;
    const x = align === "left" ? -b.min.x : align === "right" ? -b.max.x : -(b.min.x + b.max.x) / 2;
    g.translate(x, (-capHeight(font) * size) / 2, 0);
    g.computeBoundingBox();
    lineCache.set(key, g);
  }
  return g;
}

// glyphRun is a short text set as CSS sets it with letter-spacing (in
// ems, after each character, the last too), its box's right edge on the
// origin (or its ink's middle, centered) and its capitals' middle on the
// line: how Woogles sets a tile's points, -0.13em apart, which draws a 10
// close in to the tile's corner, clear of its letter; and its L·L, -1em
// apart, which sets each character back over the one before: the two L's
// closer, the dot between them.
const runCache = new Map<string, THREE.BufferGeometry>();
// A CSS em in a typeface's size: three's TTFLoader writes a font at
// 100/72 of it (Roboto Mono's digits, 0.6em across, are 0.833).
export const cssEm = 100 / 72;
export function glyphRun(text: string, size: number, font: GlyphFont, spacing: number, align: "right" | "center" = "right", depth = 0.004): THREE.BufferGeometry {
  const key = [text, size, depth, font, spacing, align].join("|");
  let g = runCache.get(key);
  if (!g) {
    const f = fonts[font];
    const data = (f as any).data as { resolution: number; glyphs: Record<string, { ha: number }> };
    const parts: THREE.BufferGeometry[] = [];
    let pen = 0;
    for (const c of text) {
      const p = new TextGeometry(c, { font: f, size, depth, curveSegments: 8 });
      p.translate(pen, 0, 0);
      parts.push(p);
      pen += ((data.glyphs[c]?.ha ?? 0) / data.resolution) * size + spacing * cssEm * size;
    }
    g = parts.length === 1 ? parts[0] : mergeGeometries(parts)!;
    if (parts.length > 1) parts.forEach((p) => p.dispose());
    g.computeBoundingBox();
    const b = g.boundingBox!;
    g.translate(align === "center" ? -(b.min.x + b.max.x) / 2 : -pen, (-capHeight(font) * size) / 2, 0);
    g.computeBoundingBox();
    runCache.set(key, g);
  }
  return g;
}
