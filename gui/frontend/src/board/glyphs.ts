import * as THREE from "three";
import { FontLoader } from "three/examples/jsm/loaders/FontLoader.js";
import { TextGeometry } from "three/examples/jsm/geometries/TextGeometry.js";
import droidBold from "three/examples/fonts/droid/droid_sans_bold.typeface.json";
import droidRegular from "three/examples/fonts/droid/droid_sans_regular.typeface.json";

// Letters are geometry from Droid Sans (every letter of the alphabets
// Macondo plays, accents included), bundled: nothing is fetched at run
// time. One geometry per text, size, depth and weight, shared by every
// tile, and centered on its origin: across by its own width, up and down
// by its letters' height above the baseline (an H's, or an x's for
// lowercase), so that a J's or a Q's tail hangs below the others' line
// rather than lifting the letter above it.
const fonts = {
  bold: new FontLoader().parse(droidBold as any),
  regular: new FontLoader().parse(droidRegular as any),
};
export type GlyphFont = keyof typeof fonts;
const cache = new Map<string, THREE.BufferGeometry>();

export function glyph(text: string, size: number, depth = 0.02, weight: GlyphFont = "bold"): THREE.BufferGeometry {
  const key = [text, size, depth, weight].join("|");
  let g = cache.get(key);
  if (!g) {
    g = new TextGeometry(text, { font: fonts[weight], size, depth, curveSegments: 8 });
    g.computeBoundingBox();
    const b = g.boundingBox!;
    const ref = text === text.toLowerCase() && text !== text.toUpperCase() ? "x" : "H";
    const h = height(ref, size, weight);
    g.translate(-(b.min.x + b.max.x) / 2, -h / 2, -(b.min.z + b.max.z) / 2);
    cache.set(key, g);
  }
  return g;
}

// The height above the baseline of a letter at a size.
const heights = new Map<string, number>();
function height(letter: string, size: number, weight: GlyphFont): number {
  const key = [letter, size, weight].join("|");
  let h = heights.get(key);
  if (h === undefined) {
    const g = new TextGeometry(letter, { font: fonts[weight], size, depth: 0, curveSegments: 1 });
    g.computeBoundingBox();
    h = g.boundingBox!.max.y;
    g.dispose();
    heights.set(key, h);
  }
  return h;
}
