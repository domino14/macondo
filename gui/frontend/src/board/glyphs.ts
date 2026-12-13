import * as THREE from "three";
import { FontLoader } from "three/examples/jsm/loaders/FontLoader.js";
import { TextGeometry } from "three/examples/jsm/geometries/TextGeometry.js";
import droidBold from "three/examples/fonts/droid/droid_sans_bold.typeface.json";
import droidRegular from "three/examples/fonts/droid/droid_sans_regular.typeface.json";

// Letters are geometry from Droid Sans (every letter of the alphabets
// Macondo plays, accents included), bundled: nothing is fetched at run
// time. One geometry per text, size, depth and weight, shared by every
// tile, and centered on its origin.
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
    g.center();
    cache.set(key, g);
  }
  return g;
}
