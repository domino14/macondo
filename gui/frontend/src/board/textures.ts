import * as THREE from "three";

// Procedural normal maps (from liwords' board3d/scene.ts, itself from
// macondo render's template): resin grain on the tiles, a slight
// undulation on the board, wood grain on the rack and the table.

function vnoise2(ix: number, iy: number): number {
  const s = Math.sin(ix * 127.1 + iy * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function snoise2(x: number, y: number): number {
  const ix = Math.floor(x),
    iy = Math.floor(y);
  const fx = x - ix,
    fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  return (
    vnoise2(ix, iy) * (1 - ux) * (1 - uy) +
    vnoise2(ix + 1, iy) * ux * (1 - uy) +
    vnoise2(ix, iy + 1) * (1 - ux) * uy +
    vnoise2(ix + 1, iy + 1) * ux * uy
  );
}

function fbm2(x: number, y: number, octaves = 4): number {
  let v = 0,
    amp = 0.5,
    freq = 1,
    total = 0;
  for (let i = 0; i < octaves; i++) {
    v += snoise2(x * freq, y * freq) * amp;
    total += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return v / total;
}

const tileHeightAt = (u: number, v: number) => fbm2(u * 8, v * 8, 3) * 0.6 + fbm2(u * 20, v * 20, 2) * 0.4;
const boardHeightAt = (u: number, v: number) => fbm2(u * 2, v * 2, 3) * 0.7 + fbm2(u * 5, v * 5, 2) * 0.3;
function woodHeightAt(u: number, v: number): number {
  const wx = fbm2(u * 2, v * 2, 3) * 1.2;
  const rings = Math.sin((u * 3 + wx) * Math.PI * 5) * 0.5 + 0.5;
  return rings * 0.5 + fbm2(u * 10, v * 4, 2) * 0.25;
}

function normalMap(height: (u: number, v: number) => number, size: number, strength: number): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const eps = 1 / size;
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const u = col / size,
        v = row / size;
      const h = height(u, v);
      let nx = (h - height(u + eps, v)) * strength;
      let ny = (h - height(u, v + eps)) * strength;
      let nz = 1;
      const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx /= len;
      ny /= len;
      nz /= len;
      const i = (row * size + col) * 4;
      data[i] = ((nx * 0.5 + 0.5) * 255) | 0;
      data[i + 1] = ((ny * 0.5 + 0.5) * 255) | 0;
      data[i + 2] = ((nz * 0.5 + 0.5) * 255) | 0;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.MirroredRepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

let maps: { tile: THREE.DataTexture; board: THREE.DataTexture; wood: THREE.DataTexture; table: THREE.DataTexture } | null = null;

// The maps, made the first time they're needed.
export function normalMaps() {
  if (!maps) {
    const wood = normalMap(woodHeightAt, 512, 3);
    const table = wood.clone();
    table.repeat.set(12, 6);
    table.needsUpdate = true;
    maps = { tile: normalMap(tileHeightAt, 256, 4), board: normalMap(boardHeightAt, 256, 3), wood, table };
  }
  return maps;
}
