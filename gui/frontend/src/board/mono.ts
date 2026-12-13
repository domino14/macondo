import { createContext, useContext } from "react";

// The board in grays, for a heat map: each color a gray of its lightness
// (so bonus squares stay apart), but for the plays being shown.
export const Mono = createContext(false);

// The board in the app's light mode (else its dark), for the styles that
// have one of each (Lagoon, Woogles).
export const Light = createContext(false);

function grayOf(r: number, g: number, b: number): number {
  return Math.round(0.299 * r + 0.587 * g + 0.114 * b);
}

export function gray(c: number): number;
export function gray(c: string): string;
export function gray(c: number | string): number | string {
  if (typeof c === "number") {
    const y = grayOf((c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff);
    return (y << 16) | (y << 8) | y;
  }
  const n = parseInt(c.replace("#", ""), 16);
  const y = grayOf((n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff).toString(16).padStart(2, "0");
  return `#${y}${y}${y}`;
}

// useTint is a color as the board shows it: in grays when it's
// monochrome.
export function useTint(): <T extends number | string>(c: T) => T {
  const mono = useContext(Mono);
  return <T extends number | string>(c: T) => (mono ? (gray(c as never) as T) : c);
}
