import { useEffect } from "react";
import { create } from "zustand";

// The side panels open over the right of the window (the drawers: game
// analysis, the sim's details, the read, the pre-endgame, the
// explanation), by name, and their widths. The board makes room for the
// widest, so a panel never covers it.
const useOpen = create<{ widths: Record<string, number> }>(() => ({ widths: {} }));

// useBeside says a panel is open (or not) at a width.
export function useBeside(name: string, opened: boolean, width: number) {
  useEffect(() => {
    if (!opened) return;
    useOpen.setState((s) => ({ widths: { ...s.widths, [name]: width } }));
    return () =>
      useOpen.setState((s) => {
        const widths = { ...s.widths };
        delete widths[name];
        return { widths };
      });
  }, [name, opened, width]);
}

// The widest panel open, 0 for none.
export const useBesideWidth = () => useOpen((s) => Math.max(0, ...Object.values(s.widths)));
