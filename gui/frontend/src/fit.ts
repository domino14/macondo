// How much of the header there is room for. A width alone doesn't say: a
// game adds its lexicon and its arrows, a game against the computer more,
// and the browser and the Mac have fewer buttons. So the header is laid
// out in full and measured, and gives up a step at a time until it fits
// (before the browser paints, so no step is seen).
import { type RefObject, useLayoutEffect, useState } from "react";
import { flushSync } from "react-dom";

// The steps, each with those before it: the buttons without their labels;
// without what has another way (Load is Enter, the computer's name is in
// the play panel); without the buttons for what the menu has too; and
// without the rest of those.
export const fit = { full: 0, icons: 1, brief: 2, menu: 3, least: 4 };

// useFit is the step at which the row in ref holds its items. what names
// all that changes them: a new value lays the header out in full again.
export function useFit(ref: RefObject<HTMLElement | null>, what: string): number {
  const [at, setAt] = useState({ step: fit.full, what });
  if (at.what !== what) setAt({ step: fit.full, what });
  useLayoutEffect(() => {
    if (ref.current && spills(ref.current) && at.step < fit.least) setAt({ step: at.step + 1, what });
  });
  useLayoutEffect(() => {
    let width = window.innerWidth;
    const again = () => flushSync(() => setAt((a) => ({ ...a, step: fit.full })));
    const tighter = () => ref.current && spills(ref.current) && flushSync(() => setAt((a) => (a.step < fit.least ? { ...a, step: a.step + 1 } : a)));
    const resized = () => {
      const wider = window.innerWidth > width;
      width = window.innerWidth;
      if (wider) again();
      else tighter();
    };
    window.addEventListener("resize", resized);
    // The app's own fonts, wider or narrower than those before them.
    let gone = false;
    void document.fonts?.ready.then(() => !gone && again());
    return () => {
      gone = true;
      window.removeEventListener("resize", resized);
    };
  }, [ref]);
  return at.step;
}

function spills(row: HTMLElement): boolean {
  return row.scrollWidth > row.clientWidth + 1;
}
