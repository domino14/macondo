import { useEffect, useRef } from "react";

// useScrollTop is a ref for a scroller that goes back to its top whenever
// key changes: a list scrolled down at one turn starts at the top of the
// next, not partway down it (where it would hide what's first, a sim's
// status, the table's header and its best plays).
export function useScrollTop<T extends HTMLElement>(key: unknown) {
  const ref = useRef<T>(null);
  useEffect(() => {
    ref.current?.scrollTo({ top: 0 });
  }, [key]);
  return ref;
}
