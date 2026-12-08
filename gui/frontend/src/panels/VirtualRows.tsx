import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import "./rows.css";

// A long list drawn a screenful at a time: only the rows in view (and a
// few either side) are in the page, so thousands of them scroll as fast
// as thirty. Every row is rowHeight high; row draws one (its key set).
// The row at scrollTo, when it changes, is scrolled into view.
export function VirtualRows<T>({
  items,
  rowHeight,
  row,
  scrollTo,
  style,
}: {
  items: T[];
  rowHeight: number;
  row: (item: T, i: number) => ReactNode;
  scrollTo?: number;
  style?: CSSProperties;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [top, setTop] = useState(0);
  const [height, setHeight] = useState(800);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setHeight(el.clientHeight);
    const ro = new ResizeObserver(() => setHeight(el.clientHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const el = ref.current;
    if (!el || scrollTo == null || scrollTo < 0) return;
    const y = scrollTo * rowHeight;
    if (y < el.scrollTop) el.scrollTop = y;
    else if (y + rowHeight > el.scrollTop + el.clientHeight) el.scrollTop = y + rowHeight - el.clientHeight;
  }, [scrollTo, rowHeight]);
  const extra = 12;
  const first = Math.max(0, Math.floor(top / rowHeight) - extra);
  const last = Math.min(items.length, Math.ceil((top + height) / rowHeight) + extra);
  return (
    <div ref={ref} className="vrows" style={style} onScroll={(e) => setTop(e.currentTarget.scrollTop)}>
      <div style={{ height: items.length * rowHeight, position: "relative" }}>
        <div style={{ position: "absolute", top: first * rowHeight, left: 0, right: 0 }}>{items.slice(first, last).map((it, k) => row(it, first + k))}</div>
      </div>
    </div>
  );
}

// useGrowing draws a long list in steps, for lists whose rows aren't all
// the same height (or that wrap): the first step's items, then the next
// step's each time the element given the returned ref (put after the
// items) scrolls into view. n is how many to draw; it starts again at a
// step when reset changes.
export function useGrowing<E extends Element>(total: number, step: number, reset?: unknown): [number, (el: E | null) => void] {
  const [n, setN] = useState(step);
  useEffect(() => setN(step), [reset, step]);
  const [el, setEl] = useState<E | null>(null);
  useEffect(() => {
    if (!el || n >= total) return;
    const io = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) setN((k) => k + step);
    });
    io.observe(el);
    return () => io.disconnect();
  }, [el, n, total, step]);
  return [Math.min(n, total), setEl];
}
