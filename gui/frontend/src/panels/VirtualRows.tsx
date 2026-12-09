import { Fragment, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import "./rows.css";

// A long list drawn a screenful at a time: only the rows in view (and a
// few either side) are in the page, so thousands of them scroll as fast
// as thirty. Every row is rowHeight high; row draws one (its key set).
// The row at scrollTo, when it changes, is scrolled into view. The rows
// kept (the user's pinned plays) sit at their place and stay in view:
// below the rows shown they keep to the bottom, above them to the top,
// stacked in order.
export function VirtualRows<T>({
  items,
  rowHeight,
  row,
  scrollTo,
  keep,
  style,
}: {
  items: T[];
  rowHeight: number;
  row: (item: T, i: number) => ReactNode;
  scrollTo?: number;
  keep?: (item: T) => boolean;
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
  // The rows kept are drawn apart, over the others, each sticky within a
  // layer the list's height: a spacer puts it at its place (not a margin,
  // which a sticky box keeps inside the layer), and the rows kept before
  // and after it are where it stops at the top and bottom.
  const kept: number[] = [];
  if (keep) items.forEach((it, i) => keep(it) && kept.push(i));
  const isKept = new Set(kept);
  return (
    <div ref={ref} className="vrows" style={style} onScroll={(e) => setTop(e.currentTarget.scrollTop)}>
      <div style={{ height: items.length * rowHeight, position: "relative" }}>
        <div style={{ position: "absolute", top: first * rowHeight, left: 0, right: 0 }}>
          {items.slice(first, last).map((it, k) => (isKept.has(first + k) ? <div key={`gap${first + k}`} style={{ height: rowHeight }} /> : row(it, first + k)))}
        </div>
        {kept.length > 0 && (
          <div className="vrows-kept">
            {kept.map((i, j) => (
              <Fragment key={`kept${i}`}>
                <div style={{ height: (i - (j ? kept[j - 1] + 1 : 0)) * rowHeight }} />
                <div className="kept" style={{ top: j * rowHeight, bottom: (kept.length - 1 - j) * rowHeight }}>
                  {row(items[i], i)}
                </div>
              </Fragment>
            ))}
          </div>
        )}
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
