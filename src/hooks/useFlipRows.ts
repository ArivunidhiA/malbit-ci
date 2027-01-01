import { useLayoutEffect, useRef, type DependencyList, type RefObject } from "react";
import { prefersReducedMotion } from "../lib/motion";

const MAX_ANIMATED_ROWS = 24;
const MIN_SHIFT_PX = 1;
const DURATION_MS = 280;
const EASING = "cubic-bezier(0.22, 1, 0.36, 1)"; // --ease-enter
// How far beyond the viewport a row may sit and still be worth animating.
const MARGIN_PX = 80;

interface Snapshot { tops: Map<string, number>; scrollTop: number }

/**
 * FLIP for the transcript: remember where each rendered row was, and after
 * the DOM changes slide any row that moved from its old place to its new one
 * with a transform-only animation. Positions are layout positions
 * (`offsetTop`), so an animation in flight never pollutes a measurement, and
 * only rows near the viewport (at most MAX_ANIMATED_ROWS) are animated, so it
 * stays cheap beside the windowed list. A no-op without Web Animations or
 * under reduced motion.
 */
export function useFlipRows(scrollRef: RefObject<HTMLElement>, deps: DependencyList) {
  const previous = useRef<Snapshot | null>(null);
  const running = useRef(new WeakMap<Element, Animation>());

  useLayoutEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const rows = scroller.querySelectorAll<HTMLElement>("[data-chunk-id]");
    const tops = new Map<string, number>();
    const scrollTop = scroller.scrollTop;
    const height = scroller.clientHeight;
    const before = previous.current;
    const canAnimate = before !== null && !prefersReducedMotion();
    let animated = 0;
    rows.forEach((el) => {
      const id = el.dataset.chunkId as string;
      const top = el.offsetTop;
      tops.set(id, top);
      if (!canAnimate || animated >= MAX_ANIMATED_ROWS || typeof el.animate !== "function") return;
      const oldTop = before.tops.get(id);
      if (oldTop === undefined) return;
      // Where the row appeared on screen before vs. now.
      const shift = (oldTop - before.scrollTop) - (top - scrollTop);
      if (Math.abs(shift) < MIN_SHIFT_PX) return;
      const bottom = top - scrollTop + el.offsetHeight;
      const nowVisible = bottom > -MARGIN_PX && top - scrollTop < height + MARGIN_PX;
      const wasVisible = (oldTop - before.scrollTop) + el.offsetHeight > -MARGIN_PX
        && oldTop - before.scrollTop < height + MARGIN_PX;
      if (!nowVisible && !wasVisible) return;
      let carry = 0;
      const inFlight = running.current.get(el);
      if (inFlight && inFlight.playState === "running") {
        carry = new DOMMatrixReadOnly(getComputedStyle(el).transform).m42;
        inFlight.cancel();
      }
      const animation = el.animate(
        [{ transform: `translateY(${shift + carry}px)` }, { transform: "translateY(0)" }],
        { duration: DURATION_MS, easing: EASING },
      );
      running.current.set(el, animation);
      animated += 1;
    });
    previous.current = { tops, scrollTop };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  // Keep the remembered scroll position honest when the reader scrolls: rows
  // do not move in layout when only the viewport does.
  useLayoutEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const onScroll = () => {
      if (previous.current) previous.current.scrollTop = scroller.scrollTop;
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => scroller.removeEventListener("scroll", onScroll);
  }, [scrollRef]);
}
