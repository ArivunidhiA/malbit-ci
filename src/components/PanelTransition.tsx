import { cloneElement, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, HTMLAttributes, ReactElement } from "react";

type PanelElement = ReactElement<HTMLAttributes<HTMLElement> & {
  inert?: "";
  "data-panel-phase"?: "steady" | "enter" | "exit";
  "data-panel-motion"?: "fade" | "rise" | "scale";
}>;

interface Props {
  children: PanelElement | false | null | undefined;
  durationMs?: number;
  motion?: "fade" | "rise" | "scale";
  initial?: boolean;
}

const DEFAULT_EXIT_MS = 180;

export function useRetainThroughExit(present: boolean, durationMs = DEFAULT_EXIT_MS) {
  const [retained, setRetained] = useState(present);
  useLayoutEffect(() => {
    if (present) {
      setRetained(true);
      return;
    }
    if (!retained) return;
    if (durationMs <= 0 || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      setRetained(false);
      return;
    }
    const timer = window.setTimeout(() => setRetained(false), durationMs);
    return () => window.clearTimeout(timer);
  }, [present, durationMs, retained]);
  return present || retained;
}

/** Retain a closing panel just long enough for its CSS exit. */
export function PanelTransition({ children, durationMs = DEFAULT_EXIT_MS, motion = "fade", initial = true }: Props) {
  const lastCommitted = useRef<PanelElement | null>(null);
  const initialChild = useRef(!initial && children ? { key: children.key } : null);
  const present = Boolean(children);
  const retained = useRetainThroughExit(present, durationMs);

  useLayoutEffect(() => {
    if (children) lastCommitted.current = children;
    else if (!retained) lastCommitted.current = null;
    if (!children || children.key !== initialChild.current?.key) initialChild.current = null;
  }, [children, retained]);

  const child = children || (retained ? lastCommitted.current : null);
  if (!child) return null;
  const phase = present ? initialChild.current?.key === child.key ? "steady" : "enter" : "exit";
  return cloneElement(child, {
    "data-panel-phase": phase,
    "data-panel-motion": motion,
    ...(!present ? { inert: "", "aria-hidden": true } : {}),
    style: { ...child.props.style, "--panel-duration": `${durationMs}ms` } as CSSProperties,
  });
}
