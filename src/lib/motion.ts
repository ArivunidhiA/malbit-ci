/** True when the OS asks for reduced motion. Safe where matchMedia is absent. */
export function prefersReducedMotion(): boolean {
  return typeof window !== "undefined"
    && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
}
