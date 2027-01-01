/** Two frame opportunities after React commit; diagnostic, not live readiness. */
export function afterPaint(
  report: () => void,
  request = requestAnimationFrame,
  cancel = cancelAnimationFrame,
): () => void {
  let disposed = false;
  let frame = request(() => {
    if (disposed) return;
    frame = request(() => { if (!disposed) report(); });
  });
  return () => { disposed = true; cancel(frame); };
}
