(() => {
  const compact = document.querySelector('[role="log"][aria-label="Live captions"], [role="log"][aria-label="실시간 자막"]');
  const stopButton = document.querySelector('[data-hud-panel] button[aria-label="Stop"], [data-hud-panel] button[aria-label="중지"]');
  const expanded = stopButton && document.querySelector('[role="log"][aria-label="Live transcript"], [role="log"][aria-label="실시간 대화록"]');
  const viewport = compact?.firstElementChild ?? expanded;
  const diagnostics = {
    visibility: document.visibilityState,
    captionWindow: Boolean(viewport),
    button: stopButton !== null,
    elements: viewport?.querySelectorAll("p[lang]").length ?? 0,
  };
  const rows = [];
  if (document.visibilityState === "visible" && viewport) {
    const bounds = viewport.getBoundingClientRect();
    for (const line of viewport.querySelectorAll("p[lang], p[data-caption-track]")) {
      const style = getComputedStyle(line);
      if (style.visibility !== "visible" || Number(style.opacity) === 0) continue;
      const range = document.createRange();
      range.selectNodeContents(line);
      const rectangles = Array.from(range.getClientRects());
      const visible = rectangles.length > 0 && rectangles.every((rect) =>
        rect.width > 0 && rect.height > 0 &&
        rect.top >= Math.max(0, bounds.top) &&
        rect.bottom <= Math.min(window.innerHeight, bounds.bottom) &&
        rect.left >= Math.max(0, bounds.left) &&
        rect.right <= Math.min(window.innerWidth, bounds.right) &&
        line.contains(document.elementFromPoint(
          (rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2,
        )),
      );
      const text = line.innerText.trim();
      if (!visible || !text) continue;
      const parent = line.closest("[data-chunk-id]");
      const track = line.dataset.captionTrack;
      let lineage = null;
      if (parent && track) {
        const state = globalThis.__malbitAcceptanceTracks ??= { ids: new WeakMap(), next: 0 };
        if (!state.ids.has(parent)) state.ids.set(parent, ++state.next);
        lineage = `${state.ids.get(parent)}:${track}`;
      }
      rows.push({
        text,
        language: line.lang || "und",
        kind: line.dataset.captionLine ?? "draft",
        draft: line.getAttribute("role") === "status",
        lineage,
        observedAt: performance.timeOrigin + performance.now(),
      });
    }
  }
  const state = JSON.stringify(diagnostics);
  const changed = document.documentElement.dataset.acceptanceCaptionState !== state;
  if (changed) document.documentElement.dataset.acceptanceCaptionState = state;
  return {rows, diagnostics: changed ? diagnostics : null};
})()
