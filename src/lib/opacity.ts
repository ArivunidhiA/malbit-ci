// Map the 20-100% opacity slider to the solid-black panel background alpha.
// The point of lowering opacity is to dim/lighten the panel so the content
// behind the HUD gets sharper; text always stays fully opaque (this only
// affects the glass-panel background).
//
// 2026-07-26 ([omitted] UI-01): the old range (0.15 at 20%, genuinely
// see-through) let the slider drop the panel's contrast below WCAG AA for
// the white transcript text over an arbitrary, unknown desktop background
// (a white document, a bright slide). 0.5 was the measured floor at which white
// text keeps >=4.5:1 over a worst-case (pure white) background with no blur.
// 2026-07-31: blur was removed (multi-second stale-frame freeze when the
// slider changed the alpha on the blurred element) and the floor moved to
// 0.55 to keep that margin without blur.
// 2026-12-13 (owner decision): a frosted blur is back on .glass-panel, but on
// a STATIC ::before layer; this alpha only ever reaches the separate ::after
// tint above it (globals.css), never the filtered element. The floor stays
// at 0.55: blur is extra margin, not a reason to lower it.

// Normalize the 20-100 slider value to 0..1 across its usable range.
function norm(opacity: number): number {
  const t = Math.min(100, Math.max(20, opacity)) / 100;
  return (t - 0.2) / 0.8;
}

// 20% -> 0.55 (legible floor even without blur, still visibly lighter), 100% -> 0.95 (near-opaque black).
export function opacityToAlpha(opacity: number): number {
  return Number((0.55 + 0.4 * norm(opacity)).toFixed(3));
}


/**
 * The secondary-ink colour for a given panel opacity.
 *
 * 2026-08-06 [omitted] (X-3). `opacityToAlpha`'s floor was measured so that WHITE
 * text keeps >=4.5:1 over a worst-case (pure white) background. Nothing else
 * was measured, and the original-language line — the one bilingual readers use
 * to check the translation — is a fixed mid-grey (#9CA3AF). At the floor the
 * panel composites to roughly rgb(115), where that grey lands near 1.8:1:
 * effectively invisible in exactly the situation the slider exists for, a HUD
 * dimmed over a bright shared slide.
 *
 * Raising the floor would de[omitted]t the slider, and painting the line pure white
 * would erase the primary/secondary hierarchy at full opacity where it reads
 * perfectly well. So the ink moves instead: mid-grey when the panel is opaque
 * and there is contrast to spare, brightening toward white as the panel dims
 * and the background starts showing through.
 */
export function secondaryInk(opacity: number): string {
  const t = norm(opacity);                 // 0 at the dim[omitted]t, 1 at opaque
  // #E8EAED (near-white, ~6.9:1 at the floor) -> #9CA3AF (the designed grey).
  const from = [0xe8, 0xea, 0xed];
  const to = [0x9c, 0xa3, 0xaf];
  const channel = (i: number) =>
    Math.round(from[i] + (to[i] - from[i]) * t);
  return `rgb(${channel(0)}, ${channel(1)}, ${channel(2)})`;
}

/**
 * Hot path (every slider move): set the opacity of the tint element
 * (.glass-tint) directly. Measured in WKWebView (2026-12-16): writing ANY custom
 * property on .glass-panel or :root re-resolves style for the whole subtree and
 * costs ~20 ms of extra latency per move, while a direct opacity write on this
 * leaf element paints in about one frame. So no custom property is touched here.
 */
export function applyOpacityTint(opacity: number): void {
  if (typeof document === "undefined") return;
  const alpha = String(opacityToAlpha(opacity));
  document.querySelectorAll<HTMLElement>(".glass-tint").forEach((tint) => { tint.style.opacity = alpha; });
}

/**
 * Commit (slider released, key step, 250 ms settle, config reload, first paint):
 * the tint, then the root custom properties (so a tint mounted later inherits
 * the value) and the secondary ink. Setting the ink recolours every secondary
 * text node, so it runs once per drag, never per pointer move.
 */
export function applyOpacityVars(opacity: number): void {
  if (typeof document === "undefined") return;
  applyOpacityTint(opacity);
  const root = document.documentElement.style;
  root.setProperty("--glass-alpha", String(opacityToAlpha(opacity)));
  root.setProperty("--hud-secondary", secondaryInk(opacity));
}
