// Edge/corner resizing for the frameless HUD. tao's macOS
// `drag_resize_window` is NotSupported, so startResizeDragging always fails
// there; on macOS the renderer tracks the pointer and sets size/position
// itself. Windows and Linux keep the native call.
import { EXPANDED_MIN_SIZE } from "./geometry";
import { loadDpiApi, loadWindowApi } from "./nativeWindowApi";

export type ResizeDir =
  | "North" | "South" | "East" | "West"
  | "NorthEast" | "NorthWest" | "SouthEast" | "SouthWest";

export const RESIZE_CURSORS: Record<ResizeDir, string> = {
  North: "ns-resize", South: "ns-resize", East: "ew-resize", West: "ew-resize",
  NorthWest: "nwse-resize", SouthEast: "nwse-resize", NorthEast: "nesw-resize", SouthWest: "nesw-resize",
};

export interface Frame { x: number; y: number; w: number; h: number }

export function usesManualResize(platform = typeof navigator === "undefined" ? "" : navigator.platform): boolean {
  return /mac/i.test(platform);
}

/** New window frame (logical px) after dragging an edge/corner by dx, dy. */
export function computeResizeFrame(
  dir: ResizeDir, start: Frame, dx: number, dy: number, min: { w: number; h: number },
): Frame {
  let { x, y, w, h } = start;
  if (dir.includes("East")) w = Math.max(min.w, start.w + dx);
  if (dir.includes("West")) { w = Math.max(min.w, start.w - dx); x = start.x + start.w - w; }
  if (dir.includes("South")) h = Math.max(min.h, start.h + dy);
  if (dir.includes("North")) { h = Math.max(min.h, start.h - dy); y = start.y + start.h - h; }
  return { x, y, w, h };
}

/**
 * Follow the pointer until the button is released. The listeners are attached
 * before any await so a quick release can never leave the resize running.
 */
export async function trackPointerResize(dir: ResizeDir, origin: { screenX: number; screenY: number }): Promise<boolean> {
  let latest = { x: origin.screenX, y: origin.screenY };
  let done = false;
  const onMove = (e: MouseEvent) => {
    if (e.buttons === 0) { done = true; return; }
    latest = { x: e.screenX, y: e.screenY };
  };
  const onUp = () => { done = true; };
  window.addEventListener("mousemove", onMove, true);
  window.addEventListener("mouseup", onUp, true);
  try {
    const { getCurrentWindow } = await loadWindowApi();
    const { LogicalSize, LogicalPosition } = await loadDpiApi();
    const win = getCurrentWindow();
    const [size, pos, scale] = await Promise.all([win.innerSize(), win.outerPosition(), win.scaleFactor()]);
    const start: Frame = { x: pos.x / scale, y: pos.y / scale, w: size.width / scale, h: size.height / scale };
    let applied = { ...start };
    while (!done) {
      const next = computeResizeFrame(dir, start, latest.x - origin.screenX, latest.y - origin.screenY, {
        w: EXPANDED_MIN_SIZE.width, h: EXPANDED_MIN_SIZE.height,
      });
      if (next.x !== applied.x || next.y !== applied.y || next.w !== applied.w || next.h !== applied.h) {
        applied = next;
        await Promise.all([
          win.setSize(new LogicalSize(next.w, next.h)),
          next.x !== start.x || next.y !== start.y ? win.setPosition(new LogicalPosition(next.x, next.y)) : undefined,
        ]);
      } else {
        await new Promise((resolve) => requestAnimationFrame(() => resolve(undefined)));
      }
    }
    return true;
  } catch (e) {
    console.error("[window] pointer resize failed", e);
    return false;
  } finally {
    window.removeEventListener("mousemove", onMove, true);
    window.removeEventListener("mouseup", onUp, true);
  }
}
