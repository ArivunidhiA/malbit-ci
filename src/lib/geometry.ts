// 2026-07-26 ([omitted] MAC-07): a saved window position was only checked for
// `x >= 0 && y >= 0` before restoring — that neither confirms the position
// is still on a CONNECTED display (a saved position from a since-unplugged
// second monitor passes) nor correctly allows a left-arranged display's
// legitimately negative x. Pure helper so the actual visibility check is
// unit-testable without a Tauri runtime.

export const EXPANDED_MIN_SIZE = { width: 280, height: 320 } as const;

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface MonitorLike {
  position: { x: number; y: number };
  size: { width: number; height: number };
}

// A window is "visible" if at least a MARGIN-px strip of it overlaps some
// monitor's bounds — enough to grab and drag back, not necessarily fully
// on-screen (a window straddling two monitors, or partly off an edge on
// purpose, still counts).
const MARGIN = 40;

export function isGeometryVisible(g: Rect, monitors: MonitorLike[]): boolean {
  return monitors.some((m) => {
    const left = m.position.x;
    const top = m.position.y;
    const right = m.position.x + m.size.width;
    const bottom = m.position.y + m.size.height;
    return (
      g.x < right - MARGIN &&
      g.x + g.w > left + MARGIN &&
      g.y < bottom - MARGIN &&
      g.y + g.h > top + MARGIN
    );
  });
}
