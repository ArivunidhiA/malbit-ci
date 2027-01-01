import { useEffect, useRef } from "react";
import type { Monitor } from "@tauri-apps/api/window";
import { isTauri } from "../lib/tauriWindow";
import { EXPANDED_MIN_SIZE, isGeometryVisible } from "../lib/geometry";
import { loadDpiApi, loadWindowApi } from "../lib/nativeWindowApi";

const GEOMETRY_KEY = "malbit.hud.geometry.v2";

interface Geometry {
  w: number;
  h: number;
  x: number;
  y: number;
}

// Persists window size + position across launches and restores on start,
// clamped so a saved off-screen window can't get lost.
export { EXPANDED_MIN_SIZE } from "../lib/geometry";
// Reserved notice row (h-9 in HUD.tsx). Compact windows include the row
// without reducing the height available to captions or controls.
export const TOAST_BAND_HEIGHT = 36;
export const COLLAPSED_WINDOW_HEIGHT = 44 + TOAST_BAND_HEIGHT;
export const COLLAPSED_WINDOW_WIDTH = 240;
export const CAPTIONS_WINDOW_WIDTH = 440;
// Notch while recording: a fixed four-line caption box (CaptionStrip.tsx):
// 68px of text (18 + 16 + 18 + 16) inside 4px padding, in a 76px box, plus the
// panel's own 4px top and bottom padding.
export const CAPTIONS_PANEL_HEIGHT = 84;
export const CAPTIONS_WINDOW_HEIGHT = CAPTIONS_PANEL_HEIGHT + TOAST_BAND_HEIGHT;
// Idle notch: one header row, or tall enough to hold its open menu.
export const STRIP_WINDOW_HEIGHT = 52 + TOAST_BAND_HEIGHT;
export const STRIP_MENU_WINDOW_HEIGHT = 400 + TOAST_BAND_HEIGHT;
// Mirrors the root font sizes in globals.css.
const FONT_SCALE = { small: 1, medium: 17.5 / 16, large: 19 / 16, room: 22 / 16 } as const;

// Bigger text needs a bigger window to fit without scrolling. Only grows, and
// never past the screen's work area.
function atTextSize(
  geometry: Geometry, fontSize: keyof typeof FONT_SCALE, monitor: Pick<Monitor, "workArea" | "scaleFactor">,
): Geometry {
  const grow = FONT_SCALE[fontSize] ?? 1;
  if (grow === 1) return geometry;
  const { position, size } = monitor.workArea;
  const w = Math.min(size.width, Math.max(geometry.w, Math.round(420 * grow * monitor.scaleFactor)));
  const h = Math.min(size.height, Math.max(geometry.h, Math.round(560 * grow * monitor.scaleFactor)));
  return {
    w, h,
    x: Math.max(position.x, Math.min(geometry.x, position.x + size.width - w)),
    y: Math.max(position.y, Math.min(geometry.y, position.y + size.height - h)),
  };
}

type WindowMode = "expanded" | "collapsed" | "captions" | "strip" | "stripMenu" | "fullscreen";

function defaultGeometry(monitor: Pick<Monitor, "workArea" | "scaleFactor">): Geometry {
  const { position, size } = monitor.workArea;
  const w = Math.min(size.width, Math.round(420 * monitor.scaleFactor));
  const h = Math.min(size.height, Math.round(560 * monitor.scaleFactor));
  return {
    w, h,
    x: position.x + Math.round((size.width - w) / 2),
    y: position.y + Math.min(Math.round(10 * monitor.scaleFactor), size.height - h),
  };
}

// The collapsed pill and captions window have fixed native sizes; grow them
// with the Settings font size (root rem scale) so their text is not clipped.
function textScale(): number {
  const px = parseFloat(getComputedStyle(document.documentElement).fontSize);
  return px > 0 ? px / 16 : 1;
}

function pillGeometry(geometry: Geometry, scale: number, area?: Monitor["workArea"]): Geometry {
  const w = Math.min(Math.round(COLLAPSED_WINDOW_WIDTH * scale * textScale()), area?.size.width ?? Infinity);
  const h = Math.min(Math.round(COLLAPSED_WINDOW_HEIGHT * scale * textScale()), area?.size.height ?? Infinity);
  let x = geometry.x + Math.round((geometry.w - w) / 2);
  let y = geometry.y + geometry.h - h;
  if (area) {
    x = Math.max(area.position.x, Math.min(x, area.position.x + area.size.width - w));
    y = Math.max(area.position.y, Math.min(y, area.position.y + area.size.height - h));
  }
  return { w, h, x, y };
}

function captionGeometry(
  geometry: Geometry, scale: number, area?: Monitor["workArea"], height = CAPTIONS_WINDOW_HEIGHT,
): Geometry {
  const w = Math.min(Math.round(CAPTIONS_WINDOW_WIDTH * scale * textScale()), area?.size.width ?? Infinity);
  const h = Math.min(Math.round(height * scale * textScale()), area?.size.height ?? Infinity);
  return {
    w, h,
    x: area ? area.position.x + Math.round((area.size.width - w) / 2)
      : geometry.x + Math.round((geometry.w - w) / 2),
    y: area ? area.position.y + Math.min(Math.round(10 * scale), area.size.height - h) : geometry.y,
  };
}

// Full screen fills the display's work area (menu bar and notch stay clear).
function fullscreenGeometry(area?: Monitor["workArea"]): Geometry | null {
  return area ? { w: area.size.width, h: area.size.height, x: area.position.x, y: area.position.y } : null;
}

// Captions and full screen both leave the saved window untouched and come
// back to its exact place when they end.
const restoresPosition = (mode: WindowMode) => mode === "captions" || mode === "strip"
  || mode === "stripMenu" || mode === "fullscreen";

// Captions and the idle strip share the top-centre notch placement.
function notchGeometry(
  mode: WindowMode, geometry: Geometry, scale: number, area?: Monitor["workArea"],
): Geometry {
  return captionGeometry(geometry, scale, area,
    mode === "strip" ? STRIP_WINDOW_HEIGHT
      : mode === "stripMenu" ? STRIP_MENU_WINDOW_HEIGHT : CAPTIONS_WINDOW_HEIGHT);
}
const isNotch = (mode: WindowMode) => mode === "captions" || mode === "strip" || mode === "stripMenu";

export function useWindowGeometry(
  isCollapsed = false, captionsOnly = false, fullscreen = false, strip: "strip" | "menu" | null = null,
  fontSize: keyof typeof FONT_SCALE = "small",
) {
  const mode: WindowMode = isCollapsed ? "collapsed" : captionsOnly ? "captions"
    : strip ? (strip === "menu" ? "stripMenu" : "strip") : fullscreen ? "fullscreen" : "expanded";
  const modeRef = useRef(mode);
  const previousModeRef = useRef(mode);
  const previousFontRef = useRef(fontSize);
  const resizingRef = useRef(false);
  const expandedRef = useRef<(Geometry & { restorePosition: boolean }) | null>(null);
  if (modeRef.current !== mode) resizingRef.current = true;
  modeRef.current = mode;

  useEffect(() => {
    if (!isTauri()) return;
    let unlistenResize: (() => void) | null = null;
    let unlistenMove: (() => void) | null = null;
    let saveTimer: ReturnType<typeof setTimeout> | undefined;
    let cancelled = false;

    (async () => {
      try {
        const { getCurrentWindow, currentMonitor } = await loadWindowApi();
        const { PhysicalSize, PhysicalPosition } = await loadDpiApi();
        if (cancelled) return;
        const win = getCurrentWindow();

        const raw = localStorage.getItem(GEOMETRY_KEY);
        let saved: Geometry | null = null;
        try {
          if (raw) saved = JSON.parse(raw);
        } catch {
          // A corrupt preference falls back to the monitor's default placement.
        }
        let restored: Geometry | null = null;
        let restoredMonitor: Monitor | null = null;
        if (saved && Object.values(saved).every(Number.isFinite)
          && saved.w > 200 && saved.h > 100) {
          const { availableMonitors } = await loadWindowApi();
          const monitors = await availableMonitors();
          const geometry = saved;
          const monitor = monitors.find((display) => isGeometryVisible(geometry, [display]));
          if (monitor) {
            restoredMonitor = monitor;
            const { position, size } = monitor.workArea;
            const previousHeight = Math.min(size.height, Math.max(
              Math.ceil(size.height / 3),
              Math.ceil(EXPANDED_MIN_SIZE.height * monitor.scaleFactor),
            ));
            const previousDefault = saved.w === size.width && saved.h === previousHeight
              && saved.x === position.x && saved.y === position.y + size.height - previousHeight;
            const balanced = defaultGeometry(monitor);
            const previousBalanced = saved.w === balanced.w && saved.h === balanced.h
              && saved.x === balanced.x
              && saved.y === position.y + size.height - balanced.h
                - Math.min(Math.round(16 * monitor.scaleFactor), size.height - balanced.h);
            const w = Math.min(saved.w, size.width);
            const h = Math.min(saved.h, size.height);
            restored = previousDefault || previousBalanced ? balanced : {
              w, h,
              x: Math.max(position.x, Math.min(saved.x, position.x + size.width - w)),
              y: Math.max(position.y, Math.min(saved.y, position.y + size.height - h)),
            };
          }
        }
        if (!restored) {
          const monitor = await currentMonitor();
          if (monitor) {
            restoredMonitor = monitor;
            restored = atTextSize(defaultGeometry(monitor), fontSize, monitor);
          }
        }
        if (cancelled) return;
        if (restored) {
          const scale = restoredMonitor?.scaleFactor ?? 1;
          if (modeRef.current !== "expanded") {
            expandedRef.current = { ...restored, restorePosition: restoresPosition(modeRef.current) };
            restored = isNotch(modeRef.current)
              ? notchGeometry(modeRef.current, restored, scale, restoredMonitor?.workArea)
              : modeRef.current === "fullscreen"
                ? fullscreenGeometry(restoredMonitor?.workArea) ?? restored
                : pillGeometry(restored, scale, restoredMonitor?.workArea);
            if (modeRef.current === "collapsed" && captionsOnly && restoredMonitor) {
              restored.y = restoredMonitor.workArea.position.y + Math.min(
                Math.round(10 * scale), restoredMonitor.workArea.size.height - restored.h,
              );
              expandedRef.current.restorePosition = true;
            }
            await win.setMinSize(new PhysicalSize(restored.w, restored.h));
            if (cancelled) return;
          } else if (restored.w < EXPANDED_MIN_SIZE.width * scale || restored.h < EXPANDED_MIN_SIZE.height * scale) {
            await win.setMinSize(new PhysicalSize(
              Math.min(restored.w, Math.round(EXPANDED_MIN_SIZE.width * scale)),
              Math.min(restored.h, Math.round(EXPANDED_MIN_SIZE.height * scale)),
            ));
            if (cancelled) return;
          }
          await win.setSize(new PhysicalSize(restored.w, restored.h));
          if (cancelled) return;
          await win.setPosition(new PhysicalPosition(restored.x, restored.y));
        }

        const save = async () => {
          // A collapsed HUD is a temporary presentation state, not the user's
          // preferred window geometry. Persisting its 44px height made the
          // next launch indistinguishable from a broken window.
          if (cancelled || modeRef.current !== "expanded" || resizingRef.current) return;
          clearTimeout(saveTimer);
          saveTimer = setTimeout(async () => {
            try {
              if (cancelled || modeRef.current !== "expanded" || resizingRef.current) return;
              if (await win.isMaximized()) return;
              const size = await win.innerSize();
              const pos = await win.outerPosition();
              if (cancelled || modeRef.current !== "expanded" || resizingRef.current) return;
              const g: Geometry = { w: size.width, h: size.height, x: pos.x, y: pos.y };
              localStorage.setItem(GEOMETRY_KEY, JSON.stringify(g));
            } catch {
              /* ignore */
            }
          }, 400);
        };

        if (cancelled) return;
        const resize = await win.onResized(save);
        if (cancelled) { resize(); return; }
        unlistenResize = resize;
        const move = await win.onMoved(save);
        if (cancelled) { move(); return; }
        unlistenMove = move;
      } catch (e) {
        console.error("[geometry] setup failed", e);
      }
    })();

    return () => {
      cancelled = true;
      clearTimeout(saveTimer);
      unlistenResize?.();
      unlistenMove?.();
    };
  }, []);

  useEffect(() => {
    if (previousModeRef.current === mode || !isTauri()) return;
    const previousMode = previousModeRef.current;
    previousModeRef.current = mode;
    let cancelled = false;

    (async () => {
      try {
        const { getCurrentWindow, currentMonitor } = await loadWindowApi();
        const { LogicalSize, PhysicalSize, PhysicalPosition } = await loadDpiApi();
        if (cancelled) return;
        const win = getCurrentWindow();
        if (mode !== "expanded") {
          const current = await win.innerSize();
          if (cancelled) return;
          const position = await win.outerPosition();
          if (cancelled) return;
          if (previousMode === "expanded") {
            expandedRef.current = { w: current.width, h: current.height, ...position,
              restorePosition: restoresPosition(mode) };
          } else if (restoresPosition(mode) && expandedRef.current) {
            expandedRef.current.restorePosition = true;
          }
          const scale = await win.scaleFactor();
          if (cancelled) return;
          const monitor = await currentMonitor();
          if (cancelled) return;
          const currentGeometry = { w: current.width, h: current.height, ...position };
          const compact = isNotch(mode)
            ? notchGeometry(mode, currentGeometry, scale, monitor?.workArea)
            : mode === "fullscreen"
              ? fullscreenGeometry(monitor?.workArea) ?? currentGeometry
              : pillGeometry(currentGeometry, scale, monitor?.workArea);
          if (mode === "collapsed" && (previousMode === "captions" || captionsOnly)) {
            compact.y = captionGeometry(currentGeometry, scale, monitor?.workArea).y;
          }
          await win.setMinSize(new LogicalSize(compact.w / scale, compact.h / scale));
          if (cancelled) return;
          await win.setSize(new LogicalSize(compact.w / scale, compact.h / scale));
          if (cancelled) return;
          await win.setPosition(new PhysicalPosition(compact.x, compact.y));
        } else {
          const current = await win.innerSize();
          if (cancelled) return;
          const position = await win.outerPosition();
          if (cancelled) return;
          const monitor = await currentMonitor();
          if (cancelled) return;
          const scale = await win.scaleFactor();
          if (cancelled) return;
          await win.setMinSize(new LogicalSize(
            Math.min(EXPANDED_MIN_SIZE.width, (monitor?.workArea.size.width ?? Infinity) / scale),
            Math.min(EXPANDED_MIN_SIZE.height, (monitor?.workArea.size.height ?? Infinity) / scale),
          ));
          if (cancelled) return;
          const expanded = expandedRef.current;
          if (expanded) {
            let { w: width, h: height } = expanded;
            let x = expanded.restorePosition ? expanded.x : position.x + Math.round((current.width - width) / 2);
            let y = expanded.restorePosition ? expanded.y : position.y + current.height - height;
            if (monitor) {
              const area = monitor.workArea;
              width = Math.min(width, area.size.width);
              height = Math.min(height, area.size.height);
              x = Math.max(area.position.x, Math.min(x, area.position.x + area.size.width - width));
              y = Math.max(area.position.y, Math.min(y, area.position.y + area.size.height - height));
            }
            await win.setSize(new PhysicalSize(width, height));
            if (cancelled) return;
            await win.setPosition(new PhysicalPosition(x, y));
          }
          if (cancelled) return;
          expandedRef.current = null;
        }
      } catch (e) {
        console.error("[geometry] collapse resize failed", e);
      } finally {
        if (!cancelled) resizingRef.current = false;
      }
    })();

    return () => { cancelled = true; };
  }, [mode]);

  // Text size changed in Settings: grow the open window now.
  useEffect(() => {
    if (previousFontRef.current === fontSize) return;
    previousFontRef.current = fontSize;
    if (!isTauri()) return;
    (async () => {
      try {
        const { getCurrentWindow, currentMonitor } = await loadWindowApi();
        const { PhysicalSize, PhysicalPosition } = await loadDpiApi();
        const win = getCurrentWindow();
        const monitor = await currentMonitor();
        if (!monitor) return;
        if (modeRef.current !== "expanded") {
          // Full screen (or the pill): grow the size it will come back to.
          if (expandedRef.current) {
            expandedRef.current = { ...expandedRef.current, ...atTextSize(expandedRef.current, fontSize, monitor) };
          }
          return;
        }
        const [size, position] = [await win.innerSize(), await win.outerPosition()];
        if (await win.isMaximized()) return;
        const grown = atTextSize({ w: size.width, h: size.height, ...position }, fontSize, monitor);
        if (grown.w === size.width && grown.h === size.height) return;
        await win.setSize(new PhysicalSize(grown.w, grown.h));
        await win.setPosition(new PhysicalPosition(grown.x, grown.y));
      } catch (e) {
        console.error("[geometry] text size resize failed", e);
      }
    })();
  }, [fontSize]);
}
