import { invokeMalbit } from "./tauriInvoke";
import { isCloseGeneration } from "./closeGeneration";
import { loadDpiApi, loadWindowApi } from "./nativeWindowApi";
import { EXPANDED_MIN_SIZE } from "./geometry";
import { trackPointerResize, usesManualResize, type ResizeDir } from "./windowResize";

// Thin wrappers around the Tauri window API that degrade gracefully when
// running in a plain browser (e.g. `pnpm dev` without Tauri), where the APIs
// are unavailable. All calls are dynamically imported so the browser bundle
// never hard-depends on the Tauri runtime.

export type { ResizeDir };

export function isTauri(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function win() {
  const { getCurrentWindow } = await loadWindowApi();
  return getCurrentWindow();
}

export async function startResize(
  direction: ResizeDir,
  pointer?: { screenX: number; screenY: number },
): Promise<boolean> {
  if (!isTauri()) return false;
  if (pointer && usesManualResize()) return trackPointerResize(direction, pointer);
  try {
    await (await win()).startResizeDragging(direction as never);
    return true;
  } catch (e) {
    console.error("[window] startResize failed", e);
    return false;
  }
}

/** Keyboard equivalent of the native pointer resize handles. */
export async function resizeWindowWithArrow(key: string, step = 16): Promise<boolean> {
  if (!isTauri()) return false;
  const delta = {
    ArrowLeft: [-step, 0],
    ArrowRight: [step, 0],
    ArrowUp: [0, -step],
    ArrowDown: [0, step],
  }[key];
  if (!delta) return false;
  try {
    const currentWindow = await win();
    const [size, scale] = await Promise.all([
      currentWindow.innerSize(),
      currentWindow.scaleFactor(),
    ]);
    const { LogicalSize } = await loadDpiApi();
    await currentWindow.setSize(new LogicalSize(
      Math.max(EXPANDED_MIN_SIZE.width, size.width / scale + delta[0]),
      Math.max(EXPANDED_MIN_SIZE.height, size.height / scale + delta[1]),
    ));
    return true;
  } catch (e) {
    console.error("[window] keyboard resize failed", e);
    return false;
  }
}

export async function startDrag(): Promise<void> {
  if (!isTauri()) return;
  try {
    await (await win()).startDragging();
  } catch (e) {
    console.error("[window] startDrag failed", e);
  }
}

// Minimize to the Dock, normal-app style. Native miniaturize() is a no-op for
// this window (borderless + alwaysOnTop + visibleOnAllWorkspaces all block macOS
// miniaturize:), so instead we HIDE it. The app keeps its Dock icon
// (skipTaskbar:false), and clicking that Dock icon fires RunEvent::Reopen in the
// Rust shell, which shows the window again. Net: click "–" to tuck it away,
// click the Dock icon to bring it back.
// Windows minimises to the taskbar like any other app.
export async function minimizeWindow(): Promise<void> {
  if (!isTauri()) return;
  try {
    const current = await win();
    await (isWindows() ? current.minimize() : current.hide());
  } catch (e) {
    console.error("[window] minimize failed", e);
  }
}

export const isWindows = () => navigator.platform?.startsWith("Win");

/** show() leaves a minimised Windows window where it is, and isVisible() is true for it. */
export async function restoreWindow(window: { unminimize(): Promise<void> }): Promise<void> {
  if (isWindows()) await window.unminimize();
}

export async function toggleMaximizeWindow(): Promise<void> {
  if (!isTauri()) return;
  try {
    await (await win()).toggleMaximize();
  } catch (e) {
    console.error("[window] maximize or restore failed", e);
  }
}

export async function closeWindow(): Promise<void> {
  if (!isTauri()) {
    window.close();
    return;
  }
  try {
    await (await win()).close();
  } catch (e) {
    console.error("[window] close failed", e);
  }
}

/**
 * F-20 (2026-08-08): the renderer's half of the native close contract.
 *
 * Rust emits `close-requested` with a positive safe-integer close generation and
 * then prevents the close, so the window stays put until this side answers
 * with exactly one of these two. The event is emitted BEFORE the prevent, so a
 * renderer that never answers loses the window rather than trapping the user
 * in it — which is the right failure direction, and the reason the escape
 * hatch is a press count rather than a timeout: a slow answer must never cost
 * a recording.
 */
export async function confirmCloseWindow(generation: number, discard = false): Promise<boolean> {
  if (!isCloseGeneration(generation)) return false;
  if (!isTauri()) {
    window.close();
    return true;
  }
  try {
    await invokeMalbit("confirm_close_window", { generation, discard });
    return true;
  } catch (e) {
    console.error("[window] confirm_close_window failed", e);
    return false;
  }
}

/** The user backed out. Also resets the force-press counter on the Rust side. */
export async function cancelCloseWindow(generation: number): Promise<void> {
  if (!isCloseGeneration(generation)) return;
  if (!isTauri()) return;
  try {
    await invokeMalbit("cancel_close_window", { generation });
  } catch (e) {
    console.error("[window] cancel_close_window failed", e);
  }
}

/** Subscribe to the native close request. Returns an unlisten function. */
export async function onCloseRequested(
  handler: (payload: { generation: number; sessionState: string; pressesUntilForce: number; observationError?: string }) => void
): Promise<() => void> {
  if (!isTauri()) return () => {};
  try {
    const { listen } = await import("@tauri-apps/api/event");
    let lastGeneration = 0;
    return await listen<Record<string, unknown>>("close-requested", (event) => {
      const p = (event.payload ?? {}) as Record<string, unknown>;
      const generation = p.close_generation;
      if (!isCloseGeneration(generation) || generation <= lastGeneration) return;
      lastGeneration = generation;
      handler({
        generation,
        sessionState: typeof p.session_state === "string" ? p.session_state : "",
        observationError: typeof p.observation_error === "string" ? p.observation_error : undefined,
        pressesUntilForce:
          typeof p.presses_until_force === "number" ? p.presses_until_force : 0,
      });
    });
  } catch (e) {
    console.error("[window] could not subscribe to close-requested", e);
    return () => {};
  }
}

export async function setClickThrough(enabled: boolean): Promise<void> {
  if (!isTauri()) return;
  try {
    await (await win()).setIgnoreCursorEvents(enabled);
  } catch (e) {
    console.error("[window] setIgnoreCursorEvents failed", e);
  }
}

export async function setContentProtected(enabled: boolean): Promise<boolean> {
  if (!isTauri()) return true;
  try {
    await (await win()).setContentProtected(enabled);
    return true;
  } catch (e) {
    console.error("[window] setContentProtected failed", e);
    return false;
  }
}
