import { useEffect, useRef } from "react";
import { useAppStore } from "../stores/appStore";
import { isTauri, restoreWindow } from "../lib/tauriWindow";
import { loadDpiApi, loadWindowApi } from "../lib/nativeWindowApi";

// Global shortcuts, registered SYSTEM-WIDE via the Tauri plugin — which means
// every one of them is taken away from every other application on the Mac for
// as long as Malbit runs. That is a real cost, and it is only worth paying for
// an action you need while another app is focused.
//
// 2026-08-06 audit (X-1): `Cmd+Shift+Up/Down` used to be the opacity pair, and
// that is "select to the beginning/end of the document" in essentially every
// macOS text field. Registering it globally silently broke text selection
// everywhere, for a control that is only reachable while you are LOOKING at
// the HUD. Moved to a combination nothing else claims.
//
//   Cmd/Ctrl+Shift+H          toggle window visibility   (needed while hidden)
//   Cmd/Ctrl+Shift+R          start recording / ask to stop  (X-9: a second
//                             press inside the window is what confirms a stop,
//                             since this fires while another app owns the
//                             keyboard and the confirmation cannot be answered
//                             any other way from there)
//   Cmd/Ctrl+Alt+Shift+Up/Dn  opacity +/- 5%
//   Cmd/Ctrl+Alt+Arrows       nudge window position
const SHORTCUTS = {
  toggle: "CommandOrControl+Shift+H",
  record: "CommandOrControl+Shift+R",
  opacityUp: "CommandOrControl+Alt+Shift+Up",
  opacityDown: "CommandOrControl+Alt+Shift+Down",
  left: "CommandOrControl+Alt+Left",
  right: "CommandOrControl+Alt+Right",
  up: "CommandOrControl+Alt+Up",
  down: "CommandOrControl+Alt+Down",
} as const;

const NUDGE = 24;

// Native shortcut registration is process-global, while React effects are
// instance-local and may be torn down/recreated back-to-back in StrictMode.
// Serialize setup and cleanup so an old generation can never unregister the
// shortcuts a newer generation just installed.
let hotkeyLifecycle: Promise<void> = Promise.resolve();

function scheduleHotkeyLifecycle(task: () => Promise<void>): Promise<void> {
  const scheduled = hotkeyLifecycle.catch(() => {}).then(task);
  hotkeyLifecycle = scheduled.catch(() => {});
  return scheduled;
}

const DISPLAY_PARTS: Record<string, string> = {
  // This product surface is macOS; the wire-level Tauri name is never shown.
  CommandOrControl: "⌘",
  Shift: "⇧",
  Alt: "⌥",
  Up: "↑",
  Down: "↓",
  Left: "←",
  Right: "→",
};

export function displayShortcut(combo: string): string {
  return combo.split("+").map((part) => DISPLAY_PARTS[part] ?? part).join("");
}

export function useHotkeys(onToggleRecording?: () => void) {
  // The callback is re-created on every HUD render; a ref keeps the listener
  // (registered once) reading the CURRENT one instead of the first render's.
  const onToggleRecordingRef = useRef(onToggleRecording);
  onToggleRecordingRef.current = onToggleRecording;

  useEffect(() => {
    if (!isTauri()) return;
    let unregister: ((shortcuts: string | string[]) => Promise<void>) | null = null;
    const registered: string[] = [];
    let cancelled = false;

    const setup = scheduleHotkeyLifecycle(async () => {
      if (cancelled) return;
      try {
        const { register, unregister: unregisterShortcuts } = await import(
          "@tauri-apps/plugin-global-shortcut"
        );
        const { getCurrentWindow } = await loadWindowApi();
        const { PhysicalPosition } = await loadDpiApi();
        const win = getCurrentWindow();
        unregister = unregisterShortcuts;

        const adjustOpacity = (delta: number) => {
          const { settings, updateSettings } = useAppStore.getState();
          const next = Math.min(100, Math.max(20, settings.opacity + delta));
          updateSettings({ opacity: next });
        };


        const nudge = async (dx: number, dy: number) => {
          try {
            const pos = await win.outerPosition();
            await win.setPosition(new PhysicalPosition(pos.x + dx, pos.y + dy));
          } catch (error) {
            console.error("[hotkeys] window move failed", error);
          }
        };

        // Registered INDIVIDUALLY. They used to share one try block, so a
        // conflict on the first (another app already owns Cmd+Shift+H) aborted
        // registration of all six that followed — and the only report was a
        // console.error nobody reads, while the README went on promising all
        // of them worked.
        const claim = async (combo: string, handler: Parameters<typeof register>[1]) => {
          if (cancelled) return;
          try {
            await register(combo, handler);
            registered.push(combo);
          } catch {
            // Another app owns this combo; the shortcut simply is not available.
          }
        };

        await claim(SHORTCUTS.toggle, async (e) => {
          if (e.state !== "Pressed") return;
          try {
            // A minimised window counts as hidden.
            if ((await win.isVisible()) && !(await win.isMinimized())) await win.hide();
            else {
              await restoreWindow(win);
              await win.show();
            }
          } catch (error) {
            console.error("[hotkeys] window visibility toggle failed", error);
          }
        });
        // The most frequent live-meeting action, and the only one that was
        // mouse-only: the meeting starts NOW and the presenter should not be
        // hunting a 26px button in a frameless always-on-top overlay.
        await claim(SHORTCUTS.record, (e) => {
          if (e.state === "Pressed") onToggleRecordingRef.current?.();
        });
        await claim(SHORTCUTS.opacityUp, (e) => e.state === "Pressed" && adjustOpacity(5));
        await claim(SHORTCUTS.opacityDown, (e) => e.state === "Pressed" && adjustOpacity(-5));
        await claim(SHORTCUTS.left, (e) => e.state === "Pressed" && nudge(-NUDGE, 0));
        await claim(SHORTCUTS.right, (e) => e.state === "Pressed" && nudge(NUDGE, 0));
        await claim(SHORTCUTS.up, (e) => e.state === "Pressed" && nudge(0, -NUDGE));
        await claim(SHORTCUTS.down, (e) => e.state === "Pressed" && nudge(0, NUDGE));
      } catch (e) {
        console.error("[hotkeys] registration failed", e);
      }
    });

    return () => {
      cancelled = true;
      // Enqueue cleanup behind this generation's setup. A new mount enqueues
      // behind this cleanup, closing both the late-register and old-cleanup-
      // erases-new-generation races. Unregister only what this hook claimed;
      // plugin-wide unregisterAll could erase an unrelated native owner.
      void scheduleHotkeyLifecycle(async () => {
        await setup.catch(() => {});
        if (unregister && registered.length > 0) {
          try {
            await unregister(registered);
          } catch (error) {
            console.error("[hotkeys] cleanup failed", error);
          }
        }
      });
    };
  }, []);
}
