import { useEffect, useRef } from "react";
import { useAppStore } from "../stores/appStore";
import { isTauri } from "../lib/tauriWindow";
import { nativeCaptureErrorMessage } from "../lib/micError";

interface CaptureEventPayload {
  kind: "mic" | "system";
  session_id: string | null;
  code: number;
  reason: string;
}

// U8/U9 (meeting-upgrade-plan): the Rust supervisor (src-tauri/src/lib.rs
// spawn_capture_supervisor) restarts a crashed capture binary up to 3 times
// with backoff, emitting "capture-exited" on every unexpected exit (whether
// or not it got respawned) and "capture-failed" once restarts are exhausted.
// Without this hook a crashed capture binary left the UI showing "Recording"
// with no audio actually flowing and no visible error (the gap this closes).
export function useCaptureSupervision(
  isCurrentSession: (sessionId: string | null) => boolean,
  onFailed: (kind: "mic" | "system", sessionId: string) => void,
) {
  const setMicError = useAppStore((s) => s.setMicError);
  const setCaptureRecovering = useAppStore((s) => s.setCaptureRecovering);

  // C3 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): the Tauri event listener
  // below is attached ONCE (empty effect deps — re-subscribing on every
  // render would churn the listen()/unlisten() calls for no benefit). But
  // HUD.tsx passes a brand-new `onFailed` closure on every render, over
  // whatever `settings.mode`/`handleStopRecording` were AT THAT RENDER. If
  // the effect captured `onFailed` directly, it would keep calling the
  // FIRST render's stale closure forever, even after the user switched
  // modes. A ref sidesteps this: it's updated on every render (cheap, no
  // effect re-run), and the listener always reads the CURRENT value at
  // call time via `onFailedRef.current`.
  const onFailedRef = useRef(onFailed);
  onFailedRef.current = onFailed;
  const isCurrentSessionRef = useRef(isCurrentSession);
  isCurrentSessionRef.current = isCurrentSession;

  useEffect(() => {
    if (!isTauri()) return;
    let unlistenExited: (() => void) | undefined;
    let unlistenRecovered: (() => void) | undefined;
    let unlistenFailed: (() => void) | undefined;
    let cancelled = false;

    (async () => {
      try {
        const { listen } = await import("@tauri-apps/api/event");
        const exitedUnlisten = await listen<CaptureEventPayload>("capture-exited", (event) => {
          const { kind, session_id: sessionId } = event.payload;
          // Supervisor events are queued across the native/renderer process
          // boundary. A crash from attempt A can therefore arrive after the
          // user has already started B. Missing or non-matching identity is
          // not evidence about the current capture and must have no UI effect.
          if (!isCurrentSessionRef.current(sessionId)) return;
          setCaptureRecovering(kind, true);
        });
        if (cancelled) {
          exitedUnlisten();
        } else {
          unlistenExited = exitedUnlisten;
        }

        const recoveredUnlisten = await listen<CaptureEventPayload>("capture-recovered", (event) => {
          const { kind, session_id: sessionId } = event.payload;
          if (!isCurrentSessionRef.current(sessionId)) return;
          setCaptureRecovering(kind, false);
        });
        if (cancelled) {
          recoveredUnlisten();
        } else {
          unlistenRecovered = recoveredUnlisten;
        }

        const failedUnlisten = await listen<CaptureEventPayload>("capture-failed", (event) => {
          const { kind, session_id: sessionId, code } = event.payload;
          if (!sessionId || !isCurrentSessionRef.current(sessionId)) return;
          setCaptureRecovering(kind, false);
          setMicError(nativeCaptureErrorMessage(kind, code));
          onFailedRef.current(kind, sessionId);
        });
        if (cancelled) {
          failedUnlisten();
        } else {
          unlistenFailed = failedUnlisten;
        }
      } catch (e) {
        console.error("[capture-supervision] failed to attach listeners", e);
      }
    })();

    return () => {
      cancelled = true;
      unlistenExited?.();
      unlistenRecovered?.();
      unlistenFailed?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
}
