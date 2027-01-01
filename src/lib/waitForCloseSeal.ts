import { useAppStore } from "../stores/appStore";
import type { UiSlice } from "../stores/slices/uiSlice";
import { isFinishedMeetingBanner } from "./commandOutbox";

// UI observation only. Expiry never releases native custody or a queued Stop.
export const CLOSE_SEAL_WAIT_MS = 30_000;
// Windows: a Stop that is catching up on parked audio can outlast one wait. While the sidecar is
// connected and still owns that Stop the meeting is being saved, so the wait is renewed. The cap
// (2 min) covers the longest Stop: about 81 s of caption flush, then the seal.
export const CLOSE_SEAL_WINDOWS_MAX_WAITS = 4;
export type CloseSealOutcome = "sealed" | "timeout" | "superseded" | "foreign" | "failed" | "aborted";

export function hasForeignCloseOwner(activeSessionId: string | null, sessionId: string | null): boolean {
  return activeSessionId !== null && activeSessionId !== sessionId;
}

export function hasMatchingCloseSeal(state: ReturnType<typeof useAppStore.getState>, sessionId: string | null): boolean {
  return sessionId !== null && !state.isRecording && state.stopPendingSessionId === null
    && state.lastSealedSession?.sessionId === sessionId;
}

export function waitForCloseSeal(
  sessionId: string, request: NonNullable<UiSlice["closeConfirm"]>, signal: AbortSignal,
  onStillSaving?: () => void,
): Promise<CloseSealOutcome> {
  if (signal.aborted) return Promise.resolve("aborted");
  return new Promise((resolve) => {
    let timer: ReturnType<typeof setTimeout>;
    let waits = 1;
    const expire = () => {
      const state = useAppStore.getState();
      if (/Windows/.test(navigator.userAgent) && waits < CLOSE_SEAL_WINDOWS_MAX_WAITS
        && state.connectionStatus === "connected" && state.stopPendingSessionId === sessionId) {
        waits += 1;
        timer = setTimeout(expire, CLOSE_SEAL_WAIT_MS);
        onStillSaving?.();
      } else finish("timeout");
    };
    const finish = (outcome: CloseSealOutcome) => {
      unsubscribe();
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      resolve(outcome);
    };
    const abort = () => finish("aborted");
    const check = () => {
      const state = useAppStore.getState();
      if (state.closeConfirm !== request) return finish("superseded");
      if (hasForeignCloseOwner(state.activeSessionId, sessionId)) return finish("foreign");
      if (isFinishedMeetingBanner(state.sidecarErrorCode)) return finish("failed");
      if (!state.capturePending && hasMatchingCloseSeal(state, sessionId)) return finish("sealed");
    };
    const unsubscribe = useAppStore.subscribe(check);
    timer = setTimeout(expire, CLOSE_SEAL_WAIT_MS);
    signal.addEventListener("abort", abort, { once: true });
    check();
  });
}
