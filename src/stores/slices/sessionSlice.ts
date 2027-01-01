import type { StateCreator } from "zustand";
import type { ConnectionStatus, SidecarHealth, SessionLifecycle } from "../../types";
import type { AppState } from "../types";
import { advanceStorageEpoch } from "../../lib/storageEpoch";

// Low-frequency poll results from the Rust shell's status commands.
// null = unknown (command unavailable — plain browser or not merged yet).
export interface PolledHealth {
  sidecar: boolean | null;
  ollama: boolean | null;
}

/** A normal cold launch needs 10-20 s before the sidecar listens; anything
 * past this is a real failure and must say so. */
export const STARTUP_TIMEOUT_MS = 90_000;

export interface SessionSlice {
  connectionStatus: ConnectionStatus;
  /** "starting" from launch until the first connection, a sidecar exit seen
   * after it was running, or STARTUP_TIMEOUT_MS. It never returns to
   * "starting", so a later connection loss is reported as a real problem. */
  startupPhase: "starting" | "settled";
  startupBeganAt: number;
  startupSawSidecar: boolean;
  /** True only after startup crash recovery has opened the recorder-admission
   * fence. Independent from sidecarReady: capture may be safe while STT/MT
   * are still loading. */
  captureReady: boolean;
  /** A Windows release built without the speech runtime: nothing can record. */
  speechNotIncluded: boolean;
  sidecarReady: boolean;
  sidecarError: string | null;
  /** The error code behind `sidecarError`, so a later health update can tell
   * whether the specific problem it names has actually resolved before
   * clearing the banner (e.g. "translation_backend_unavailable" clearing on
   * mt:"ready" must not also silently clear an unrelated active error). */
  sidecarErrorCode: string | null;
  health: SidecarHealth | null;
  polledHealth: PolledHealth;
  /** True once any backend status command has answered — gates repair UI. */
  servicesAvailable: boolean;
  activeSessionId: string | null;
  /** END_OF_MEETING_UX §4.3: the session id captured at the moment Stop was
   * pressed. `activeSessionId` can already be nulled by the time the
   * matching `session_state` "sealed" broadcast is processed, so the
   * wrap-up's open-trigger accepts either field — this one survives that
   * race. Set by HUD.handleStopRecording; cleared once the sealed handler
   * has reacted to it (or superseded by the next Stop). */
  stopPendingSessionId: string | null;
  viewedSessionId: string | null;
  sessionLifecycle: SessionLifecycle;

  setConnectionStatus: (status: ConnectionStatus) => void;
  setPolledHealth: (polled: PolledHealth) => void;
  setViewedSessionId: (sessionId: string | null) => void;
  setStopPendingSessionId: (sessionId: string | null) => void;
}

export const createSessionSlice: StateCreator<AppState, [], [], SessionSlice> = (set, get) => ({
  connectionStatus: "disconnected",
  startupPhase: "starting",
  startupBeganAt: Date.now(),
  startupSawSidecar: false,
  captureReady: false,
  speechNotIncluded: false,
  sidecarReady: false,
  sidecarError: null,
  sidecarErrorCode: null,
  health: null,
  polledHealth: { sidecar: null, ollama: null },
  servicesAvailable: false,
  activeSessionId: null,
  stopPendingSessionId: null,
  viewedSessionId: null,
  sessionLifecycle: {
    sessionId: null,
    state: "idle",
    completed: 0,
    total: 0,
    detail: null,
    recoverable: true,
  },

  setConnectionStatus: (status) => {
    const previous = get().connectionStatus;
    if (previous !== status) {
      get().resetMinutesRequestStatus();
      advanceStorageEpoch();
      get().resetStorageEpoch();
    }
    set((state) => {
      if (status === "connected") return { connectionStatus: status, startupPhase: "settled" };
      // Health reports and mutation acknowledgements are per-connection. Once
      // this socket drops, the renderer cannot honestly keep waiting for a
      // reply that may have been broadcast while no observer was attached.
      // The sidecar itself serializes Start behind any worker still publishing,
      // so clearing this UI lease cannot overlap capture with a real mutation.
      const lostKnowledgeReply = state.knowledgePendingMutations > 0;
      return {
        connectionStatus: status,
        captureReady: false,
        sidecarReady: false,
        health: null,
        knowledgePendingMutations: 0,
        knowledgeBusy: false,
        // These digests are leases held in the sidecar process. A reconnect
        // may be a new process with no matching lease, so never re-enable a
        // destructive confirmation from the previous transport epoch.
        retentionPreview: null,
        storageCompactionPreview: null,
        purge: null,
        ...(lostKnowledgeReply ? {
          knowledgeNotice: null,
          knowledgeError: "Connection changed — reopen Settings",
        } : {}),
      };
    });
  },
  setViewedSessionId: (sessionId) => set({ viewedSessionId: sessionId }),
  setStopPendingSessionId: (sessionId) => set({ stopPendingSessionId: sessionId }),
  setPolledHealth: (polled) =>
    set((s) => {
      const servicesAvailable =
        s.servicesAvailable || polled.sidecar !== null || polled.ollama !== null;
      const startupSawSidecar = s.startupSawSidecar || polled.sidecar === true;
      const startupPhase =
        s.startupPhase === "starting"
        && ((s.startupSawSidecar && polled.sidecar === false)
          || Date.now() - s.startupBeganAt > STARTUP_TIMEOUT_MS)
          ? "settled"
          : s.startupPhase;
      // The 4 s recording-time fallback poll is deliberately more frequent
      // than the old 10 s health refresh. Do not turn an unchanged native
      // result into a store write/root-HUD render every interval.
      if (s.polledHealth.sidecar === polled.sidecar
          && s.polledHealth.ollama === polled.ollama
          && s.servicesAvailable === servicesAvailable
          && s.startupPhase === startupPhase
          && s.startupSawSidecar === startupSawSidecar) {
        return s;
      }
      return { polledHealth: polled, servicesAvailable, startupPhase, startupSawSidecar };
    }),
});
