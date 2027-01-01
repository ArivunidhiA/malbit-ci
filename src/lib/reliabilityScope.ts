import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import type { ReliabilityIncident, ReliabilityIncidents } from "../stores/slices/uiSlice";

/**
 * An alert belongs to the meeting it describes. Session-bound incidents are
 * visible only while that meeting is the one in front (live, or just stopped);
 * a new recording never inherits the previous recording's alert. Storage is a
 * property of the disk, not of a meeting, so it stays until storage recovers.
 */
export function scopeIncidents(
  incidents: ReliabilityIncidents,
  scopeSessionId: string | null,
): ReliabilityIncidents {
  const own = (incident: ReliabilityIncident | null): ReliabilityIncident | null =>
    incident && scopeSessionId !== null && incident.sessionId === scopeSessionId ? incident : null;
  return {
    engineRestarted: own(incidents.engineRestarted),
    captureRecovery: own(incidents.captureRecovery),
  };
}

/** Drop session-bound incidents that belong to any other meeting. */
export function pruneForeignIncidents(
  incidents: ReliabilityIncidents,
  sessionId: string | null,
): ReliabilityIncidents {
  const scoped = scopeIncidents(incidents, sessionId);
  const unchanged = scoped.engineRestarted === incidents.engineRestarted
    && scoped.captureRecovery === incidents.captureRecovery;
  return unchanged ? incidents : scoped;
}

/** The session whose alerts are on screen: the live one, else the one just stopped. */
export function reliabilityScopeId(state: {
  activeSessionId: string | null;
  isRecording: boolean;
  capturePending: boolean;
  sessionLifecycle: { sessionId: string | null };
}): string | null {
  // Between pressing Start and the new meeting's id arriving, nothing from the
  // last meeting may be shown.
  if (state.isRecording || state.capturePending) return state.activeSessionId;
  return state.activeSessionId ?? state.sessionLifecycle.sessionId;
}

/** The incidents that belong to the meeting on screen (stable per field). */
export function useScopedIncidents(): ReliabilityIncidents {
  return useAppStore(useShallow((state) => scopeIncidents(
    state.reliabilityIncidents,
    reliabilityScopeId(state),
  )));
}
