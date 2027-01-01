import { useEffect, useRef, useState } from "react";
import { invokeMalbit } from "./tauriInvoke";
import { isTauri } from "./tauriWindow";
import { readSidecarConfig, writeSidecarConfig } from "./services";
import { defaultMalbitConfig, parseMalbitConfig } from "./malbitConfig";

const details = ["disabled", "unsupported", "starting", "observing", "suppressed", "unavailable", "helper_missing", "spawn_failed", "invalid_frame", "stale", "exited", "stopping"] as const;
export interface MeetingDetectionStatus {
  available: boolean;
  enabled: boolean;
  prompt: boolean;
  generation: number;
  portal?: "unknown" | "open" | "left";
  revision: number;
  detail: typeof details[number];
}
const unavailable: MeetingDetectionStatus = { available: false, enabled: false, prompt: false, generation: 0, revision: 0, detail: "unavailable" };
const reminderPreferenceKey = "malbit.meeting-reminders";

function detectionPreference(raw: string | null): { enabled: boolean; canonical: boolean } {
  if (raw !== null) {
    try {
      const value: unknown = JSON.parse(raw);
      if (value && typeof value === "object" && !Array.isArray(value)
        && typeof (value as Record<string, unknown>).auto_detect_meetings === "boolean") {
        return { enabled: parseMalbitConfig(raw).auto_detect_meetings, canonical: true };
      }
    } catch {
      // Older shells may expose a legacy or malformed document.
    }
  }
  const legacy = localStorage.getItem(reminderPreferenceKey);
  return { enabled: legacy === "on" || (legacy !== "off" && defaultMalbitConfig().auto_detect_meetings), canonical: false };
}

export function parseMeetingDetectionStatus(value: unknown): MeetingDetectionStatus | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const v = value as Record<string, unknown>;
  if (typeof v.available !== "boolean" || typeof v.enabled !== "boolean" || typeof v.prompt !== "boolean"
    || !Number.isSafeInteger(v.generation) || (v.generation as number) < 0
    || !Number.isSafeInteger(v.revision) || (v.revision as number) < 0
    || (v.portal !== undefined && v.portal !== "unknown" && v.portal !== "open" && v.portal !== "left")
    || !details.includes(v.detail as typeof details[number])) return null;
  return { available: v.available, enabled: v.enabled, prompt: v.prompt,
    generation: v.generation as number, revision: v.revision as number,
    ...(v.portal === undefined ? {} : { portal: v.portal }),
    detail: v.detail as MeetingDetectionStatus["detail"] };
}

// One instance belongs to HUD; settings and prompt consume this same authority.
export function useMeetingDetection() {
  const [status, setStatus] = useState(unavailable);
  const [pending, setPending] = useState(false);
  const [statusKnown, setStatusKnown] = useState(false);
  const current = useRef(status);
  const live = useRef(false);
  const commandPending = useRef(false);
  const preferenceChanged = useRef(false);
  const fail = (requestRevision: number) => {
    if (!live.current || current.current.revision > requestRevision) return;
    // A lost reply cannot prove the helper stopped (or never started).
    setStatusKnown(false);
  };
  const accept = (value: unknown, requestRevision = current.current.revision) => {
    if (!live.current) return;
    const revision = value && typeof value === "object" ? (value as Record<string, unknown>).revision : undefined;
    if (Number.isSafeInteger(revision) && (revision as number) < current.current.revision) return;
    const next = parseMeetingDetectionStatus(value);
    if (!next) { fail(requestRevision); return; }
    if (next.revision < current.current.revision) return;
    current.current = next;
    setStatus(next);
    setStatusKnown(true);
  };
  useEffect(() => {
    live.current = true;
    let cancelled = false;
    let unlisten: undefined | (() => void);
    if (isTauri()) void (async () => {
      try {
        const { listen } = await import("@tauri-apps/api/event");
        if (cancelled) return;
        const cleanup = await listen<unknown>("meeting-detection-state", (event) => {
          if (!cancelled) accept(event.payload);
        });
        if (cancelled) { cleanup(); return; }
        unlisten = cleanup;
        const requestRevision = current.current.revision;
        try {
          const [reply, raw] = await Promise.all([
            invokeMalbit<unknown>("meeting_detection_status").then((reply) => {
              if (!cancelled) accept(reply, requestRevision);
              return reply;
            }),
            readSidecarConfig().catch(() => null),
          ]);
          if (!cancelled) {
            const replyStatus = parseMeetingDetectionStatus(reply);
            if (!replyStatus || preferenceChanged.current) return;
            const preference = detectionPreference(raw);
            if (preference.canonical) localStorage.removeItem(reminderPreferenceKey);
            if ((preference.enabled && current.current.detail === "disabled")
              || (preference.canonical && !preference.enabled && current.current.enabled)) {
              await run("set_meeting_detection_enabled", { enabled: preference.enabled });
            } else if (!preference.canonical && current.current.enabled === preference.enabled
              && localStorage.getItem(reminderPreferenceKey) !== null) {
              const saved = await writeSidecarConfig(JSON.stringify({ auto_detect_meetings: preference.enabled })).catch(() => false);
              if (saved) localStorage.removeItem(reminderPreferenceKey);
            }
          }
        } catch { if (!cancelled) fail(requestRevision); }
      } catch { if (!cancelled) fail(current.current.revision); }
    })();
    return () => { cancelled = true; live.current = false; unlisten?.(); };
  }, []);

  const run = async (command: "set_meeting_detection_enabled" | "meeting_detection_action", args: Record<string, unknown>) => {
    if (!live.current || commandPending.current || !isTauri()) return;
    commandPending.current = true;
    if (command === "set_meeting_detection_enabled") preferenceChanged.current = true;
    setPending(true);
    const requestRevision = current.current.revision;
    try {
      const enabled = args.enabled === true;
      const saving = command === "set_meeting_detection_enabled"
        ? writeSidecarConfig(JSON.stringify({ auto_detect_meetings: enabled })).catch(() => false)
        : null;
      accept(await invokeMalbit<unknown>(command, args), requestRevision);
      if (saving) {
        const saved = await saving;
        try {
          if (saved) localStorage.removeItem(reminderPreferenceKey);
          else localStorage.setItem(reminderPreferenceKey, enabled ? "on" : "off");
        } catch { /* The native action remains available without WebView storage. */ }
      }
    }
    catch { fail(requestRevision); }
    finally { commandPending.current = false; if (live.current) setPending(false); }
  };
  return {
    status, pending, statusKnown, canControl: isTauri(),
    setEnabled: (enabled: boolean) => run("set_meeting_detection_enabled", { enabled }),
    act: (action: "dismiss" | "snooze") => run("meeting_detection_action", { action, generation: current.current.generation }),
  };
}
export type MeetingDetectionController = ReturnType<typeof useMeetingDetection>;
