// Pure health-state derivation for the STT / MT / Ollama indicators.
//
// Inputs come from two sources with different freshness guarantees:
//   1. The sidecar's `health` WebSocket broadcast (authoritative while the
//      socket is connected; meaningless once it drops).
//   2. A low-frequency poll of the Rust shell's `sidecar_status` /
//      `ollama_status` commands (fallback that still works when the WS is
//      down, and `null` when the commands aren't available at all).
//
// Everything unknown renders neutrally — this module never throws and never
// invents certainty it doesn't have.

import type { ConnectionStatus, SidecarHealth } from "../types";
import {
  keyedUiMessage,
  type UiMessageKey,
} from "./uiLanguage";

export type HealthLevel = "ok" | "warn" | "error" | "unknown";

export interface ComponentHealth {
  level: HealthLevel;
  labelKey: UiMessageKey;
  label: string;
}

export interface HealthView {
  stt: ComponentHealth;
  mt: ComponentHealth;
  ollama: ComponentHealth;
  /** Short free-text detail from the sidecar (only while connected). */
  detail: string;
  /** Worst component level, for summary badges. */
  overall: HealthLevel;
}

export interface HealthInputs {
  connectionStatus: ConnectionStatus;
  sidecarReady: boolean;
  /** Last `health` message from the sidecar, or null if none arrived. */
  wsHealth: SidecarHealth | null;
  /** Polled process states; null = unknown (command unavailable). */
  polledSidecar: boolean | null;
  polledOllama: boolean | null;
}

const SEVERITY: Record<HealthLevel, number> = {
  ok: 0,
  unknown: 1,
  warn: 2,
  error: 3,
};

function worst(...levels: HealthLevel[]): HealthLevel {
  return levels.reduce((a, b) => (SEVERITY[b] > SEVERITY[a] ? b : a), "ok");
}

function component(level: HealthLevel, labelKey: UiMessageKey): ComponentHealth {
  const message = keyedUiMessage(labelKey);
  return { level, labelKey: message.key, label: message.english };
}

function ollamaFromPoll(polled: boolean | null): ComponentHealth {
  if (polled === true) return component("ok", "health.running");
  if (polled === false) return component("error", "health.notRunning");
  return component("unknown", "health.unknown");
}

export function deriveHealthView(inputs: HealthInputs): HealthView {
  const { connectionStatus, sidecarReady, wsHealth, polledSidecar, polledOllama } = inputs;
  const connected = connectionStatus === "connected";

  let stt: ComponentHealth;
  let mt: ComponentHealth;
  let ollama: ComponentHealth;

  if (!connected) {
    // The WS is down, so any previous `health` message is stale. Fall back to
    // the process poll for what we can still know.
    if (polledSidecar === false) {
      stt = component("error", "health.engineNotRunning");
    } else if (polledSidecar === true) {
      stt = component("warn", "health.engineStarting");
    } else {
      stt =
        connectionStatus === "connecting"
          ? component("warn", "health.connecting")
          : component("error", "health.disconnected");
    }
    mt = component("unknown", "health.unknown");
    ollama = ollamaFromPoll(polledOllama);
  } else {
    const c = wsHealth?.components ?? {};

    stt =
      c.stt === "ready"
        ? component("ok", "health.ready")
        : c.stt === "loading"
          ? component("warn", "health.loading")
          : c.stt === "error"
            ? component("error", "health.error")
            : c.stt !== undefined
              ? component("unknown", "health.unknown")
            : sidecarReady
              ? component("ok", "health.ready")
              : component("warn", "health.loading");

    // MT runs through Ollama, so absent an explicit report the Ollama poll is
    // the best available proxy.
    mt =
      c.mt === "ready"
        ? component("ok", "health.ready")
        : c.mt === "warming"
          ? component("warn", "health.loading")
          : c.mt === "degraded"
            ? component("warn", "health.degraded")
            : c.mt === "down"
              ? component("error", "health.down")
              : polledOllama === true
                ? component("ok", "health.ready")
                : polledOllama === false
                  ? component("error", "health.down")
                  : component("unknown", "health.unknown");

    ollama =
      c.ollama === "up"
        ? component("ok", "health.running")
        : c.ollama === "down"
          ? component("error", "health.notRunning")
          : ollamaFromPoll(polledOllama);
  }

  return {
    stt,
    mt,
    ollama,
    detail: connected ? (wsHealth?.detail ?? "") : "",
    overall: worst(stt.level, mt.level, ollama.level),
  };
}

// ---------------------------------------------------------------------------
// First-run onboarding checklist
// ---------------------------------------------------------------------------

export { buildChecklist, checklistAllOk } from "./checklist";
export type { ChecklistState, ChecklistItem, ChecklistInputs } from "./checklist";
