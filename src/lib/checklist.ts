import type { ConnectionStatus } from "../types";
import type { HealthLevel } from "./health";
import { keyedUiMessage, type UiMessageKey } from "./uiLanguage";

export type ChecklistState = "ok" | "pending" | "fail";

export interface ChecklistItem {
  id: "sidecar" | "model" | "ollama" | "mic" | "computerAudio";
  labelKey: UiMessageKey;
  label: string;
  state: ChecklistState;
  hintKey: UiMessageKey | null;
  hint: string;
}

export interface ChecklistInputs {
  connectionStatus: ConnectionStatus;
  sidecarReady: boolean;
  ollamaLevel: HealthLevel;
  micError: string | null;
  microphonePermission?: string;
  systemAudioPermission?: string;
  /** A speech-model load error reported by the sidecar, if any. 2026-08-06
   *  audit (N-4): without this the model row could never enter `fail`, so a
   *  first-run user whose Whisper weights were never downloaded watched
   *  "Loading Whisper — the first launch can take a minute" forever. The
   *  checklist is the surface that is supposed to say what is wrong. */
  sttError?: string | null;
}

export function buildChecklist(inputs: ChecklistInputs): ChecklistItem[] {
  const { connectionStatus, sidecarReady, ollamaLevel, micError, microphonePermission, systemAudioPermission,
          sttError = null } = inputs;
  const connected = connectionStatus === "connected";

  const checklistItem = (
    id: ChecklistItem["id"],
    state: ChecklistState,
    labelKey: UiMessageKey,
    hintKey: UiMessageKey | null,
  ): ChecklistItem => ({
    id,
    state,
    labelKey,
    label: keyedUiMessage(labelKey).english,
    hintKey,
    hint: hintKey ? keyedUiMessage(hintKey).english : "",
  });

  const sidecar = checklistItem(
    "sidecar",
    connected ? "ok" : connectionStatus === "connecting" ? "pending" : "fail",
    connected
      ? "checklist.sidecar.connected"
      : connectionStatus === "connecting"
        ? "checklist.sidecar.connecting"
        : "checklist.sidecar.notConnected",
    connected ? null : "checklist.hint.restart",
  );
  const modelState: ChecklistState = sttError
      ? "fail"
      : connected && sidecarReady
        ? "ok"
        : "pending";
  const model = checklistItem(
    "model",
    modelState,
    sttError
      ? "checklist.model.unavailable"
      : connected && sidecarReady
        ? "checklist.model.ready"
        : "checklist.model.waiting",
    sttError
      ? "checklist.hint.modelLoad"
      : connected && !sidecarReady
        ? "checklist.hint.firstLoad"
        : !connected
          ? "checklist.hint.waitingEngine"
          : null,
  );

  const ollama = checklistItem(
    "ollama",
    ollamaLevel === "ok" ? "ok" : ollamaLevel === "error" ? "fail" : "pending",
    ollamaLevel === "ok"
      ? "checklist.summary.ready"
      : ollamaLevel === "error"
        ? "checklist.summary.notRunning"
        : "checklist.summary.checking",
    ollamaLevel === "error"
        ? "checklist.hint.reinstall"
        : ollamaLevel !== "ok"
          ? "checklist.hint.checking"
          : null,
  );

  const needsMicAccess = micError === "micPermission"
    || microphonePermission === "denied" || microphonePermission === "not_determined";
  const micGranted = microphonePermission === "granted";
  const mic = checklistItem(
    "mic",
    needsMicAccess ? "fail" : micGranted ? "ok" : "pending",
    needsMicAccess ? "checklist.mic.needsAccess"
      : micGranted ? "checklist.mic.available" : "checklist.mic.unverified",
    needsMicAccess ? "checklist.hint.microphone" : null,
  );

  const computerAudioGranted = systemAudioPermission === "granted";
  const computerAudioNeedsAccess = systemAudioPermission === "not_granted";
  const computerAudio = checklistItem(
    "computerAudio",
    computerAudioNeedsAccess ? "fail" : computerAudioGranted ? "ok" : "pending",
    computerAudioNeedsAccess ? "checklist.computerAudio.needsAccess"
      : computerAudioGranted ? "checklist.computerAudio.available" : "checklist.computerAudio.unverified",
    computerAudioNeedsAccess ? "checklist.hint.computerAudio" : null,
  );
  return [sidecar, model, ollama, mic, computerAudio];
}

export function checklistAllOk(items: ChecklistItem[]): boolean {
  return items.every((i) => i.state === "ok");
}
