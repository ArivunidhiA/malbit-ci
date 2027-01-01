// Maps a getUserMedia / AudioContext / AudioWorklet failure, or a native
// capture helper's exit code, to one of the few notices Malbit shows
// (lib/notices.ts). Pure so it stays unit-testable, and so a worklet load
// failure is never blanket-labelled "microphone access denied".
import type { NoticeKey } from "./notices";

export function micErrorMessage(err: unknown): NoticeKey {
  const name =
    err && typeof err === "object" && "name" in err
      ? String((err as { name: unknown }).name)
      : "";
  return name === "NotAllowedError" || name === "SecurityError" ? "micPermission" : "recordingStopped";
}

/**
 * The native helpers (audiocap/*.swift) exit with "MALBIT_ERR <code>" codes.
 * mic_capture and system_audio_capture have independent code spaces; codes
 * 16-22 are shared (capture_protocol_v3.swift).
 */
export function nativeCaptureErrorMessage(kind: "mic" | "system", code: number): NoticeKey {
  if (code === 22) return "diskFull";
  if (kind === "mic" && (code === 5 || code === 40)) return "micPermission";
  if (kind === "system" && code === 4) return "screenAudioPermission";
  // The helper ended the whole meeting.
  if (code === 11 || code === 12) return "recordingStopped";
  return kind === "mic" ? "micStopped" : "screenAudioStopped";
}
