import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import {
  audioFlowNow, readLastAudioUpdate, subscribeAudioFlow, type AudioLevelChannel,
} from "../lib/audioLevel";

const AUDIO_FLOW_GRACE_MS = 4_000;
const AUDIO_FLOW_STALE_MS = 2_000;

export interface InterruptedChannels { mic: boolean; system: boolean }
const NONE: InterruptedChannels = { mic: false, system: false };

/**
 * Which required capture channel has stopped delivering audio.
 *
 * `isRecording` means the sidecar accepted the session; it does not prove PCM
 * is still arriving (a native helper once stayed alive after CoreAudio stopped
 * its engine). Numeric level messages are emitted from real frames even when
 * their energy is exactly zero, so their freshness is the truthful signal. A
 * quiet room is not a failure and is not reported.
 */
export function useInterruptedChannels(): InterruptedChannels {
  const { isRecording, activeSessionId, mode, meetingCaptureMode } = useAppStore(useShallow((s) => ({
    isRecording: s.isRecording,
    activeSessionId: s.activeSessionId,
    mode: s.settings.mode,
    meetingCaptureMode: s.meetingCaptureMode,
  })));
  const [interrupted, setInterrupted] = useState<InterruptedChannels>(NONE);

  useEffect(() => {
    if (!isRecording) {
      setInterrupted(NONE);
      return;
    }
    const startedAt = audioFlowNow();
    // Each entry is a required channel; alternatives inside an entry are the
    // native sidecar label and browser-development's legacy `mixed` label.
    // Meeting dual has TWO entries, so a fresh system stream cannot hide a
    // dead microphone (or vice versa).
    const required: Array<{ channel: "mic" | "system"; alternatives: AudioLevelChannel[] }> =
      mode === "meeting" && meetingCaptureMode === "dual"
        ? [
          { channel: "mic", alternatives: ["mic"] },
          { channel: "system", alternatives: ["system"] },
        ]
        : mode === "online"
          || (mode === "meeting" && meetingCaptureMode === "system-only")
          ? [{ channel: "system", alternatives: ["system", "mixed"] }]
          : mode === "meeting" && meetingCaptureMode === "fallback"
            ? [{ channel: "system", alternatives: ["mixed", "system"] }]
            : [{ channel: "mic", alternatives: ["mic", "mixed"] }];
    const evaluate = () => {
      const now = audioFlowNow();
      const next = { mic: false, system: false };
      for (const { channel, alternatives } of required) {
        const last = Math.max(...alternatives.map((candidate) => readLastAudioUpdate(candidate)));
        next[channel] = last < startedAt
          ? now - startedAt >= AUDIO_FLOW_GRACE_MS
          : now - last > AUDIO_FLOW_STALE_MS;
      }
      setInterrupted((current) => (current.mic === next.mic && current.system === next.system ? current : next));
    };
    evaluate();
    const unsubscribe = subscribeAudioFlow(evaluate);
    const interval = window.setInterval(evaluate, 500);
    return () => {
      unsubscribe();
      window.clearInterval(interval);
    };
  }, [isRecording, activeSessionId, meetingCaptureMode, mode]);

  return interrupted;
}
