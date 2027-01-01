import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import type { NoticeKey } from "../../lib/notices";

export interface CaptureSlice {
  isRecording: boolean;
  /** END_OF_MEETING_UX §4.3: wall-clock epoch ms when isRecording last
   * flipped true, for the wrap-up header's duration line (openedAt -
   * startedAt). null while not recording. */
  recordingStartedAt: number | null;
  // 2026-08-06 audit (L-4): `audioLevel` / `setAudioLevel` used to live here.
  // The meter level arrives ~4x/sec for as long as capture is up — a quarter
  // of the store traffic while someone is speaking, and all of it in the
  // silences between utterances — and as a store field every one of those was
  // a write that re-rendered every whole-store subscriber. It is now a plain
  // published value in lib/audioLevel.ts, read by the waveform's rAF loop and
  // watched by MeetingAudioBanner, neither of which ever needed a React render
  // to do its job. Nothing else in the app read it.
  /** The capture problem to show, if any (see lib/notices.ts). */
  micError: NoticeKey | null;
  /** A required native capture helper exited and Rust is actively trying to
   * restore it. Kept separate from micError because this is a live,
   * self-healing data-loss window, not yet a terminal failure. */
  captureRecovering: { mic: boolean; system: boolean };
  /**
   * Meeting-upgrade-plan U1: which capture path Meeting mode is actually
   * using this session. "dual" = simultaneous mic + system-audio-capture
   * (the new default — no BlackHole/Multi-Output routing needed). "mic-only"
   * or "system-only" names the surviving channel after one helper fails.
   * "fallback" is the retained legacy single-loopback-device state. null =
   * not in a meeting-mode session. Drives the audio/status guidance copy.
   */
  meetingCaptureMode: "dual" | "fallback" | "mic-only" | "system-only" | null;
  /**
   * 2026-08-08 audit (F-25): a Record press that has been accepted but whose
   * capture is not yet live.
   *
   * Starting a meeting is not instant — it spawns one or two native helper
   * processes, and for a meeting's system channel ScreenCaptureKit permission
   * and display enumeration can take a real moment. `isRecording` deliberately
   * does not flip until the sidecar has ACCEPTED every channel the declared
   * plan requires (see HUD.startNativeCapture's note), so between the click
   * and that broadcast the button used to sit there saying "Record", enabled,
   * inviting a second press that starts a second session.
   *
   * This is that window, named. The button shows "Starting capture…" and is
   * disabled for its duration, and HUD.handleStartRecording refuses to run
   * while it is true — so the double-press cannot be issued from the UI at
   * all, whatever the Rust side does with one.
   */
  capturePending: boolean;
  /**
   * A Record press made before the engine could take it (still starting, or
   * recovering interrupted meetings). It is remembered, not dropped: the HUD
   * starts the recording the moment capture is admitted, and the button shows
   * "Starting…" until then. Clicking the button again cancels it.
   */
  startIntent: { browserReminder: boolean; requestedAt: number } | null;

  setRecording: (recording: boolean) => void;
  /** Open/close the "starting capture" window. Idempotent. */
  setCapturePending: (pending: boolean) => void;
  setStartIntent: (intent: { browserReminder: boolean; requestedAt: number } | null) => void;
  setMicError: (error: NoticeKey | null) => void;
  setCaptureRecovering: (kind: "mic" | "system", recovering: boolean) => void;
  setMeetingCaptureMode: (
    mode: "dual" | "fallback" | "mic-only" | "system-only" | null
  ) => void;
}

export const createCaptureSlice: StateCreator<AppState, [], [], CaptureSlice> = (set, get) => ({
  isRecording: false,
  recordingStartedAt: null,
  micError: null,
  captureRecovering: { mic: false, system: false },
  meetingCaptureMode: null,
  capturePending: false,
  startIntent: null,

  setRecording: (recording) =>
    set({
      isRecording: recording,
      recordingStartedAt: recording ? Date.now() : null,
      // Whichever way capture resolved, the startup window is over: either it
      // is live, or it is not going to be.
      capturePending: false,
      captureRecovering: { mic: false, system: false },
    }),
  setCapturePending: (pending) => set({ capturePending: pending }),
  setStartIntent: (intent) => set({ startIntent: intent }),
  setMicError: (error) => set({ micError: error }),
  setCaptureRecovering: (kind, recovering) =>
    set((state) => ({
      captureRecovering: { ...state.captureRecovering, [kind]: recovering },
    })),
  setMeetingCaptureMode: (mode) => set({ meetingCaptureMode: mode }),
});
