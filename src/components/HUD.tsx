import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Captions, EyeOff, Maximize2, Square } from "lucide-react";
import { PanelTransition } from "./PanelTransition";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import { anyOverlayOpen } from "../stores/slices/uiSlice";
import { useWebSocket } from "../hooks/useWebSocket";
import { useChatRequestTimeout } from "../hooks/useChatRequestTimeout";
import { useAudio } from "../hooks/useAudio";
import { useHotkeys } from "../hooks/useHotkeys";
import { useWindowGeometry } from "../hooks/useWindowGeometry";
import { useServiceHealth } from "../hooks/useServiceHealth";
import { useCaptureSupervision } from "../hooks/useCaptureSupervision";
import { Header } from "./Header";
import { TranscriptPanel } from "./TranscriptPanel";
import { StopRecapPreview } from "./StopRecapPreview";
import { CaptionStrip } from "./CaptionStrip";
import { installWindowDragGuard } from "../lib/windowDrag";
import { Footer } from "./Footer";
import { NotesPanel } from "./NotesPanel";
import { NoticeLine } from "./NoticeLine";
import { OnboardingChecklist } from "./OnboardingChecklist";
import {
  restoreWindow,
  setContentProtected, setClickThrough, isTauri,
  confirmCloseWindow, onCloseRequested,
} from "../lib/tauriWindow";
import { isFinishedMeetingBanner } from "../lib/commandOutbox";
import type { NoticeKey } from "../lib/notices";
import { applyOpacityVars } from "../lib/opacity";
import { capturePlanForDeclaredMode } from "../lib/captureMode";
import { loadCaptureDevices } from "../lib/captureDeviceApi";
import { uiText } from "../lib/uiLanguage";
import { invokeMalbit } from "../lib/tauriInvoke";
import { loadWindowApi } from "../lib/nativeWindowApi";
import { LazyPanelBoundary } from "./LazyPanelBoundary";
import { createMeetingDetectionBridge } from "../lib/meetingDetectionBridge";
import { DeferredMeetingDetection } from "./DeferredMeetingDetection";

const LazySettingsPanel = lazy(() => import("./SettingsPanel").then((module) => ({
  default: module.SettingsPanel,
})));
const LazyChatPanel = lazy(() => import("./ChatPanel").then((module) => ({
  default: module.ChatPanel,
})));
const LazySessionBrowser = lazy(() => import("./SessionBrowser").then((module) => ({
  default: module.SessionBrowser,
})));
const LazyTermPrompt = lazy(() => import("./TermPrompt").then((module) => ({
  default: module.TermPrompt,
})));
const LazyResizeHandles = lazy(() => import("./ResizeHandles").then((module) => ({
  default: module.ResizeHandles,
})));
const LazyWrapUpOverlay = lazy(() => import("./WrapUpOverlay").then((module) => ({
  default: module.WrapUpOverlay,
})));

// Shared by the "online" (system-audio) and native-mic Presentation/Meeting
// paths: all three hand audio capture off to a Rust-spawned native helper
// process instead of the browser, so starting/stopping them is just an IPC
// call with no MediaStream/AudioContext lifecycle to manage on this side.
// Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding): this resolving
// only proves the native helper PROCESS was spawned — not that its capture
// hardware is actually authorized/recording. Its own WebSocket hello/
// capture_start handshake with the sidecar (capture-protocol-v3; see
// audiocap/*.swift) still has to land, and for a meeting's system channel
// that can take a real moment (ScreenCaptureKit permission/enumeration).
// This function therefore does NOT set `isRecording` itself — the sidecar
// broadcasts the authoritative "status":"recording" (see
// _announce_recording_if_capture_accepted in sidecar/main.py) only once it
// has actually accepted every channel the declared capture plan requires,
// and appStore.handleSidecarMessage's "status" case is what flips
// `isRecording` on. Showing "Recording" any earlier would be exactly the bug
// this fix closes: a slow-but-real system helper losing the dual-session
// race while the UI already claimed success.
async function startNativeCapture(
  command: "start_system_audio" | "start_mic_capture",
  onError: (notice: NoticeKey) => void,
  errorNotice: NoticeKey,
  args?: Record<string, unknown>
): Promise<boolean> {
  try {
    await invokeMalbit(command, args);
  } catch (e) {
    console.error(`[hud] ${command} failed`, e);
    onError(errorNotice);
    return false;
  }
  return true;
}

// Meeting mode identifies its chosen input by the browser's opaque
// MediaDevices deviceId (see lib/audioDevices.ts), which has no relationship
// to a CoreAudio AudioDeviceID; the native helper matches by device NAME
// instead (mic_capture.swift's --device), so this bridges one to the other.
// Returns undefined (default input, same as Presentation mode) if no id was
// resolved or its label can't be found — logged, not silent, since losing a
// deliberately-picked BlackHole device is a real regression, just a rare one.
async function labelForDeviceId(
  deviceId: string | undefined,
  listAudioInputs: typeof import("../lib/audioDevices").listAudioInputs,
): Promise<string | undefined> {
  if (!deviceId) return undefined;
  const label = (await listAudioInputs()).find((d) => d.deviceId === deviceId)?.label;
  if (!label) {
    console.error("[hud] selected microphone label unavailable; using default input");
  }
  return label;
}

// B5 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): returns the invoke promise
// (resolving only after the native Stop command acknowledges) instead of firing
// it and forgetting. Two independent fire-and-forget IPC calls have no
// ordering guarantee — the meeting-mode fallback path used to call this then
// immediately call startNativeCapture for the same helper; if start won by
// the race it saw the old (not-yet-killed) child as still alive, no-op'd,
// and then the in-flight stop killed it a moment later — no capture at all
// while the UI still said "Recording". Every caller that needs the stop to
// have actually landed before doing anything else must now await this.
function stopNativeCapture(command: "stop_system_audio" | "stop_mic_capture"): Promise<void> {
  return invokeMalbit(command).then(() => undefined);
}

/**
 * Retire only the native helpers owned by one failed start attempt.
 *
 * The Rust command also schedules exact-directory cleanup for the UUID it was
 * given. Cleanup is deliberately evidence-aware: a zero-audio helper-spool or
 * a terminal zero-content sidecar session is removed, while any canonical
 * audio/transcript, unknown artifact, malformed metadata, or symlink is left
 * untouched. There is intentionally no broad-stop fallback: if exact IPC
 * fails, killing an unlabelled helper could terminate a newer retry.
 */
async function abortNativeCaptureStart(sessionId: string): Promise<void> {
  await invokeMalbit("abort_capture_start", { sessionId });
}

// 2026-08-06 audit (X-9): asking must never be quieter than doing.
//
// Cmd+Shift+R is registered system-wide and keeps firing while the HUD is
// HIDDEN — both the header's "–" and Cmd+Shift+H call window.hide(). Before
// the guard, one press stopped the meeting. With it, one press would draw a
// question into a window nobody can see, and the user walks away believing
// the meeting stopped while it is still recording. A question that cannot be
// seen is a stop silently lost, which is a worse failure than the one being
// fixed, so raising it brings the window back first.
/**
 * 2026-08-08 audit (F-25): how long a start may be "pending" before the UI
 * stops believing it. Generous — a cold ScreenCaptureKit permission prompt is
 * a real, slow, user-facing dialog — but finite, because a pending state that
 * never ends is a Record button that never comes back.
 */
const CAPTURE_START_TIMEOUT_MS = 30_000;
/** How long a remembered Record press (F20) waits for the engine to be ready. */
const START_INTENT_TIMEOUT_MS = 60_000;

async function revealWindow(): Promise<void> {
  if (!isTauri()) return;
  try {
    const { getCurrentWindow } = await loadWindowApi();
    const win = getCurrentWindow();
    await restoreWindow(win);
    if (!(await win.isVisible())) await win.show();
  } catch (e) {
    console.error("[hud] could not reveal the window to ask about stopping", e);
  }
}

export function HUD() {
  // 2026-08-06 audit (L-4): the root of the tree, so this one selector is
  // worth more than all the others combined — none of HUD's children are
  // memoized, so a HUD render is a render of every panel in the app whether it
  // is open or not.
  const {
    isCollapsed, settings, overlayOpen,
    connectionStatus, isRecording, capturePending,
    captureReady, knowledgeBusy, startIntent,
    showSettings, setShowSettings, showChat, setShowChat,
    showSessions, setShowSessions, wrapUp, detectionSuppressed, stopPendingSessionId,
  } = useAppStore(
    useShallow((s) => ({
      isCollapsed: s.isCollapsed,
      settings: s.settings,
      // 2026-08-08 (owner report): one derived boolean, computed from a total
      // map over every panel key, is what makes the three-layer treatment
      // impossible for a new popup to skip. See uiSlice.anyOverlayOpen.
      overlayOpen: anyOverlayOpen(s),
      // Low-frequency fields (unlike the transcript stream L-4 above keeps
      // this selector away from).
      connectionStatus: s.connectionStatus,
      isRecording: s.isRecording,
      capturePending: s.capturePending,
      captureReady: s.captureReady,
      knowledgeBusy: s.knowledgeBusy,
      startIntent: s.startIntent,
      showSettings: s.showSettings,
      setShowSettings: s.setShowSettings,
      showChat: s.showChat,
      setShowChat: s.setShowChat,
      showSessions: s.showSessions,
      setShowSessions: s.setShowSessions,
      wrapUp: s.wrapUp,
      stopPendingSessionId: s.stopPendingSessionId,
      detectionSuppressed: s.speechNotIncluded || s.isRecording || s.activeSessionId !== null
        || s.stopPendingSessionId !== null
        || ["starting", "recording", "quiescing"].includes(s.sessionLifecycle.state),
    }))
  );
  const { sendMessage, sendAudio, saveRecoveryTranscriptionOnSocket } = useWebSocket();
  useChatRequestTimeout(sendMessage);
  const [meetingDetection] = useState(createMeetingDetectionBridge);
  const [wrapUpReminderTarget, setWrapUpReminderTarget] = useState<HTMLDivElement | null>(null);
  const meetingType = settings.meetingType;
  const t = (english: string, korean: string) => uiText(settings.uiLanguage, english, korean);
  const { startRecording, stopRecording } = useAudio(sendAudio);
  // 2026-08-23 (always-on permissions): raise the one-time Microphone and
  // Screen & System Audio Recording prompts at startup instead of
  // mid-meeting. macOS shows each prompt at most once per determination —
  // when both are already granted (or already answered) the command is a
  // read-only no-op, so this can never nag on later launches.
  useEffect(() => {
    if (!isTauri()) return;
    void (async () => {
      try {
        await invokeMalbit("request_capture_permissions");
      } catch {
        /* Settings → Audio access remains the manual path. */
      }
    })();
  }, []);
  const [browserSessionId, setBrowserSessionId] = useState<string | null>(null);
  type PendingCaptureStart = {
    sessionId: string;
    browserReminder: boolean;
    aborted: boolean;
    abortPromise: Promise<void> | null;
  };
  const pendingCaptureStart = useRef<PendingCaptureStart | null>(null);
  useEffect(() => useAppStore.subscribe((state) => {
    const attempt = pendingCaptureStart.current;
    // Consume the exact acknowledgement even if React batches recording
    // and stopped into one render. A later Start must never abort this ID.
    if (attempt && !attempt.aborted && state.isRecording && state.activeSessionId === attempt.sessionId) {
      pendingCaptureStart.current = null;
      setBrowserSessionId(attempt.browserReminder ? attempt.sessionId : null);
    }
  }), []);
  const stopDispatchInFlight = useRef(false);
  const startRequest = useRef({ browserReminder: false, requestedAt: 0 });
  const failedStop = useRef<{ sessionId: string | null } | null>(null);
  const [stopFailure, setStopFailure] = useState<{ retrying: boolean } | null>(null);
  // Also fence the interval before an exact session id exists, while the
  // native window is acknowledging content protection.  The watchdog may
  // cancel that interval; a late acknowledgement must not launch helpers (or
  // collide with a newer retry) after capturePending has been retired.
  const captureStartGeneration = useRef(0);
  useEffect(() => () => {
    // Invalidate continuations only. Native retirement remains under the
    // existing exact-session custody path, never an unlabelled unmount Stop.
    captureStartGeneration.current += 1;
    if (pendingCaptureStart.current) pendingCaptureStart.current.aborted = true;
  }, []);
  // Cmd+Shift+R. Declared here rather than inside useHotkeys so the hook stays
  // free of app state; the hook holds it in a ref, so this closure being
  // re-created each render is fine.
  //
  // Registered SYSTEM-WIDE: one press stops a running meeting and brings the
  // window forward so the recap is visible.
  useHotkeys(() => {
    const store = useAppStore.getState();
    if (!store.isRecording) {
      void handleStartRecording();
      return;
    }
    void performStopRecording();
    void revealWindow();
  });
  // Collapse the native window as well as the React body. Without this, the
  // transparent remainder of the expanded always-on-top window continued to
  // intercept clicks across the user's desktop.
  useServiceHealth();

  // Notices live in the band below the panel (NoticeLine), which every window
  // height includes, so they never need the HUD to leave its compact form.
  const quietForNotch = !overlayOpen && !stopFailure && !stopPendingSessionId;
  const canShowCompactCaptions = isRecording && quietForNotch;
  // Notch is a saved preference, shown while recording; an alert or Stop
  // brings the full window back without forgetting the choice.
  const compactCaptionsRequested = settings.viewMode === "notch";
  const compactCaptions = compactCaptionsRequested && canShowCompactCaptions && !isCollapsed;
  const captionPill = compactCaptionsRequested && canShowCompactCaptions && isCollapsed;
  const fullscreen = settings.viewMode === "fullscreen" && !isCollapsed;
  // Not recording: the notch is a one-line strip (Record + the menu). Any
  // panel, alert or wrap-up opens the normal window and the strip returns after.
  const idleStrip = compactCaptionsRequested && !isRecording && quietForNotch && !isCollapsed;
  const [stripMenuOpen, setStripMenuOpen] = useState(false);
  useWindowGeometry(isCollapsed, compactCaptions, fullscreen, idleStrip ? (stripMenuOpen ? "menu" : "strip") : null, settings.fontSize);
  // Normal-app window: any quiet part of the HUD moves it (see windowDrag.ts).
  useEffect(() => installWindowDragGuard(), []);
  useEffect(() => {
    if (!fullscreen) return;
    const leave = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      if (document.querySelector('[role="dialog"],[role="menu"]')) return;
      useAppStore.getState().updateSettings({ viewMode: "window" });
    };
    document.addEventListener("keydown", leave);
    return () => document.removeEventListener("keydown", leave);
  }, [fullscreen]);
  // Drive the panel TINT alpha from the opacity slider. Only the ::after tint
  // layer reads --glass-alpha; the blurred ::before layer is static
  // (globals.css), and text stays fully opaque.
  // The slider path (store.updateSettings) tints the panel on every move and
  // commits (root vars + secondary ink) when the drag settles; this covers first
  // paint only, so it must not re-run per move. X-3: secondary ink brightens as
  // the panel dims, so the original-language line stays readable over a bright
  // slide deck.
  useEffect(() => {
    applyOpacityVars(useAppStore.getState().settings.opacity);
  }, []);

  // UI language is renderer-only. It can change during a meeting without
  // touching capture, the sidecar, or any stored transcript/source content.
  useEffect(() => {
    document.documentElement.lang = settings.uiLanguage === "ko" ? "ko" : "en";
  }, [settings.uiLanguage]);

  // Font size is one root scale (globals.css: html[data-font-size]); every
  // screen's rem-based text follows it, including dialogs and menus.
  useEffect(() => {
    document.documentElement.dataset.fontSize = settings.fontSize;
  }, [settings.fontSize]);

  // Protect before native helpers launch as well as after recording is
  // acknowledged. A migrated preference may say false, but the entire
  // capturePending→recording interval can already reveal confidential UI.
  useEffect(() => {
    setContentProtected(isRecording || capturePending || settings.contentProtected);
  }, [isRecording, capturePending, settings.contentProtected]);

  // Click-through is intentionally disabled. Enabling it made the entire window
  // ignore the cursor with no on-screen way to recover, so we force it off on
  // every launch — this also un-sticks any window left unclickable by an older
  // build that persisted clickThrough=true.
  useEffect(() => {
    setClickThrough(false);
  }, []);

  // F-20, native half. Rust emits `close-requested` (red traffic light, Cmd+W,
  // Quit) and then prevents the close, waiting for exactly one answer. A
  // meeting that is not recording has nothing to lose, so it is confirmed
  // immediately and the window closes as it always did; a live one raises the
  // same question the HUD's own X button raises, through the same store state,
  // so the two can never put competing dialogs on screen.
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    let cancelled = false;
    void onCloseRequested(({ generation, pressesUntilForce, observationError }) => {
      const store = useAppStore.getState();
      // The archive state could not be read: do not exit silently. One more
      // close press quits (the native side counts them).
      if (observationError) store.setMicError("closeAgain");
      if (!store.isRecording && !failedStop.current && !stopDispatchInFlight.current && store.stopPendingSessionId === null) {
        if (observationError) return;
        void confirmCloseWindow(generation);
        return;
      }
      store.requestCloseConfirm(true, pressesUntilForce, generation);
    }).then((off) => {
      if (cancelled) off();
      else unlisten = off;
    });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, []);

  // 2026-08-08 audit (F-25): the in-flight guard the Record button never had.
  //
  // `isRecording` is deliberately NOT set by this function — the sidecar owns
  // that, and only announces it once every declared channel is accepted (see
  // startNativeCapture's note). So between the click and that broadcast there
  // was no state at all saying a start was underway, and both entry points
  // (the footer button and the system-wide Cmd+Shift+R) would happily run this
  // again from the top: two `start` frames, two session ids, one helper
  // streaming into the wrong one.
  //
  // `capturePending` is that state. It gates re-entry here, disables the
  // button in the footer, and is cleared by the sidecar's own
  // `status:recording`/`status:stopped` — or by the watchdog below, so a
  // capture that never starts cannot leave Record permanently dead.
  /**
   * Tear down a start that never reached authoritative `status:recording`.
   *
   * A successful Tauri invoke means only that Rust spawned a helper process.
   * The process can still report a permission/device failure before its
   * channel is admitted by the sidecar. Both helpers and the exact minted
   * sidecar session must therefore be retired together. The promise stored on
   * the attempt makes a helper failure, the 30-second watchdog, and a rejected
   * spawn safe to race: only the first caller performs the teardown.
   */
  const abortPendingCapture = (notice?: NoticeKey): Promise<void> => {
    const store = useAppStore.getState();
    const attempt = pendingCaptureStart.current;
    if (!attempt && !store.capturePending) return Promise.resolve();
    if (attempt?.abortPromise) return attempt.abortPromise;

    captureStartGeneration.current += 1;
    // Before beginCapture creates an exact session identity, no helper or
    // sidecar session exists to retire.  Treating a protection-call timeout as
    // "identity lost" used to leave Record disabled forever, and a later
    // protection acknowledgement could still launch capture behind the UI.
    if (!attempt) {
      store.setCapturePending(false);
      if (notice) store.setMicError(notice);
      return Promise.resolve();
    }

    const sessionId = attempt.sessionId;
    attempt.aborted = true;
    const abortPromise = (async () => {
      let nativeAbortFailed = false;
      if (isTauri()) {
        if (sessionId) {
          try {
            await abortNativeCaptureStart(sessionId);
          } catch (e) {
            nativeAbortFailed = true;
            console.error("[hud] exact native capture-start abort failed", e);
            useAppStore.getState().setMicError("cannotStart");
          }
        }
        else {
          // No identity means there is no safe native target. Preserve state
          // and require a restart rather than guessing which helper to kill.
          nativeAbortFailed = true;
          useAppStore.getState().setMicError("cannotStart");
        }
      } else {
        stopRecording();
      }

      const latest = useAppStore.getState();
      latest.setMeetingCaptureMode(null);
      if (sessionId) sendMessage({ type: "stop", session_id: sessionId });
      latest.setRecording(false);
      // Keep Record locked if exact native retirement failed. A broad retry
      // could otherwise collide with a still-live helper from this attempt.
      latest.setCapturePending(nativeAbortFailed);
      if (notice) latest.setMicError(notice);
      if (!nativeAbortFailed && pendingCaptureStart.current === attempt) {
        pendingCaptureStart.current = null;
      }
    })();
    if (attempt) attempt.abortPromise = abortPromise;
    return abortPromise;
  };

  const handleStartRecording = async (browserReminder = false, requestedAt = Date.now()) => {
    // A connected sidecar can durably capture before STT/MT warm-up finishes.
    // `sidecarReady` remains the honest processing-health signal, not a gate
    // that discards the beginning of a meeting. The narrower captureReady
    // fence only covers interrupted-session reconciliation.
    const store = useAppStore.getState();
    if (store.speechNotIncluded) return;
    startRequest.current = { browserReminder, requestedAt };
    if (failedStop.current || stopDispatchInFlight.current || (store.stopPendingSessionId !== null && !isFinishedMeetingBanner(store.sidecarErrorCode))) {
      return;
    }
    if (store.connectionStatus !== "connected" || !store.captureReady) {
      // F20: the engine is still starting (or reconnecting / recovering
      // interrupted meetings). The press is remembered and the effect below
      // starts the recording the moment capture is admitted; the button shows
      // "Starting…" meanwhile and a second click cancels.
      if (!store.isRecording && !store.capturePending) store.setStartIntent({ browserReminder, requestedAt });
      return;
    }
    store.setStartIntent(null);
    if (store.isRecording || store.capturePending || store.knowledgeBusy) {
      return;
    }
    // Clear an error from a previous attempt at the start of the new attempt,
    // not when a helper merely reports that its process was spawned. A helper
    // may emit capture-failed before that spawn IPC resolves.
    store.setMicError(null);
    store.setCapturePending(true);
    const startGeneration = ++captureStartGeneration.current;
    // The renderer effect is defense in depth, not an ordering fence: React
    // may run it after native helpers have already launched. Confidential live
    // capture therefore waits for an acknowledged native protection call and
    // fails closed if the window API refuses it.
    const protectionEnabled = !isTauri() || await setContentProtected(true);
    const afterProtection = useAppStore.getState();
    if (
      startGeneration !== captureStartGeneration.current
      || !afterProtection.capturePending
      || afterProtection.isRecording
    ) {
      return;
    }
    if (!protectionEnabled) {
      const latest = useAppStore.getState();
      latest.setCapturePending(false);
      latest.setMicError("cannotStart");
      return;
    }
    let started = false;
    try {
      started = await beginCapture(browserReminder);
    } catch (error) {
      console.error("[hud] capture preparation failed", error);
      if (startGeneration === captureStartGeneration.current) {
        useAppStore.getState().setMicError("recordingStopped");
      }
    }
    // On success the pending window stays open until the sidecar confirms. A
    // failed/aborted attempt performs full helper + sidecar teardown rather
    // than merely re-enabling the button around a still-live minted session.
    if (!started && startGeneration === captureStartGeneration.current) await abortPendingCapture();
  };

  // If the sidecar never answers, the pending state must not become a
  // permanent disabled Record button — the failure mode this fix must not
  // trade for the one it removes.
  useEffect(() => {
    if (!capturePending) return;
    const timer = window.setTimeout(() => {
      const s = useAppStore.getState();
      if (s.capturePending && !s.isRecording) {
        void abortPendingCapture("recordingStopped");
      }
    }, CAPTURE_START_TIMEOUT_MS);
    return () => window.clearTimeout(timer);
  }, [capturePending]);

  // F20: fire a remembered Record press once capture is admitted.
  useEffect(() => {
    if (!startIntent) return;
    if (isRecording) { useAppStore.getState().setStartIntent(null); return; }
    if (capturePending || knowledgeBusy || !captureReady || connectionStatus !== "connected") return;
    useAppStore.getState().setStartIntent(null);
    void handleStartRecording(startIntent.browserReminder, startIntent.requestedAt);
  }, [startIntent, isRecording, capturePending, knowledgeBusy, captureReady, connectionStatus]);

  // The sidecar can answer a Start with "still recovering" (capture not yet
  // admitted). Retire that attempt now and keep the press remembered, instead
  // of leaving a spinner for the 30 s watchdog.
  useEffect(() => {
    if (!capturePending || isRecording || captureReady || connectionStatus !== "connected") return;
    const { browserReminder, requestedAt } = startRequest.current;
    void abortPendingCapture().then(() => {
      const s = useAppStore.getState();
      if (!s.capturePending && !s.isRecording) s.setStartIntent({ browserReminder, requestedAt });
    });
  }, [capturePending, isRecording, captureReady, connectionStatus]);

  // A remembered press that the engine never became ready for is reported, once.
  useEffect(() => {
    if (!startIntent) return;
    const timer = window.setTimeout(() => {
      const s = useAppStore.getState();
      if (s.startIntent !== startIntent) return;
      s.setStartIntent(null);
      s.setMicError("cannotStart");
    }, Math.max(0, startIntent.requestedAt + START_INTENT_TIMEOUT_MS - Date.now()));
    return () => window.clearTimeout(timer);
  }, [startIntent]);

  const beginCapture = async (browserReminder: boolean): Promise<boolean> => {
    const meetingTemplate = meetingType === "other" ? {} : { meeting_type: meetingType };
    const sessionId = crypto.randomUUID();
    const attempt: PendingCaptureStart = {
      sessionId,
      browserReminder,
      aborted: false,
      abortPromise: null,
    };
    pendingCaptureStart.current = attempt;
    const isCurrentAttempt = () =>
      pendingCaptureStart.current === attempt && !attempt.aborted;
    // A native default microphone needs no WebView device enumeration.
    // Resolve the opaque WebView ID only for a user-selected input.
    if (isTauri()) {
      let chosenDevice: string | undefined;
      if (settings.audioDeviceId) {
        try {
          const { listAudioInputs } = await loadCaptureDevices();
          if (!isCurrentAttempt()) return false;
          chosenDevice = await labelForDeviceId(settings.audioDeviceId, listAudioInputs);
        } catch {
          // A failed lookup uses the same fallback as an unavailable device.
        }
        if (!isCurrentAttempt()) return false;
      }

      const micOk = await startNativeCapture(
        "start_mic_capture",
        (notice) => {
          if (isCurrentAttempt()) useAppStore.getState().setMicError(notice);
        },
        "micPermission",
        { device: chosenDevice ?? null, sessionId }
      );
      if (!isCurrentAttempt()) return false;

      const systemOk = await startNativeCapture(
        "start_system_audio",
        () => {
          /* degradation is announced below, with honest channel state */
        },
        "screenAudioPermission",
        { sessionId }
      );
      if (!isCurrentAttempt()) return false;

      if (!micOk && !systemOk) {
        useAppStore.getState().setMicError("micPermission");
        return false;
      }

      // A lost Start is not replayable. Retire this attempt now instead of
      // keeping its helpers alive until the capture-start watchdog fires.
      if (sendMessage({
        type: "start", mode: micOk ? "meeting" : "online", session_id: sessionId,
        ...meetingTemplate,
      }) !== "sent") {
        useAppStore.getState().setMicError("cannotStart");
        return false;
      }

      if (micOk && systemOk) {
        useAppStore.getState().setMeetingCaptureMode("dual");
        return true;
      }

      if (micOk) {
        // The sidecar's dual-grace window drops the missing system channel
        // from the expected set, so a mic-only start under the dual
        // declaration is a supported, announced state — not a silent lie.
        useAppStore.getState().setMeetingCaptureMode("mic-only");
        useAppStore.getState().setMicError("screenAudioPermission");
        return true;
      }

      // System audio started but the microphone did not: declare the
      // system-only source set so the sidecar's expected channels match
      // what is actually arriving.
      useAppStore.getState().setMeetingCaptureMode("system-only");
      useAppStore.getState().setMicError("micPermission");
      return true;
    }

    // Browser-dev capture has no native system helper. Meeting may use the
    // configured loopback input; Presentation uses the chosen microphone (or
    // the default when nothing is chosen).
    const { resolveMeetingDeviceId } = await loadCaptureDevices();
    if (!isCurrentAttempt()) return false;
    const plan = capturePlanForDeclaredMode(settings.mode);
    const deviceId = plan.mode === "meeting"
      ? await resolveMeetingDeviceId(settings.audioDeviceId)
      : settings.audioDeviceId || undefined;
    // Acquire and prepare the mic FIRST, but publish Start immediately before
    // connecting the worklet graph. WebSocket ordering then proves the sidecar
    // sees the session command before the first PCM frame, while a denied mic
    // still cannot leave a ghost session behind.
    const ok = await startRecording(
      deviceId ? { deviceId } : undefined,
      () => {
        if (!isCurrentAttempt()) return false;
        return sendMessage({
          type: "start", mode: plan.mode, session_id: sessionId,
          ...meetingTemplate,
        }) === "sent";
      },
    );
    if (!ok) return false;
    if (!isCurrentAttempt()) return false;
    return true;
  };

  // Stop is one click (owner decision, 2026-12-13): the footer button and the
  // system-wide Cmd+Shift+R both go straight to the seal, with no question in
  // front. The wrap-up recap that follows is the confirmation. Closing the
  // window while recording keeps its own question (Header).
  const requestStopRecording = () => { void performStopRecording(); };

  const showCompactCaptions = () => {
    useAppStore.getState().updateSettings({ viewMode: "notch" });
    useAppStore.getState().setCollapsed(false);
  };

  const openMalbitWorkspace = () => {
    useAppStore.getState().updateSettings({ viewMode: "window" });
    useAppStore.getState().setCollapsed(false);
  };

  // The stop itself: every stop path (button, hotkey, close, dead capture
  // helper) lands here. Re-entry is guarded below, so a double-click seals once.
  const performStopRecording = async () => {
    const activeSessionId = useAppStore.getState().activeSessionId;
    if (failedStop.current && activeSessionId !== null && activeSessionId !== failedStop.current.sessionId) return false;
    if (stopDispatchInFlight.current) return false;
    // A queued/dispatched stop already owns this session. Repeated close
    // requests must not enqueue a second seal or retire its close guard.
    if (!failedStop.current && !useAppStore.getState().isRecording && useAppStore.getState().stopPendingSessionId !== null) return "pending" as const;
    stopDispatchInFlight.current = true;
    const sessionId = failedStop.current ? failedStop.current.sessionId : activeSessionId;
    try {
      if (failedStop.current) setStopFailure({ retrying: true });
    // END_OF_MEETING_UX §4.3: activeSessionId can already be nulled by the
    // time the matching session_state "sealed" broadcast is processed;
    // this capture survives that race so the wrap-up still opens.
      useAppStore.getState().setStopPendingSessionId(sessionId);
      stopRecording(); // quiesce browser capture before asking the sidecar to seal
    // Stop both native helpers without consulting launch outcomes. Each stop
    // is an idempotent no-op when that declared mode did not start the helper.
    // B5 fixup: awaited (async function; callers don't have to await it —
    // React event handlers and the capture-supervision callback both just
    // fire it). Both commands must settle; a rejected command is not proof
    // of stopped capture or native tail/process-tree retirement.
      if (isTauri()) {
        const replies = await Promise.allSettled([
          stopNativeCapture("stop_mic_capture"),
          stopNativeCapture("stop_system_audio"),
        ]);
        const activeOwner = useAppStore.getState().activeSessionId;
        if (replies.some((reply) => reply.status === "rejected")
          || (activeOwner !== null && activeOwner !== sessionId)) {
          failedStop.current = { sessionId };
          setStopFailure({ retrying: false });
          useAppStore.getState().setCollapsed(false);
          return false;
        }
        useAppStore.getState().setMeetingCaptureMode(null);
      }
      failedStop.current = null;
      setStopFailure(null);
    // END_OF_MEETING_UX §7: flush unsaved note text before the stop message
    // — the note append is an earlier WS message on the same ordered socket,
    // so it always lands before the seal it would otherwise race.
      if (useAppStore.getState().hasUnsavedNote()) {
        useAppStore.getState().flushNoteNow(sendMessage, true);
      }
    // Native commands acknowledged Stop. The sidecar still owns the durable
    // seal; this is not independent proof of native tail/process-tree custody.
      const outcome = sendMessage({ type: "stop", session_id: sessionId });
      if (outcome !== "sent" && outcome !== "held") {
        failedStop.current = { sessionId };
        setStopFailure({ retrying: false });
        useAppStore.getState().setCollapsed(false);
      }
      return outcome === "held" ? "pending" as const : outcome === "sent";
    } catch {
      failedStop.current = { sessionId };
      setStopFailure({ retrying: false });
      useAppStore.getState().setCollapsed(false);
      return false;
    } finally {
      stopDispatchInFlight.current = false;
    }
  };

  // Windows: a Stop that failed because its helpers exited is finished once the sidecar says it
  // sealed that meeting. Stopping again drops only exited helpers (a running one still fails and
  // keeps the banner) and gets the sealed ack. One try per meeting; never on a timeout.
  const lastSealedSessionId = useAppStore((s) => s.lastSealedSession?.sessionId);
  const finishedSealedStop = useRef<string | null>(null);
  useEffect(() => {
    const sessionId = failedStop.current?.sessionId;
    if (!/Windows/.test(navigator.userAgent) || !sessionId || sessionId !== lastSealedSessionId
      || !stopFailure || stopFailure.retrying || finishedSealedStop.current === sessionId) return;
    finishedSealedStop.current = sessionId;
    void performStopRecording();
  }, [lastSealedSessionId, stopFailure]);

  // U8 (meeting-upgrade-plan): a capture binary that crashed and exhausted its
  // restart budget must not leave the UI silently claiming "Recording" while
  // no audio flows. State has to stay honest; setMicError (already called by
  // the hook) surfaces why.
  //
  // 2026-08-06 audit (R-4): but "honest" is not the same as "stop everything".
  // This handler used to ignore the failing channel's `kind` and end the whole
  // session. ScreenCaptureKit (the system channel) is empirically the flakier
  // of the two binaries, and its death was taking the perfectly healthy MIC
  // recording of the room down with it — losing the half of the meeting we
  // could still capture, in exchange for nothing.
  //
  // So either channel in a dual Online Meeting degrades to the surviving
  // channel: system failure becomes mic-only and mic failure becomes
  // system-only. Conference Room remains mic-only by declaration, so its mic
  // failure still ends capture. In every case the UI names what was lost.
  //
  // 2026-08-06 audit (X-9): this path calls the UNGUARDED stop on purpose. It
  // is not a user decision, it is the automatic response to a capture helper
  // that is already dead — there is nothing left to record and nothing to ask
  // about. Putting a dialog in front of it would leave the UI claiming
  // "Recording" until someone happened to look at the HUD and answer, which is
  // exactly the dishonest state U8 exists to prevent.
  useCaptureSupervision(
    (sessionId) => {
      if (!sessionId) return false;
      const store = useAppStore.getState();
      if (store.capturePending && !store.isRecording) {
        return pendingCaptureStart.current?.sessionId === sessionId;
      }
      return store.isRecording && store.activeSessionId === sessionId;
    },
    (kind) => {
    const store = useAppStore.getState();
    if (store.capturePending && !store.isRecording) {
      void abortPendingCapture();
      return;
    }
    if (!store.isRecording) {
      return;
    }
    const declaredSources = capturePlanForDeclaredMode(store.settings.mode).sources;
    const sources = store.settings.mode === "meeting"
      && store.meetingCaptureMode === "mic-only"
      ? (["mic"] as const)
      : store.settings.mode === "meeting"
        && store.meetingCaptureMode === "system-only"
        ? (["system"] as const)
        : declaredSources;
    // A delayed event from a helper that was not part of this declared plan
    // belongs to an older attempt and must not mutate the live session.
    if (!sources.includes(kind)) return;
    if (kind === "system") {
      if (sources.includes("mic")) {
        store.setMeetingCaptureMode("mic-only");
        return;
      }
      // Online with Include my voice OFF is system-only. Once that helper is
      // terminal there is no source left, so keeping isRecording=true would be
      // a zero-audio meeting claim.
      void performStopRecording();
      store.setRecording(false);
      return;
    }
    if (sources.includes("system")) {
      store.setMeetingCaptureMode("system-only");
      return;
    }
    void performStopRecording();
    store.setRecording(false);
    },
  );

  return (
    <div className="relative flex h-screen w-screen flex-col overflow-hidden p-0">
      <div
        data-hud-panel
        // Whole-window drag: quiet backgrounds move the window; buttons,
        // inputs, scrollbars and transcript text opt out (windowDrag.ts).
        // Not in full screen, where there is nowhere to move it. A double
        // click must never maximize a HUD.
        data-tauri-drag-region={fullscreen ? undefined : "deep"}
        onMouseUp={(event) => { if (event.detail >= 2) event.stopPropagation(); }}
        className={compactCaptions || captionPill || idleStrip
          ? "relative flex min-h-0 w-full flex-1 flex-col overflow-hidden rounded-2xl bg-black/95"
          : "glass-panel malbit-hud-enter relative flex min-h-0 w-full flex-1 flex-col overflow-hidden"}
      >
        {!(compactCaptions || captionPill || idleStrip) && <div aria-hidden="true" className="glass-tint" />}
        {captionPill && (
          <section data-tauri-drag-region="deep" aria-label={t("Recording", "녹음 중")}
            className="flex min-h-0 flex-1 items-center justify-between gap-2 px-3 text-white/75">
            <button type="button" className="icon-button no-drag hover:text-white"
              title={t("Show captions", "자막 표시")}
              aria-label={t("Show captions", "자막 표시")}
              onClick={showCompactCaptions}>
              <Captions size={16} aria-hidden />
            </button>
            <span className="flex items-center gap-2 text-xs">
              <span aria-hidden className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent-ready" />
              {t("Recording", "녹음 중")}
            </span>
            <button type="button" className="icon-button no-drag hover:text-white"
              title={t("Open window", "창 열기")}
              aria-label={t("Open window", "창 열기")}
              onClick={openMalbitWorkspace}>
              <Maximize2 size={13} aria-hidden />
            </button>
          </section>
        )}
        {compactCaptions && (
          <section data-tauri-drag-region="deep" role="region" aria-label={t("Captions", "자막")}
            className="flex min-h-0 flex-1 items-center gap-2 px-3 py-1">
            <div data-tauri-drag-region="false" className="no-drag min-w-0 flex-1">
              <CaptionStrip />
            </div>
            <div data-tauri-drag-region="false" className="no-drag flex shrink-0 flex-col items-center gap-0.5 text-white/70">
              <button type="button" className="icon-button hover:text-white"
                title={t("Open window", "창 열기")}
                aria-label={t("Open window", "창 열기")}
                onClick={openMalbitWorkspace}>
                <Maximize2 size={13} aria-hidden />
              </button>
              <button type="button" className="icon-button hover:text-white"
                title={t("Hide captions", "자막 숨기기")}
                aria-label={t("Hide captions", "자막 숨기기")}
                onClick={() => useAppStore.getState().setCollapsed(true)}>
                <EyeOff size={14} aria-hidden />
              </button>
              <button type="button" className="icon-button bg-white/15 text-white hover:bg-white/25"
                title={t("Stop", "중지")}
                aria-label={t("Stop", "중지")}
                onClick={requestStopRecording}>
                <Square size={12} aria-hidden />
              </button>
            </div>
          </section>
        )}
        {!compactCaptions && !captionPill && <>
          <div className="relative shrink-0">
            <Header
              idleStrip={idleStrip}
              onMenuOpenChange={setStripMenuOpen}
              onSealAndClose={performStopRecording}
              stopIncomplete={Boolean(stopFailure) || stopDispatchInFlight.current || stopPendingSessionId !== null}
              liveControls={(isRecording || idleStrip) && !isCollapsed && (
                <Footer compact onStartRecording={() => void handleStartRecording()} onStopRecording={requestStopRecording} />
              )}
            />
          </div>
                  </>}
        <DeferredMeetingDetection demand={showSettings} onController={meetingDetection.set} language={settings.uiLanguage}
          suppressed={detectionSuppressed} hidden={isCollapsed || compactCaptions || idleStrip || overlayOpen}
          promptTarget={!isCollapsed && !compactCaptions && wrapUp ? wrapUpReminderTarget : null}
          browserSessionId={browserSessionId}
          onStartRecording={(fromBrowser) => void handleStartRecording(fromBrowser)}
          onEndRecording={requestStopRecording} />

        <div className={compactCaptions || idleStrip ? "hidden" : "flex min-h-0 flex-1 flex-col"}>
          <OnboardingChecklist />
          <PanelTransition initial={false}>
            {!isCollapsed && !compactCaptions && !idleStrip && (
              <div
                key="body"
                className="relative flex min-h-0 flex-1 flex-col overflow-hidden"
              >
                <div className="flex min-h-0 flex-1 flex-col">
                  <StopRecapPreview />
                  <TranscriptPanel sendCommand={sendMessage} />
                </div>
                <LazyPanelBoundary
                  active={showSettings}
                  label={t("Settings", "설정")}
                  errorText={t("Can’t open Settings", "설정을 열 수 없음")}
                  closeText={t("Close", "닫기")}
                  onDismiss={() => setShowSettings(false)}
                >
                  <LazySettingsPanel sendCommand={sendMessage} meetingDetection={meetingDetection} />
                </LazyPanelBoundary>
                <NotesPanel sendCommand={sendMessage} />
                <LazyPanelBoundary
                  active={showChat}
                  label={t("AI", "AI")}
                  errorText={t("Can’t open AI", "AI를 열 수 없음")}
                  closeText={t("Close", "닫기")}
                  onDismiss={() => setShowChat(false)}
                >
                  <LazyChatPanel sendCommand={sendMessage} />
                </LazyPanelBoundary>
                <LazyPanelBoundary
                  active={showSessions}
                  label={t("Meetings", "회의")}
                  errorText={t("Can’t open Meetings", "회의를 열 수 없음")}
                  closeText={t("Close", "닫기")}
                  onDismiss={() => setShowSessions(false)}
                >
                  <LazySessionBrowser sendCommand={sendMessage}
                    saveRecoveryTranscriptionOnSocket={saveRecoveryTranscriptionOnSocket} />
                </LazyPanelBoundary>
              </div>
            )}
          </PanelTransition>
        </div>

        {!isCollapsed && !isRecording && !idleStrip && (
          <Footer
            onStartRecording={() => void handleStartRecording()}
            onStopRecording={requestStopRecording}
          />
        )}

        <LazyPanelBoundary
          active={wrapUp !== null}
          label={t("Wrap-up", "마무리")}
          errorText={t("Can’t open wrap-up", "마무리를 열 수 없음")}
          closeText={t("Close", "닫기")}
          onDismiss={() => useAppStore.getState().dismissWrapUp()}
        >
          <LazyWrapUpOverlay sendCommand={sendMessage} reminderRef={setWrapUpReminderTarget} />
        </LazyPanelBoundary>
        <Suspense fallback={null}>
          <LazyTermPrompt />
          {!compactCaptions && !idleStrip && !fullscreen && <LazyResizeHandles />}
        </Suspense>
        <div data-hud-toasts className="pointer-events-none flex h-9 shrink-0 items-center px-3">
          <NoticeLine stopFailure={stopFailure ? { ...stopFailure, sessionId: failedStop.current?.sessionId ?? null, retry: () => void performStopRecording() } : undefined} />
        </div>
      </div>
    </div>
  );
}
