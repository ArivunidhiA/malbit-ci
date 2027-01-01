import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { PanelTransition } from "./PanelTransition";
// 2026-07-27 (owner request): the "Import N existing sessions" block was
// removed from this dialog. It fired on every open for anyone with sessions in
// the pre-Application-Support location (69, in the owner's case) even though
// those originals are never deleted and stay readable where they are, so it
// was a recurring prompt for a one-off migration nobody had chosen to do. The
// `legacy_migration_status` / `legacy_import_start` Tauri commands are
// untouched and still work — only this dialog's automatic nag is gone.
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import {
  modelInstallCancel,
  modelInstallPause,
  modelInstallResume,
  modelInstallStart,
  openRecordingsDir,
  restartSidecar,
  runtimeStatus,
  type RuntimeStatus,
} from "../lib/services";
import { uiText } from "../lib/uiLanguage";

type ChecklistComponent = typeof import("./OnboardingChecklistView").OnboardingChecklistView;
let loadedChecklist: ChecklistComponent | undefined;

export const ONBOARDED_KEY = "malbit.hud.onboarded";
// A cold local start currently spends roughly 15-20 seconds loading Whisper
// and warming the private translation model on the owner's Mac.  Ten seconds
// therefore classified the healthy, expected boot path as a failure and put a
// modal "Not connected" checklist in front of the Record button.  Keep normal
// startup in the HUD; diagnostics are for a service that is actually stuck.
export const NOT_READY_GRACE_MS = 45_000;


/**
 * Not-ready setup checklist. It opens only when the engine stays unavailable
 * beyond a full cold-start allowance. Re-openable from Settings → Setup.
 */
export function OnboardingChecklist() {
  // 2026-08-06 audit (L-4): selector form, not a bare `useAppStore()` — see
  // the note in stores/appStore.ts for why that matters here.
  const {
    isCollapsed,
    meetingInProgress,
    showOnboarding,
    sidecarError,
    sidecarErrorCode,
    setShowOnboarding,
    connectionStatus,
    sidecarReady,
    micError,
    health,
    polledHealth,
    servicesAvailable,
    language,
  } = useAppStore(
    useShallow((s) => ({
      isCollapsed: s.isCollapsed, showOnboarding: s.showOnboarding, sidecarError: s.sidecarError,
      meetingInProgress: s.isRecording || s.capturePending || s.stopPendingSessionId !== null || s.wrapUp !== null,
      sidecarErrorCode: s.sidecarErrorCode, setShowOnboarding: s.setShowOnboarding, connectionStatus: s.connectionStatus,
      sidecarReady: s.sidecarReady, micError: s.micError, health: s.health,
      polledHealth: s.polledHealth, servicesAvailable: s.servicesAvailable,
      language: s.settings.uiLanguage,
    }))
  );
  // Once dismissed, don't auto-reopen this session (manual reopen still works).
  const dismissedThisSession = useRef(false);
  useLayoutEffect(() => {
    if (meetingInProgress && showOnboarding) setShowOnboarding(false);
  }, [meetingInProgress, showOnboarding, setShowOnboarding]);
  // Distinguish a diagnostic we raised from one the user explicitly opened in
  // Settings. The former should get out of the way as soon as recovery is
  // proven; the latter must stay open until the user closes it.
  const autoOpened = useRef(false);
  const [restarting, setRestarting] = useState(false);
  const restartPending = useRef(false);
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [modelAction, setModelAction] = useState<"installing" | "paused" | null>(null);
  const modelCommandPending = useRef(false);
  const runtimeGeneration = useRef(0);
  const runtimeRequest = useRef(0);
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const [ChecklistView, setChecklistView] = useState<ChecklistComponent | undefined>(() => loadedChecklist);
  const [viewFailed, setViewFailed] = useState(false);
  const [viewAttempt, setViewAttempt] = useState(0);
  useEffect(() => {
    if (!showOnboarding || isCollapsed || ChecklistView) return;
    let active = true;
    import("./OnboardingChecklistView").then((module) => {
      loadedChecklist = module.OnboardingChecklistView;
      if (active) setChecklistView(() => module.OnboardingChecklistView);
    }).catch(() => { if (active) setViewFailed(true); });
    return () => { active = false; };
  }, [showOnboarding, isCollapsed, ChecklistView, viewAttempt]);

  const refreshRuntime = useCallback(async (generation = runtimeGeneration.current) => {
    const request = ++runtimeRequest.current;
    const next = await runtimeStatus();
    // A response belongs only to the dialog generation and request that
    // started it. This prevents a slow pre-close/older poll from overwriting a
    // newer reopen or action refresh.
    if (generation !== runtimeGeneration.current || request !== runtimeRequest.current) {
      return null;
    }
    setRuntime(next);
    setModelAction(
      next?.model_paused ? "paused" : next?.model_installing ? "installing" : null,
    );
    return next;
  }, []);
  useEffect(() => {
    const generation = ++runtimeGeneration.current;
    if (!showOnboarding) return;
    let inFlight = false;
    const poll = async () => {
      // Intervals must not pile up if a status call takes longer than 3s.
      if (inFlight) return;
      inFlight = true;
      try {
        await refreshRuntime(generation);
      } finally {
        inFlight = false;
      }
    };
    void poll();
    const timer = setInterval(() => void poll(), 3000);
    return () => {
      clearInterval(timer);
      if (runtimeGeneration.current === generation) {
        runtimeGeneration.current += 1;
      }
    };
  }, [showOnboarding, refreshRuntime]);

  const ready = connectionStatus === "connected" && sidecarReady;

  // A fresh install must explain storage before the first meeting. This is a
  // deliberate first-run disclosure, not a failure diagnostic, so it stays
  // open even when the engine becomes ready and is acknowledged only by the
  // user's Close/All set action.
  useEffect(() => {
    try {
      if (localStorage.getItem(ONBOARDED_KEY) !== "1") {
        autoOpened.current = false;
        setShowOnboarding(true);
      }
    } catch {
      // A renderer without persistent storage still needs a usable HUD. The
      // disclosure will be shown again on its next start.
      setShowOnboarding(true);
    }
  }, [setShowOnboarding]);

  // A self-diagnostic that recovered has finished its job. Do not leave the
  // user trapped behind a now-obsolete modal (the exact state in the owner's
  // screenshot). A checklist opened manually remains visible for inspection.
  useEffect(() => {
    if (!ready || !showOnboarding || !autoOpened.current) return;
    autoOpened.current = false;
    try {
      localStorage.setItem(ONBOARDED_KEY, "1");
    } catch {
      /* ignore */
    }
    setShowOnboarding(false);
  }, [ready, showOnboarding, setShowOnboarding]);

  // Self-diagnosis: if the engine can't get ready within 45s, surface the
  // checklist even on onboarded installs (unless dismissed this session).
  // "Not ready since" is latched in a ref rather than re-derived per render,
  // so if this effect re-runs while still not-ready (e.g. a future dependency
  // change, or connectionStatus churning between "connecting"/"disconnected"
  // without ever reaching ready) the remaining wait is scheduled from the
  // ACTUAL not-ready start, not a fresh 10s window each time. Reaching ready
  // clears the latch — a genuine connect is a real success, so a later drop
  // starts its own new grace period, as intended.
  const notReadySince = useRef<number | null>(null);
  useEffect(() => {
    if (ready) {
      notReadySince.current = null;
      return;
    }
    if (notReadySince.current === null) notReadySince.current = Date.now();
    if (meetingInProgress) {
      if (showOnboarding && autoOpened.current) {
        autoOpened.current = false;
        setShowOnboarding(false);
      }
      return;
    }
    if (showOnboarding || dismissedThisSession.current) return;

    const elapsed = Date.now() - notReadySince.current;
    const remaining = NOT_READY_GRACE_MS - elapsed;
    const timer = setTimeout(
      () => {
        const s = useAppStore.getState();
        const stillNotReady = !(s.connectionStatus === "connected" && s.sidecarReady);
        if (stillNotReady && !s.speechNotIncluded && !dismissedThisSession.current
          && !s.isRecording && !s.capturePending && s.stopPendingSessionId === null && s.wrapUp === null) {
          autoOpened.current = true;
          setShowOnboarding(true);
        }
      },
      Math.max(0, remaining)
    );
    return () => clearTimeout(timer);
  }, [ready, meetingInProgress, showOnboarding, setShowOnboarding]);



  const dismiss = () => {
    // Loading/error shells have not presented the disclosure for acknowledgement.
    if (!ChecklistView) return;
    dismissedThisSession.current = true;
    // Dismissal ends this automatic-opening generation. Otherwise recovery
    // while closed leaves the ref latched, and a later manual Settings open is
    // immediately mistaken for the old diagnostic and auto-closed.
    autoOpened.current = false;
    try {
      localStorage.setItem(ONBOARDED_KEY, "1");
    } catch {
      /* ignore */
    }
    setShowOnboarding(false);
  };

  const handleRestart = async () => {
    if (restartPending.current) return;
    restartPending.current = true;
    setRestarting(true);
    try {
      await restartSidecar();
    } finally {
      restartPending.current = false;
      setRestarting(false);
    }
  };

  const installModels = async (resume = false) => {
    // React state is not a same-turn mutex. Two physical clicks can run this
    // handler before `modelAction="installing"` disables the control, issuing
    // competing native starts/resumes. Own the command synchronously here.
    if (modelCommandPending.current) return;
    modelCommandPending.current = true;
    setModelAction("installing");
    try {
      if (resume) await modelInstallResume(); else await modelInstallStart();
      await refreshRuntime();
    } finally {
      modelCommandPending.current = false;
    }
  };

  const pauseModels = async () => {
    if (await modelInstallPause()) {
      setModelAction("paused");
    }
  };

  const cancelModels = async () => {
    if (!await modelInstallCancel()) return;
    setModelAction(null);
    await refreshRuntime();
  };

  // Reuses the same command Settings uses; the first-run disclosure should let
  // the user SEE the folder, not just read a path they have to retype.
  const handleOpenRecordings = async () => {
    await openRecordingsDir();
  };

  return (
    <PanelTransition initial={false} durationMs={meetingInProgress ? 0 : undefined}>
      {showOnboarding && !isCollapsed && !meetingInProgress && (
        <div
          className="no-drag mx-3 mt-2 flex min-h-0 justify-center"
        >
          <section
            role="region"
            aria-labelledby="onboarding-heading"
            className="hud-scroll relative w-full overflow-y-auto overscroll-contain rounded-lg border border-white/12 bg-white/[0.04] px-3 py-2"
          >
            <details open>
              <summary className="cursor-pointer pr-8 text-xs text-white/70">
                <h2 id="onboarding-heading" className="inline font-medium text-white/85">
                  {t("Setup checklist", "설정 확인 목록")}
                </h2>
              </summary>
            {ChecklistView ? <ChecklistView
              language={language} runtime={runtime} modelAction={modelAction}
              connectionStatus={connectionStatus} sidecarReady={sidecarReady} health={health}
              polledHealth={polledHealth} micError={micError} sidecarError={sidecarError}
              sidecarErrorCode={sidecarErrorCode} servicesAvailable={servicesAvailable} restarting={restarting}
              dismiss={dismiss} handleRestart={handleRestart} handleOpenRecordings={handleOpenRecordings}
              installModels={installModels} pauseModels={pauseModels} cancelModels={cancelModels}
            /> : <div className="mt-3 text-xs text-white/70">
              <p role={viewFailed ? "alert" : "status"} aria-live="polite">
                {viewFailed ? t("Setup failed to load", "설정을 불러오지 못함")
                  : t("Loading setup checklist…", "설정 확인 목록 불러오는 중…")}
              </p>
              {viewFailed && <button type="button" className="glass-button mt-2 px-2 py-1"
                onClick={() => { setViewFailed(false); setViewAttempt((value) => value + 1); }}>
                {t("Retry setup checklist", "설정 확인 목록 다시 시도")}
              </button>}
            </div>}
            </details>
          </section>
        </div>
      )}
    </PanelTransition>
  );
}
