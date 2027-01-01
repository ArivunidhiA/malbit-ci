import { useState } from "react";
import { AudioLines, CircleAlert, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import { useScopedIncidents } from "../lib/reliabilityScope";
import { deriveNotice, noticeText, type ActiveNotice } from "../lib/notices";
import { restartSidecar } from "../lib/services";
import { useInterruptedChannels } from "../hooks/useInterruptedChannels";
import { useDiskLow } from "../hooks/useDiskLow";
import { useMicChanged } from "../hooks/useMicChanged";
import { uiText } from "../lib/uiLanguage";
import { PanelTransition } from "./PanelTransition";

export interface StopFailure {
  sessionId: string | null;
  retrying: boolean;
  retry: () => void;
}

/** The one notice to show now (lib/notices.ts), derived from live state. */
export function useActiveNotice(stopFailed: boolean): ActiveNotice | null {
  const incidents = useScopedIncidents();
  const state = useAppStore(useShallow((s) => ({
    micError: s.micError,
    sidecarError: s.sidecarError,
    sidecarErrorCode: s.sidecarErrorCode,
    connectionStatus: s.connectionStatus,
    startingUp: s.startupPhase === "starting",
    isRecording: s.isRecording,
    capturePending: s.capturePending,
    meetingCaptureMode: s.meetingCaptureMode,
  })));
  const interrupted = useInterruptedChannels();
  const speechNotIncluded = useAppStore((s) => s.speechNotIncluded);
  const diskLow = useDiskLow();
  const micChanged = useMicChanged();
  return deriveNotice({ ...state, stopFailed, incidents, interrupted, speechNotIncluded, diskLow, micChanged });
}

/**
 * The single notice line in the HUD's reserved bottom row.
 */
export function NoticeLine({ stopFailure }: { stopFailure?: StopFailure }) {
  const notice = useActiveNotice(Boolean(stopFailure));
  const language = useAppStore((s) => s.settings.uiLanguage);
  const micOnlyRecording = useAppStore((s) => s.isRecording && s.meetingCaptureMode === "mic-only");
  const collapsed = useAppStore((s) => s.isCollapsed);
  const setMicError = useAppStore((s) => s.setMicError);
  // A different meeting is recording now: Retry must not stop that one.
  const foreignStop = useAppStore((s) => Boolean(stopFailure && s.activeSessionId !== null
    && s.activeSessionId !== stopFailure.sessionId));
  const [restarting, setRestarting] = useState(false);
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const screenUnavailable = notice?.key === "screenAudioPermission"
    || (micOnlyRecording && notice?.key === "screenAudioStopped");

  return (
    <PanelTransition motion="rise" durationMs={180}>
      {notice && (
        <div
          role="alert"
          key={notice.key}
          className="pointer-events-auto flex min-w-0 flex-1 items-center justify-between gap-2 border-t border-white/10 py-1 text-xs text-white/85"
        >
          {screenUnavailable && micOnlyRecording && !collapsed && (
            <span className="flex shrink-0 items-center gap-1.5 text-white/65">
              <AudioLines size={15} aria-hidden />
              {t("Microphone", "마이크")}
            </span>
          )}
          <span className={screenUnavailable
            ? "ml-auto flex min-w-0 items-center gap-1.5 text-accent-warn"
            : "min-w-0 break-words"}>
            {screenUnavailable && <CircleAlert size={14} className="shrink-0" aria-hidden />}
            <span>{noticeText(screenUnavailable ? "screenAudioPermission" : notice.key, language)}</span>
          </span>
          {notice.action === "stop-again" && stopFailure && (
            <button type="button" className="glass-button px-2 py-0.5 text-[11px] disabled:opacity-50"
              disabled={stopFailure.retrying || foreignStop} onClick={stopFailure.retry}>
              {t("Retry", "다시 시도")}
            </button>
          )}
          {notice.action === "restart" && (
            <button type="button" className="glass-button px-2 py-0.5 text-[11px] disabled:opacity-50"
              disabled={restarting}
              onClick={async () => { setRestarting(true); await restartSidecar(); setRestarting(false); }}>
              {t("Restart", "다시 시작")}
            </button>
          )}
          {notice.action === "dismiss" && (
            <button type="button" className="icon-button shrink-0 text-white/65 hover:text-white"
              title={t("Dismiss", "닫기")} aria-label={t("Dismiss", "닫기")} onClick={() => setMicError(null)}>
              <X size={12} aria-hidden />
            </button>
          )}
        </div>
      )}
    </PanelTransition>
  );
}
