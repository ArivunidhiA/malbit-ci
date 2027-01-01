import { useEffect, useRef, useState } from "react";
import { useMeetingDetection, type MeetingDetectionController } from "../lib/meetingDetection";
import { MeetingDetectionPrompt } from "./MeetingDetectionControl";
import { loadWindowApi } from "../lib/nativeWindowApi";
import { restoreWindow } from "../lib/tauriWindow";
import { useAppStore } from "../stores/appStore";
import type { UiLanguage } from "../types";
import { uiText } from "../lib/uiLanguage";

export interface MeetingDetectionFeatureProps {
  language: UiLanguage;
  suppressed: boolean;
  hidden: boolean;
  promptTarget?: HTMLElement | null;
  browserSessionId?: string | null;
  onStartRecording: (fromBrowser: boolean) => void;
  onEndRecording?: () => void;
  onController: (controller: MeetingDetectionController) => void;
}

export function MeetingDetectionFeature({ onController, onEndRecording, browserSessionId, promptTarget, ...props }: MeetingDetectionFeatureProps) {
  const controller = useMeetingDetection();
  const { status, pending, statusKnown, canControl } = controller;
  const suppressedRevision = useRef(-1);
  const recording = useAppStore(state => state.isRecording);
  const capturePending = useAppStore(state => state.capturePending);
  const session = useAppStore(state => state.activeSessionId);
  const pendingStop = useAppStore(state => state.stopPendingSessionId);
  const [dismissedSessionId, setDismissedSessionId] = useState<string | null>(null);
  const [endHint, setEndHint] = useState(false);
  const shouldOfferEnd = Boolean(onEndRecording && browserSessionId && recording
    && session === browserSessionId && dismissedSessionId !== session && pendingStop === null
    && statusKnown && status.enabled && status.portal === "left");

  useEffect(() => {
    if (statusKnown && status.enabled && status.portal === "open") {
      setDismissedSessionId(null);
    }
  }, [statusKnown, status.enabled, status.portal]);

  useEffect(() => {
    if (!shouldOfferEnd) {
      setEndHint(false);
      return;
    }
    let cancelled = false;
    // A quick return to the portal cancels the hint before it interrupts.
    const timer = setTimeout(() => {
      setEndHint(true);
      void loadWindowApi().then(async ({ getCurrentWindow }) => {
        if (cancelled) return;
        useAppStore.getState().setCollapsed(false);
        await restoreWindow(getCurrentWindow());
        return getCurrentWindow().show();
      }).catch(() => {});
    }, 2000);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [shouldOfferEnd]);

  useEffect(() => {
    onController(controller);
  }, [status, pending, statusKnown, canControl, onController]);
  useEffect(() => {
    if (props.suppressed) {
      suppressedRevision.current = Math.max(suppressedRevision.current, status.revision);
      return;
    }
    if (capturePending || !canControl || !statusKnown || !status.enabled || !status.available || !status.prompt
      || status.revision <= suppressedRevision.current) return;
    let cancelled = false;
    void loadWindowApi().then(async ({ getCurrentWindow }) => {
      if (cancelled) return;
      useAppStore.getState().setCollapsed(false);
      await restoreWindow(getCurrentWindow());
      return getCurrentWindow().show();
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [canControl, statusKnown, status.enabled, status.available, status.prompt, status.generation, status.revision, props.suppressed, capturePending]);
  const t = (english: string, korean: string) => uiText(props.language, english, korean);
  return <>
    <MeetingDetectionPrompt {...props} capturePending={capturePending} promptTarget={promptTarget} controller={controller}
      onStartRecording={() => props.onStartRecording(status.portal === "open")} />
    {shouldOfferEnd && endHint && !props.hidden && (
      <section className="shrink-0 border-b border-white/10 px-3 py-2" aria-label={t("End notes reminder", "기록 종료 알림")}>
        <p className="text-xs text-white/80">{t("Meeting page closed. Still recording.", "회의 페이지가 닫혔습니다. 녹음 중입니다.")}</p>
        <div className="mt-1 flex gap-2">
          <button type="button" className="glass-button px-2 py-1 text-xs" onClick={() => {
            setDismissedSessionId(session);
            onEndRecording?.();
          }}>{t("End notes", "기록 종료")}</button>
          <button type="button" className="glass-button px-2 py-1 text-xs" onClick={() => setDismissedSessionId(session)}>
            {t("Keep recording", "녹음 계속")}
          </button>
        </div>
      </section>
    )}
  </>;
}
