import { useRef } from "react";
import { createPortal } from "react-dom";
import type { MeetingDetectionController } from "../lib/meetingDetection";
import { uiText } from "../lib/uiLanguage";
import type { UiLanguage } from "../types";

type Props = { controller: MeetingDetectionController; language: UiLanguage };

export function MeetingDetectionControl({ controller, language }: Props) {
  const { status, pending, statusKnown, canControl, setEnabled } = controller;
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const stateText = !statusKnown
    ? t("Detection unknown", "감지 상태 불명")
    : status.detail === "disabled"
    ? null
    : !status.available ? t("Unavailable. Record manually.", "사용 불가·수동 녹음 가능.")
    : status.detail === "starting" ? t("Starting detection…", "감지 시작 중…")
    : status.detail === "observing" ? null
    : status.detail === "suppressed" ? t("Paused.", "일시 중지.")
    : t("Inactive. Record manually.", "감지 중지·수동 녹음 가능.");
  return (
    <section className="mt-4 border-t border-white/10 pt-3" aria-labelledby="meeting-detection-heading">
      <h3 id="meeting-detection-heading" className="type-label mb-2 text-white/65">{t("Meeting reminders", "회의 녹음 알림")}</h3>
      {!statusKnown ? <button type="button" disabled={pending || !canControl} onClick={() => void setEnabled(false)}
        className="glass-button px-2 py-1 text-xs disabled:opacity-50">{t("Turn off detection", "감지 끄기")}</button> : <label className="flex items-center gap-2 text-xs text-white/70">
        <input type="checkbox" className="shrink-0 accent-white" checked={status.enabled} disabled={pending || (!status.enabled && !status.available && status.detail !== "disabled")}
          onChange={(event) => void setEnabled(event.target.checked)} />
        {t("Prompt when a call is detected", "통화 감지 시 알림")}
      </label>}
      {stateText && <p className="mt-1 text-xs text-white/65" role="status" aria-live="off">{stateText}</p>}
    </section>
  );
}

export function MeetingDetectionPrompt({
  controller, language, suppressed, capturePending = false, hidden = false, promptTarget, onStartRecording,
}: Props & {
  suppressed: boolean;
  capturePending?: boolean;
  hidden?: boolean;
  promptTarget?: HTMLElement | null;
  onStartRecording: () => void;
}) {
  const { status, pending, act } = controller;
  const suppressedRevision = useRef(-1);
  if (suppressed) suppressedRevision.current = Math.max(suppressedRevision.current, status.revision);
  // A pending capture may still fail. Hide its prompt without consuming it.
  if ((hidden && !promptTarget) || suppressed || capturePending || !controller.statusKnown
    || status.revision <= suppressedRevision.current || !status.available || !status.enabled || !status.prompt) return null;
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const buttonClass = "rounded px-2 py-1 text-xs text-white/80 hover:bg-white/10 focus-visible:outline focus-visible:outline-white disabled:opacity-50";
  const prompt = (
    <section
      className={promptTarget ? "shrink-0 border-b border-white/10 pb-1" : "shrink-0 border-b border-white/10 px-3 py-2"}
      role="region"
      aria-labelledby="meeting-reminder-title"
    >
      <p id="meeting-reminder-title" className={promptTarget ? "sr-only" : "text-xs text-white/80"}>
        {t("Taking notes?", "회의를 기록할까요?")}
      </p>
      <div className={promptTarget ? "flex flex-wrap gap-2" : "mt-1 flex flex-wrap gap-2"}>
        <button type="button" data-malbit-e2e="start-notes" className={buttonClass} onClick={onStartRecording}>{t("Start notes", "기록 시작")}</button>
        <button type="button" className={buttonClass} disabled={pending} onClick={() => void act("dismiss")}>{t("Dismiss", "닫기")}</button>
      </div>
    </section>
  );
  return promptTarget ? createPortal(prompt, promptTarget) : prompt;
}
