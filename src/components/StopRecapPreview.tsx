import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import { anyOverlayOpen } from "../stores/slices/uiSlice";
import { ROLLING_SUMMARY_SECTIONS } from "../stores/slices/eomSlice";
import { uiText } from "../lib/uiLanguage";

/** Saved live notes while Stop preserves the final audio and transcript. */
export function StopRecapPreview() {
  const { pending, lifecycle, notes, recording, capturing, overlay, language } = useAppStore(useShallow((s) => ({
    pending: s.stopPendingSessionId, lifecycle: s.sessionLifecycle, notes: s.rollingSummary,
    recording: s.isRecording, capturing: s.capturePending, overlay: anyOverlayOpen(s),
    language: s.settings.uiLanguage,
  })));
  if (!pending || lifecycle.sessionId !== pending || lifecycle.state !== "quiescing"
    || notes?.sessionId !== pending || recording || capturing || overlay) return null;
  const points = ROLLING_SUMMARY_SECTIONS.flatMap((key) => notes.sections[key]);
  if (points.length === 0) return null;
  const t = (en: string, ko: string) => uiText(language, en, ko);
  return (
    <section aria-label={t("Saved draft notes", "저장된 초안 메모")}
      className="shrink-0 border-b border-white/10 px-3 py-2">
      <p className="type-label text-xs text-white/70">{t("Saved draft notes", "저장된 초안 메모")}</p>
      <p className="mb-1 text-xs text-white/60">
        {t("Still saving the recording. The final transcript may change.", "녹음을 저장하고 있습니다. 최종 대화록은 달라질 수 있습니다.")}
      </p>
      <ul className="hud-scroll max-h-32 select-text list-disc overflow-y-auto pl-4 text-xs text-white/85">
        {points.map((point, index) => <li key={`${index}:${point.text}`}>
          {point.owner ? `${point.owner}: ` : ""}{point.text}
          {point.due ? t(` (due ${point.due})`, ` (기한 ${point.due})`) : ""}
          {point.needsReview ? t(" (needs review)", " (검토 필요)") : ""}
        </li>)}
      </ul>
    </section>
  );
}
