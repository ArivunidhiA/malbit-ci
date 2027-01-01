import { memo, useMemo } from "react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import { readerLineOrder, rowLanguages } from "../lib/transcript";
import { CAPTION_PRIMARY, CAPTION_SECONDARY } from "../lib/captionSize";
import { uiText } from "../lib/uiLanguage";
import type { TranscriptChunk, UiLanguage } from "../types";

// Notch captions are a fixed four-line box. Text wraps normally and is anchored
// to the bottom, so the newest words are always visible; older text is clipped
// off the top edge under a soft fade. Nothing is ever cut short with an
// ellipsis. A sentence and its translation stay together (translation dimmer).
// Keep CAPTIONS_PANEL_HEIGHT (useWindowGeometry.ts) in step with this height.
const MAX_PAIRS = 8;
// Any mix of four wrapped lines must fit the 4.25rem content area.
const LINE = "select-text break-words leading-[1.0625rem]";
const LINE_1 = `${LINE} ${CAPTION_PRIMARY}`;
const FIRST_LINE = `${LINE_1} text-white`;
const SECOND_LINE = `${LINE} ${CAPTION_SECONDARY} text-white/65`;
const PAIR = "shrink-0";

const Caption = memo(function Caption({ chunk, language }: { chunk: TranscriptChunk; language: UiLanguage }) {
  const languages = rowLanguages(chunk);
  const source = { key: "source", text: chunk.original, language: languages.source };
  const target = {
    key: "target",
    text: chunk.error ? uiText(language, "Translation unavailable", "번역을 사용할 수 없음") : chunk.translation,
    language: chunk.error ? language : languages.target,
  };
  const lines = readerLineOrder(chunk, language) === "target-first" && target.text?.trim()
    ? [target, source] : [source, target];
  return <div className={PAIR}>
    {lines.filter((line) => line.text?.trim()).map((line, index) => (
      <p key={line.key} lang={line.language}
        data-caption-line={line.key === "target"
          ? chunk.error ? "error" : chunk.pending || chunk.incompleteClause ? "draft" : "target"
          : line.key}
        className={index === 0 ? FIRST_LINE : SECOND_LINE}>
        {line.text}
      </p>
    ))}
  </div>;
});

/** Content viewport for the compact recording shell. */
export function CaptionStrip() {
  const { chunks, sessionId, recording, hypothesis, hypothesisLang, language } = useAppStore(useShallow((state) => ({
    chunks: state.chunks, sessionId: state.activeSessionId, recording: state.isRecording,
    hypothesis: state.hypothesis, hypothesisLang: state.hypothesisLang, language: state.settings.uiLanguage,
  })));
  const live = hypothesis.trim();
  const rows = useMemo(
    () => chunks.filter((chunk) => chunk.sessionId === sessionId).slice(-MAX_PAIRS),
    [chunks, sessionId, live],
  );
  const captions = useMemo(() => rows.map((chunk) => <Caption key={chunk.id} chunk={chunk} language={language} />), [rows, language]);
  if (!recording || !sessionId) return null;
  return <div role="log" aria-live="polite" aria-relevant="additions"
    aria-label={uiText(language, "Live captions", "실시간 자막")}
    className="no-drag h-[4.75rem] min-h-0 w-full px-3 py-1">
    <div className="caption-fade flex h-full flex-col justify-end overflow-hidden">
      {captions}
      {live && <div className={PAIR}>
        <p role="status" aria-live="off" lang={hypothesisLang || undefined} className={`${LINE_1} text-white/65`}>
          {hypothesis}
        </p>
      </div>}
    </div>
  </div>;
}
