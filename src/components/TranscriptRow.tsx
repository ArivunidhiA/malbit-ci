import { forwardRef, memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Copy, Pencil } from "lucide-react";
import { HANGUL_RE, lineScript, readerLineOrder, rowLanguages, splitByQuery } from "../lib/transcript";
import type { SendOutcome } from "../lib/commandOutbox";
import type { TranscriptChunk, UiLanguage } from "../types";
import { uiText } from "../lib/uiLanguage";
import { prefersReducedMotion } from "../lib/motion";
import type { CitationAudioRange } from "../lib/services";
import { AudioCitationChip } from "./AudioCitationChip";
import { DeferredCorrectionCard } from "./DeferredCorrectionCard";

export type SendCommand = (
  data: Record<string, unknown>,
) => SendOutcome | void;

/** How long the "corrected on second thought" glyph stays up (V23). */
const REVISED_GLYPH_MS = 2500;

/** 2026-07-26 (audit UI-04): compact index glyph for the speaker chip — "S3"
 * for the tracker's default "Speaker 3" labels, initials for a real fused
 * name, nothing for the mic channel ("Room" is already visually distinct via
 * full white/black inversion). Shape + glyph + gray now redundantly encode
 * identity so two speakers never rely on gray-vs-gray alone. */
function speakerGlyph(label: string): string {
  const m = /^Speaker (\d+)$/.exec(label);
  if (m) return `S${m[1]}`;
  if (label === "You" || label === "Room") return "";
  return label
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0]?.toUpperCase() ?? "")
    .join("");
}

export function speakerLabel(label: string, language: UiLanguage): string {
  if (language !== "ko") return label;
  if (label === "You") return "나";
  if (label === "Room") return "회의실";
  const numbered = /^Speaker (\d+)$/.exec(label);
  return numbered ? `발표자 ${numbered[1]}` : label;
}

function hasSeparateLatinSentence(text: string): boolean {
  if (!HANGUL_RE.test(text) && !/\p{Script=Han}/u.test(text)) return false;
  // A separate Latin-script sentence can be English, Spanish, or another
  // language. Embedded part numbers and glossary abbreviations do not count.
  return text.split(/(?<=[.!?。！？])\s+|\n+/u).some((sentence) =>
    !HANGUL_RE.test(sentence) && !/\p{Script=Han}/u.test(sentence)
    && lineScript(sentence) === "en"
    && (sentence.match(/\p{Script=Latin}{2,}/gu)?.length ?? 0) >= 4
  );
}

const AUDIO_ID_RE = /^[A-Za-z0-9_-]{1,128}$/;

/** The id the session's utterances.jsonl stores this line under. `chunk.id` is
 *  `<session>::u<uid>` (a React key), which is not a valid clip name. */
const utteranceIdOf = (chunk: TranscriptChunk) => `utt_${chunk.uid}`;

/** The line's own audio span, or null when it has no usable one. Same
 *  validity rules as the summary citations (StructuredSummary). */
function audioRangeOf(chunk: TranscriptChunk): CitationAudioRange | null {
  const { audio_start: start, audio_end: end, channel } = chunk;
  if (chunk.draft || !AUDIO_ID_RE.test(utteranceIdOf(chunk))) return null;
  if (channel !== "mic" && channel !== "system") return null;
  if (typeof start !== "number" || !Number.isFinite(start) || start < 0) return null;
  if (typeof end !== "number" || !Number.isFinite(end) || end <= start) return null;
  return { channel, startSeconds: start, endSeconds: end };
}

/** Text with case-insensitive query matches wrapped in a subtle <mark>. */
function Highlighted({ text, query }: { text: string; query: string }) {
  if (!query.trim()) return <>{text}</>;
  return (
    <>
      {splitByQuery(text, query).map((seg, i) =>
        seg.hit ? (
          <mark key={i} className="rounded-[2px] bg-white/25 px-0.5 text-white">
            {seg.text}
          </mark>
        ) : (
          <span key={i}>{seg.text}</span>
        )
      )}
    </>
  );
}


export interface TranscriptRowProps {
  chunk: TranscriptChunk;
  /** Active search query, for the <mark> highlighting. */
  query: string;
  /** Tailwind size class for the translation (the room's payload). */
  primarySize: string;
  /** Tailwind size class for the original-language line. */
  secondarySize: string;
  showSourceText?: boolean;
  /** F3: this utterance is a candidate open item. Passed as a boolean rather
   *  than the uid list so a list that changed elsewhere cannot re-render every
   *  row that is not in it. */
  actionItem: boolean;
  /** Absent in read-only contexts; its presence is what offers "Fix this line". */
  sendCommand?: SendCommand;
  /** This row's correction card is the one that is open. */
  fixing: boolean;
  onToggleFix: (chunkId: string) => void;
  onCopy: (chunk: TranscriptChunk) => void;
  onCloseFix: () => void;
  uiLanguage?: UiLanguage;
  /** The session whose sealed audio this row's span points into. Without it
   *  the row offers no playback. */
  audioSessionId?: string;
  /** This row is the one line currently playing (only one at a time). */
  audioActive?: boolean;
  onToggleAudio?: (chunkId: string) => void;
  /** First paint of a line that arrived while the reader was watching: a 150 ms
   *  fade and 4 px rise. Never set for lines already on screen, for a draft
   *  that was promoted in place, or for rows scrolled back into view. */
  enter?: boolean;
}

/**
 * 2026-08-06 audit (L-4): one transcript line, extracted from TranscriptPanel
 * so it can be memoized.
 *
 * The panel renders up to 500 of these (HISTORY_CAP), and it re-renders on
 * every confirmed/translation/draft message — 15-30 times a second while
 * someone is speaking. The store replaces only the chunks it touches, so an
 * identity comparison on `chunk` is both correct and sufficient: a revised
 * line gets a fresh object and re-renders, an untouched line does not.
 *
 * Every other prop is a primitive or a stable callback for exactly that
 * reason — a fresh closure per render would silently defeat the memo and turn
 * this back into what it replaced, with no visible symptom.
 *
 * A forwarded ref keeps the row available for native layout measurement.
 */
export const TranscriptRowBody = forwardRef<HTMLDivElement, TranscriptRowProps>(
  function TranscriptRowBody({
  chunk, query, primarySize, secondarySize, actionItem,
  sendCommand, fixing, onToggleFix, onCopy, onCloseFix, uiLanguage = "en", showSourceText = true,
  audioSessionId, audioActive = false, onToggleAudio, enter = false,
}, ref) {
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  // V23's "corrected on second thought" glyph used to be `Date.now() -
  // chunk.revisedAt < 2500` evaluated during render, which only expired
  // because something ELSE re-rendered the panel a moment later. A memoized
  // row gets no such accident, so the glyph now retires itself on a timer —
  // which is also the behaviour the comment always claimed (a transient
  // glyph), rather than "until the next utterance arrives".
  const revisedAt = chunk.rev ? chunk.revisedAt : undefined;
  const [showRevised, setShowRevised] = useState(false);
  useEffect(() => {
    if (revisedAt == null) {
      setShowRevised(false);
      return;
    }
    const remaining = revisedAt + REVISED_GLYPH_MS - Date.now();
    if (remaining <= 0) {
      setShowRevised(false);
      return;
    }
    setShowRevised(true);
    const timer = setTimeout(() => setShowRevised(false), remaining);
    return () => clearTimeout(timer);
  }, [revisedAt]);

  // WP-H1 (2026-08-19): which line renders first/primary for THIS reader
  // (settings.uiLanguage), and the honest per-line script tags (WP-H2) that
  // ride along on both lines. Computed once per render and bound to consts
  // below so the translation element is built once, preserving its DOM node
  // while the caption is revised.
  const order = readerLineOrder(chunk, uiLanguage);
  const sourceMixed = chunk.mixed === true || hasSeparateLatinSentence(chunk.original);
  const { target } = rowLanguages(chunk);
  const audioRange = audioSessionId && onToggleAudio ? audioRangeOf(chunk) : null;

  const hideSource = !showSourceText && !chunk.draft && !chunk.error && Boolean(chunk.translation?.trim());
  const sourceIsPrimary = order === "source-first";
  const targetIsPrimary = hideSource || order === "target-first";
  const translationRef = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => {
    const caption = translationRef.current;
    if (chunk.pending && caption) caption.scrollTop = caption.scrollHeight;
  }, [chunk.pending, chunk.translation, targetIsPrimary, primarySize, secondarySize]);

  // The original-language line. lang= (UI-02) lets Korean and English
  // share a line without either inheriting the other's font metrics, and
  // lets VoiceOver read each in the right voice; undefined when the
  // pipeline hasn't decided (WP-H2) simply omits the attribute. select-text
  // (2026-08-06): meetings produce part numbers and torque specs
  // mid-sentence — the user wants THAT number, not the whole line.
  const sourceLine = (
    <p
      data-caption-track="source"
      data-caption-line={chunk.draft ? "draft" : "source"}
      lang={sourceMixed ? undefined : chunk.language}
      className={`${sourceIsPrimary ? primarySize : secondarySize} select-text leading-[1.5] break-words ${
        sourceIsPrimary ? "text-white font-medium" : "text-hud-secondary"
      }`}
    >
      <Highlighted text={chunk.original} query={query} />
    </p>
  );

  // The translation line, in its four possible states. Built exactly once
  // here and placed by position below (never duplicated per `order`
  // branch), preserving one caption surface as its text is revised.
  const translationLine = chunk.draft ? (
    // V22: draft translation — dimmed, "~" prefix instead of a flag, so
    // the room reads it as provisional until the real line lands.
    <p
      data-caption-track="target"
      data-caption-line="draft"
      lang={target}
      className={`${order === "target-first" ? primarySize : secondarySize} select-text text-white/70 leading-[1.5] break-words`}
    >
      {chunk.translation ? (
        <>
          ~ <Highlighted text={chunk.translation} query={query} />
        </>
      ) : (
        "…"
      )}
    </p>
  ) : chunk.error ? (
    <p className={`${targetIsPrimary ? primarySize : secondarySize} text-white/60 font-medium leading-[1.5]`}>
      {t("Translation unavailable", "번역을 사용할 수 없음")}
    </p>
  ) : chunk.translation ? (
    <p
      ref={translationRef}
      data-caption-track="target"
      data-caption-line={chunk.pending || chunk.incompleteClause ? "draft" : "target"}
      lang={target}
      data-provisional={chunk.incompleteClause ? "true" : undefined}
      className={`${targetIsPrimary ? primarySize : secondarySize} select-text leading-[1.5] break-words ${
        targetIsPrimary ? "text-white font-medium" : "text-hud-secondary"
      } ${chunk.incompleteClause ? "opacity-60" : ""} ${chunk.pending ? "h-[2lh] overflow-y-auto [scrollbar-width:none]" : ""}`}
    >
      <Highlighted text={chunk.translation} query={query} />
      {chunk.pending && <span className="ml-1 animate-pulse text-white/30">▍</span>}
      {chunk.translationUnsaved && (
        <span
          className="ml-2 text-xs font-normal text-accent-warn/80"
          role="status"
          title={t(
            "Not saved yet — keep open",
            "아직 저장되지 않음 — 열어 두세요",
          )}
        >
          {t("Not saved yet", "아직 저장 안 됨")}
        </span>
      )}
      {showRevised && (
        <span className="ml-1.5 text-xs text-white/60 opacity-0 transition-opacity duration-exit ease-exit group-hover:opacity-100 group-focus-within:opacity-100" title={t("Corrected on second thought", "재검토 후 수정됨")}>↻</span>
      )}
    </p>
  ) : chunk.pending ? (
    <p ref={translationRef}
      className={`${targetIsPrimary ? primarySize : secondarySize} h-[2lh] overflow-y-auto [scrollbar-width:none] text-white/60 leading-[1.5]`}>
      {t("translating…", "번역 중…")}
    </p>
  ) : null;

  return (
    <div
      ref={ref}
      data-chunk-id={chunk.id}
      // The same element carries a draft into its confirmed text, so the
      // opacity change is a short fade rather than a swap.
      style={{ opacity: chunk.draft ? 0.6 : 1 }}
      // 2026-08-24 (owner request): rows are fluid — they fill the window and
      // rewrap live as it is resized. The old fixed max-w-[72ch] measure left
      // a widened HUD mostly empty, which read as "the content doesn't resize
      // with the window". The window edge is the measure now; the user sets
      // line length by sizing the window.
      className={`group w-full space-y-1 transition-opacity duration-enter ease-enter motion-reduce:transition-none ${
        enter ? (prefersReducedMotion() ? "malbit-caption-enter-reduced" : "malbit-caption-enter") : ""
      }`}
    >
      <div className={`flex items-center gap-2 ${audioRange && audioActive ? "flex-wrap" : ""}`}>
        {chunk.speaker && (
          <span
            // V18 (Meeting Plan V2): a provisional label is the live
            // tracker's best guess, not yet confirmed by the offline
            // diarization pass — render it dimmed so the room knows
            // not to fully trust it yet (it self-corrects via a
            // speaker_update message, or a stronger match, with no
            // action needed).
            // 2026-07-26 (audit UI-04): name-forward chip instead of
            // a bare colored label — the mic channel ("You",
            // speakerColor #FFFFFF) renders fully inverted
            // (white fill/black text), every tracked speaker gets an
            // outlined chip in its gray + a compact index/initials
            // glyph, so identity survives even where two grays are
            // hard to tell apart at a glance.
            className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-px text-xs font-semibold ${
              chunk.speakerProvisional ? "opacity-60" : ""
            } ${chunk.speakerColor === "#FFFFFF" ? "border-white bg-white text-black" : ""}`}
            style={
              chunk.speakerColor === "#FFFFFF"
                ? undefined
                : { borderColor: chunk.speakerColor || "#FFFFFF", color: chunk.speakerColor || "#FFFFFF" }
            }
            title={chunk.speakerProvisional ? t("Provisional — confirmed after Stop", "임시 화자 — 녹음 종료 후 확인") : undefined}
          >
            {speakerGlyph(chunk.speaker) && (
              <span className="opacity-70">{speakerGlyph(chunk.speaker)}</span>
            )}
            {speakerLabel(chunk.speaker, uiLanguage)}
          </span>
        )}
        {/* Only the speaker is always on. Language and
            action tags appear when the reader puts the pointer or focus on
            the row; they stay in the accessibility tree and take no extra
            line, so nothing is clipped or moves. */}
        <span className="inline-flex min-w-0 flex-wrap items-center gap-2 opacity-0 transition-opacity duration-exit ease-exit group-hover:opacity-100 group-focus-within:opacity-100">
        <span
          className="text-xs px-1.5 py-0.5 rounded font-medium bg-white/10 text-white/60"
          title={
            sourceMixed
              ? t("Code-switched line", "언어가 섞인 문장")
              : chunk.language == null
                ? t("Language not determined", "언어 미확인")
                : undefined
          }
        >
          {sourceMixed
            ? t("Mixed", "혼합")
            : chunk.language === "ko"
              ? t("Korean", "한국어")
              : chunk.language === "en"
                ? t("English", "영어")
                : chunk.language === "zh"
                  ? t("Mandarin", "중국어")
                  : "—"}
        </span>
        {/* F3 (2026-08-04): passive tag only -- no popup, no scroll
            change, no focus steal mid-meeting (spec DO-NOT #12). */}
        {actionItem && (
          <span
            className="text-xs px-1.5 py-0.5 rounded font-medium border border-accent-warn/40 text-accent-warn/80"
            title={t("Possible action item", "가능한 할 일")}
          >
            {t("action", "할 일")}
          </span>
        )}
        </span>
        {/* Per-line playback reuses the citation chip. It shares Copy's reveal
            (hover/focus only, no layout change) and is never offered without
            a real span; the player expands only after the reader clicks. */}
        {audioRange && audioSessionId && (
          <span className={`ml-auto inline-flex items-center gap-1 text-xs leading-4 transition-opacity duration-exit ease-exit focus-within:opacity-100 group-focus-within:opacity-100 group-hover:opacity-100 ${audioActive ? "opacity-100" : "opacity-0"}`}>
            <AudioCitationChip
              sessionId={audioSessionId} utteranceId={utteranceIdOf(chunk)} range={audioRange}
              language={uiLanguage} expanded={audioActive}
              onToggle={() => onToggleAudio?.(chunk.id)}
            />
          </span>
        )}
        <button
          type="button"
          onClick={() => onCopy(chunk)}
          title={t("Copy line", "문장 복사")}
          aria-label={t("Copy line", "문장 복사")}
          className={`icon-button no-drag ${audioRange ? "" : "ml-auto"} text-white/55 opacity-0 transition-opacity duration-exit ease-exit hover:text-white/70 focus:opacity-100 group-focus-within:opacity-100 group-hover:opacity-100`}
        >
          <Copy size={11} />
        </button>
        {/* 2026-08-06 audit (F-4): same reveal rules as Copy — the
            control does not exist for a reader, only for someone who
            has deliberately put the pointer (or keyboard focus) on
            this row. Never offered on a draft line: that row is
            replaced by the confirmed one within a second or two, so a
            correction aimed at it would land on text that is about to
            disappear. */}
        {sendCommand && !chunk.draft && (
          <button
            type="button"
            onClick={() => onToggleFix(chunk.id)}
            title={t("Fix this line", "이 문장 수정")}
            aria-label={t("Fix this line", "이 문장 수정")}
            aria-expanded={fixing}
            className="icon-button no-drag text-white/55 opacity-0 transition-opacity duration-exit ease-exit hover:text-white/70 focus:opacity-100 group-focus-within:opacity-100 group-hover:opacity-100"
          >
            <Pencil size={11} />
          </button>
        )}
      </div>

      {/* 2026-07-26 (audit UI-05) + WP-H1 (2026-08-19): visual weight
          (primary = big/white, secondary = small/dim) now follows the
          READER's own language rather than a fixed source/translation
          role. `order` (readerLineOrder, src/lib/transcript.ts, computed
          above) decides which line renders first AND primary for
          settings.uiLanguage, in both directions -- a Korean reader
          watching English speech sees 한국어 first; an English reader
          watching Korean speech sees English first. Draft rows and rows
          with no decided language stay source-first deliberately
          (readerLineOrder rules 3-4) rather than guessing.
          `sourceLine`/`translationLine` (also computed above) are each
          built exactly once and only ever repositioned here, never
          duplicated per branch -- that is what keeps the
          translation surface visible as its contents change. */}
      {hideSource ? translationLine : order === "target-first" ? (
        <>{translationLine}{sourceLine}</>
      ) : (
        <>{sourceLine}{translationLine}</>
      )}

      {sendCommand && fixing && (
        <DeferredCorrectionCard chunk={chunk} sendCommand={sendCommand} onClose={onCloseFix} uiLanguage={uiLanguage} />
      )}
    </div>
  );
  }
);

export const TranscriptRow = memo(TranscriptRowBody);
