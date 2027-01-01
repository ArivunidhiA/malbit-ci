// User-initiated TXT/SRT formatting; loaded only when copying or exporting.
import type { TranscriptChunk, UiLanguage } from "../types";
import { readerLineOrder, lineScript,
         formatClock, exportedTranslation } from "./transcript";
const pad = (n: number, w: number) => String(n).padStart(w, "0");

// The sidecar stamps chunks with Python time.time() (epoch SECONDS); the
// frontend fallback is Date.now() (epoch MILLISECONDS). Normalize to seconds.
// 1e11 s is year ~5138, 1e11 ms is 1973 — so anything above is milliseconds.
export function normalizeToSeconds(ts: number): number {
  if (!Number.isFinite(ts) || ts <= 0) return 0;
  return ts > 1e11 ? ts / 1000 : ts;
}

/** Seconds → "HH:MM:SS,mmm" (SRT cue time). */
export function formatSrtTime(totalSeconds: number): string {
  const ms = Math.max(0, Math.round(totalSeconds * 1000));
  const h = Math.floor(ms / 3_600_000);
  const m = Math.floor((ms % 3_600_000) / 60_000);
  const s = Math.floor((ms % 60_000) / 1000);
  return `${pad(h, 2)}:${pad(m, 2)}:${pad(s, 2)},${pad(ms % 1000, 3)}`;
}

// Reading-speed estimate for a cue with no known end time. ~13 chars/sec,
// clamped so short lines linger and long ones don't overstay.
export function estimateDurationSec(text: string): number {
  return Math.min(7, Math.max(1.5, text.length * 0.075));
}

/**
 * Honest three-way export tag for one line of text: reuses WP-H2's
 * lineScript() so a tag — like the live per-line micro-tag — is derived from
 * the line's own glyphs and can never claim a language the text doesn't
 * have (the bug `formatTranscriptTxt` used to have: `c.language === "ko" ?
 * "KO" : "EN"`, which coerced anything else, including undetermined, to
 * "EN"). lineScript's "mixed"/"none" both collapse to "--" here: the
 * export's compact bracket tag has room for one non-committal state, not a
 * fourth.
 */
export function exportLangTag(text: string): "KO" | "EN" | "--" {
  const script = lineScript(text);
  return script === "ko" ? "KO" : script === "en" ? "EN" : "--";
}

interface Cue { start: number; end: number; lines: string[]; }

function buildCues(chunks: TranscriptChunk[], readerLang?: UiLanguage): Cue[] {
  const rows = chunks.filter((c) => c.original && c.original.trim() && !c.draft);
  if (rows.length === 0) return [];
  const times = rows.map((c) => normalizeToSeconds(c.timestamp));
  const base = Math.min(...times);

  return rows.map((c, i) => {
    const start = Math.max(0, times[i] - base);
    let end = start + estimateDurationSec(c.original + (c.translation || ""));
    // Cap at the next cue's start when it would overlap (leave estimated end
    // when timestamps are equal/disordered — rare and harmless).
    if (i + 1 < rows.length) {
      const next = Math.max(0, times[i + 1] - base);
      if (next > start && next < end) end = next;
    }
    const speakerPrefix = c.speaker ? `${c.speaker}: ` : "";
    const original = c.original.trim();
    const translationText = exportedTranslation(c, readerLang);
    const hasTranslation = Boolean(translationText);
    const translation = hasTranslation ? translationText : undefined;
    // Reader-first: when the translation is the reader's language, IT leads
    // the cue (line 1) carrying the speaker prefix; the original follows on
    // line 2 — "SRT gets reader language on cue line 1", the plan's
    // requirement verbatim. Omitted readerLang, or no translation at all,
    // stays source-first — unchanged from today.
    const order =
      readerLang && translation ? readerLineOrder(c, readerLang) : "source-first";
    const lines =
      order === "target-first" && translation
        ? [`${speakerPrefix}${translation}`, original]
        : [`${speakerPrefix}${original}`, ...(translation ? [translation] : [])];
    return { start, end, lines };
  });
}

/** Hand-rolled SubRip formatter. Timing is relative to the first chunk.
 *  WP-H3: `readerLang` orders each cue reader-first via readerLineOrder;
 *  omitted, cues stay original-first exactly as before. */
export function formatTranscriptSrt(chunks: TranscriptChunk[], readerLang?: UiLanguage): string {
  const cues = buildCues(chunks, readerLang);
  if (cues.length === 0) return "";
  return (
    cues
      .map(
        (cue, i) =>
          `${i + 1}\n${formatSrtTime(cue.start)} --> ${formatSrtTime(cue.end)}\n${cue.lines.join("\n")}`
      )
      .join("\n\n") + "\n"
  );
}

export interface TxtOptions {
  /** Include the "Malbit transcript" header block. */
  header?: boolean;
  /** Injectable clock for deterministic tests. */
  now?: Date;
  /** WP-H3: reader-first ordering + per-line honest tags. Omitted preserves
   *  today's shape exactly — original always first, one tag on that line
   *  only, translation carries no tag at all (see the pinned
   *  default-unchanged test). */
  readerLang?: UiLanguage;
}

/**
 * Plain-text transcript. Timestamps are wall-clock when the chunk carries a
 * plausible epoch time, otherwise relative to the first chunk.
 */
export function formatTranscriptTxt(
  chunks: TranscriptChunk[],
  opts: TxtOptions = {}
): string {
  const rows = chunks.filter((c) => c.original && c.original.trim() && !c.draft);
  const { header = true, now = new Date(), readerLang } = opts;

  const times = rows.map((c) => normalizeToSeconds(c.timestamp));
  const base = times.length ? Math.min(...times) : 0;

  const body = rows
    .map((c, i) => {
      const t = times[i];
      // Epoch seconds after ~2001 → wall clock; otherwise session-relative.
      const stamp =
        t > 1e9
          ? new Date(t * 1000).toTimeString().slice(0, 8)
          : formatClock(t - base);
      const speaker = c.speaker ? `${c.speaker} ` : "";
      const rawTranslation = c.translation?.trim() ?? "";
      const hasTranslation = Boolean(rawTranslation);
      const translationText = exportedTranslation(c, readerLang);

      // WP-H3: readerLang omitted is the untouched legacy shape — original
      // always first, single tag, translation carries no tag. This is the
      // byte-identical-by-default guarantee (transcript.test.ts pins it).
      // The tag itself still gets the honest lineScript-based fix (never a
      // binary ko/en ternary) since that bug existed independent of order.
      if (!readerLang) {
        const lang = exportLangTag(c.original);
        const translation = hasTranslation ? `\n  → ${translationText}` : "";
        return `[${stamp}] ${speaker}(${lang}) ${c.original.trim()}${translation}`;
      }

      const order = hasTranslation ? readerLineOrder(c, readerLang) : "source-first";
      const originalTagged = `(${exportLangTag(c.original)}) ${c.original.trim()}`;
      const translationTagged = hasTranslation
        ? `(${exportLangTag(rawTranslation)}) ${translationText}`
        : "";

      // Reader-first: tag BOTH lines, always describing the text it sits on
      // — "[stamp] speaker (EN) text" / "  → (KO) text" per the plan.
      if (order === "target-first" && hasTranslation) {
        return `[${stamp}] ${speaker}${translationTagged}\n  → ${originalTagged}`;
      }
      return `[${stamp}] ${speaker}${originalTagged}${hasTranslation ? `\n  → ${translationTagged}` : ""}`;
    })
    .join("\n\n");

  if (!header) return body ? body + "\n" : "";

  const iso = `${now.getFullYear()}-${pad(now.getMonth() + 1, 2)}-${pad(now.getDate(), 2)} ${pad(now.getHours(), 2)}:${pad(now.getMinutes(), 2)}`;
  const head = `Malbit — transcript\nExported ${iso} · ${rows.length} line${rows.length === 1 ? "" : "s"}\n\n`;
  return head + body + (body ? "\n" : "");
}

/** "malbit-transcript-YYYYMMDD-HHMMSS.ext" (local time). */
export function makeExportName(ext: "txt" | "srt", now: Date = new Date()): string {
  const d = `${now.getFullYear()}${pad(now.getMonth() + 1, 2)}${pad(now.getDate(), 2)}`;
  const t = `${pad(now.getHours(), 2)}${pad(now.getMinutes(), 2)}${pad(now.getSeconds(), 2)}`;
  return `malbit-transcript-${d}-${t}.${ext}`;
}
