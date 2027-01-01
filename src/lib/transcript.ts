// Pure transcript utilities: plain-text / SRT export formatting, search
// filtering, and match highlighting. No DOM, no Tauri — fully unit-testable.

import type { TranscriptChunk, UiLanguage } from "../types";

// A draft omits the untranslated marker retained in the saved transcript.
export function matchesCitationTranslation(saved: string, cited: string): boolean {
  const value = saved.trim();
  const expected = cited.trim();
  return value === expected || (expected === "" && (value === "…" || value === "..."));
}

/** The sidecar leaves the wall-clock timestamp blank on recovered speech. */
export const savedTranscriptEntry = /^\[(?:\d{2}:\d{2}:\d{2})?\]\s+.+?\s+\([a-z]{2}\):\s*(.*)$/;

/** Preserve the exact source offsets so review can skip translated turns. */
export function missingTranslationSources(content: string) {
  return Array.from(content.matchAll(/^.+(?=\r?\n[ \t]*->[ \t]*(?:…|\.{3})[ \t]*$)/gm))
    .filter(([line]) => savedTranscriptEntry.test(line));
}

// ---------------------------------------------------------------------------
// Language / script detection (WP-H1 reader-first ordering, WP-H2 honest
// language badge) — both 2026-08-19.
// ---------------------------------------------------------------------------

// Hangul syllable + jamo block ranges. Exported so transcriptSlice's
// translation-validity guard (isCleanTranslation) and this module's
// lineScript() share one definition instead of two that could quietly drift.
export const HANGUL_RE = /[가-힣ᄀ-ᇿ㄰-㆏]/;
export const HANGUL_ALL_RE = /[가-힣ᄀ-ᇿ㄰-㆏]/g;
// The backend's `korean_passthrough` floor (translate_validators.py) — an
// "English" final more than 15% of whose letters are Hangul is not English.
export const KO_EN_HANGUL_RATIO_FLOOR = 0.15;

/**
 * WP-H2: what script a line of text actually IS, derived from its own
 * glyphs. Unlike `TranscriptChunk.language` — the pipeline's LID *claim*
 * about the line, which can be wrong, absent, or code-switched — this
 * cannot lie. Used for the per-line micro-tag and as the last-resort
 * ordering fallback in `rowLanguages` below.
 *
 * `letters` is the Unicode-letter (`\p{L}`) count; the Hangul ratio is over
 * letters, not the whole string, so punctuation/digits/whitespace never
 * dilute it. Bounds mirror `KO_EN_HANGUL_RATIO_FLOOR` (0.15) and its
 * symmetric complement (0.85), so the frontend and the sidecar agree on
 * what counts as an English/Korean line.
 */
export function lineScript(text: string): "ko" | "en" | "mixed" | "none" {
  const letters = [...text].filter((ch) => /\p{L}/u.test(ch));
  if (
    letters.length < 4 ||
    letters.some((ch) => !HANGUL_RE.test(ch) && !/\p{Script=Latin}/u.test(ch))
  ) return "none";
  const hangul = letters.filter((ch) => HANGUL_RE.test(ch)).length;
  const ratio = hangul / letters.length;
  if (ratio >= 0.85) return "ko";
  if (ratio <= KO_EN_HANGUL_RATIO_FLOOR) return "en";
  return "mixed";
}

/**
 * WP-H1: the languages of a row's two lines, derived from stored fields with
 * a Hangul-content fallback so a wrong/missing `language` cannot mis-order.
 * Always resolves to a concrete source and target pair — callers that must never guess
 * (see `readerLineOrder`'s rule 4) check that case BEFORE calling this,
 * rather than trusting its last-resort fallback to decide an order.
 */
export function rowLanguages(
  chunk: Pick<TranscriptChunk, "language" | "direction" | "original">
): { source: "ko" | "en" | "zh"; target: "ko" | "en" } {
  // direction is authoritative when present ("ko-en" ⇒ source ko, target en);
  // else chunk.language; else Hangul-detect the original text (lineScript).
  if (chunk.direction === "ko-en") return { source: "ko", target: "en" };
  if (chunk.direction === "en-ko") return { source: "en", target: "ko" };
  if (chunk.direction === "zh-en") return { source: "zh", target: "en" };
  if (chunk.direction === "zh-ko") return { source: "zh", target: "ko" };
  if (chunk.language === "ko") return { source: "ko", target: "en" };
  if (chunk.language === "en") return { source: "en", target: "ko" };
  if (chunk.language === "zh") return { source: "zh", target: "en" };
  return lineScript(chunk.original) === "ko"
    ? { source: "ko", target: "en" }
    : { source: "en", target: "ko" };
}

/**
 * WP-H1: which stored line renders first/primary for this reader.
 * "target-first" when the translation is the reader's language,
 * "source-first" when the original already is — or when the row isn't
 * confident enough to order by language at all (rules 3-4 below).
 *
 * Rules, in priority order:
 *  1. The translation is the reader's language -> target-first (today's
 *     visual hierarchy, now also positional).
 *  2. The original is the reader's language -> source-first. Together with
 *     rule 1 this is the "both directions" half: a Korean reader watching an
 *     English speaker sees 한국어 first; an English reader watching a
 *     Korean speaker sees English first.
 *  3. Draft rows are ALWAYS source-first, regardless of reader: the draft
 *     translation is volatile and about to be replaced by the real
 *     committed/confirmed row within ~1-2s, so ordering it by language and
 *     then re-ordering again at that handoff would flicker the layout twice.
 *  4. No decided language (`chunk.language` absent, post-WP-H2) ->
 *     source-first, stable, never guesses. Deliberately does NOT fall
 *     through to `rowLanguages`' own Hangul-sniffing fallback for this
 *     decision — an ordering guess that a later revision could invalidate
 *     is worse than staying put.
 */
export function readerLineOrder(
  chunk: Pick<TranscriptChunk, "language" | "direction" | "original" | "draft">,
  reader: UiLanguage
): "source-first" | "target-first" {
  if (chunk.draft) return "source-first";
  if (chunk.language == null) return "source-first";
  const { target } = rowLanguages(chunk);
  return target === reader ? "target-first" : "source-first";
}

const pad = (n: number, w: number) => String(n).padStart(w, "0");

/** Seconds → "HH:MM:SS" (relative clock for txt export). */
export function formatClock(totalSeconds: number): string {
  const s = Math.max(0, Math.floor(totalSeconds));
  return `${pad(Math.floor(s / 3600), 2)}:${pad(Math.floor((s % 3600) / 60), 2)}:${pad(s % 60, 2)}`;
}

/** User-initiated exports may include an in-memory translation whose durable
 * result write is still retrying. Never let that line look authoritative. */
export function exportedTranslation(
  chunk: TranscriptChunk,
  readerLang?: UiLanguage,
): string {
  const translation = chunk.translation?.trim() ?? "";
  if (!translation || !chunk.translationUnsaved) return translation;
  const warning = readerLang === "ko"
    ? "저장 안 됨 · 다시 시도 중"
    : "UNSAVED · RETRYING";
  return `${translation} [${warning}]`;
}

// ---------------------------------------------------------------------------
// WP-H3 (2026-08-19): exports follow the reader-first rule too. `readerLang`
// is threaded through buildCues/formatTranscriptSrt/formatTranscriptTxt/
// copyRowText below — omitted, every one of them reproduces today's
// original-first, single-tag shape exactly (see the pinned byte-identical
// tests in transcript.test.ts); passed, source/translation order follows
// readerLineOrder (WP-H1) exactly like the live row, and lines carry their
// own honest tag (see exportLangTag below). `transcript.txt` on disk is a
// SEPARATE thing — written by the sidecar and parsed by summarize.py's
// line-ID citations — nothing in this file touches it; these are only the
// frontend's own user-initiated TXT/SRT/copy exports.
// ---------------------------------------------------------------------------

/**
 * 2026-08-08 audit (F-10): the rows that belong to one meeting.
 *
 * `chunks` is a single flat array that outlives the session it was recorded
 * in — Stop does not clear it (scrollback is worth keeping), and the only
 * thing that ever empties it is the Settings panel's Clear button. So every
 * consumer that means "this meeting" — the export, the panel, the search
 * counter — has to say so, or it silently spans whatever meetings are still in
 * memory. Exporting a "session transcript" that contains the previous
 * customer's meeting is the failure this closes.
 *
 * A null/empty `sessionId`, or a transcript in which no row is tagged at all
 * (a legacy sidecar sent no `session_id` anywhere), returns everything: an
 * export that silently produces nothing would be a worse answer than an
 * untagged one.
 */
export function chunksForSession(
  chunks: TranscriptChunk[],
  sessionId: string | null | undefined
): TranscriptChunk[] {
  if (!sessionId || !chunks.some((c) => c.sessionId != null)) return chunks;
  return chunks.filter((c) => c.sessionId === sessionId);
}

/** Text placed on the clipboard for a single row's copy button. WP-H3:
 *  `readerLang` puts the reader's language first (readerLineOrder); omitted,
 *  or a single-line row, is unchanged — original first, or original alone. */
export function copyRowText(chunk: TranscriptChunk, readerLang?: UiLanguage): string {
  const translation = exportedTranslation(chunk, readerLang);
  if (!translation) return chunk.original;
  const order = readerLang ? readerLineOrder(chunk, readerLang) : "source-first";
  return order === "target-first"
    ? `${translation}\n${chunk.original}`
    : `${chunk.original}\n${translation}`;
}

// 2026-08-06 audit (L-4): how many distinct people the transcript has heard,
// used for the footer's "N speakers" readout when the sidecar has not sent an
// authoritative count.
//
// What stops the footer re-rendering is that the selector returns a NUMBER
// rather than subscribing to `chunks`; that is the fix, not this cache.
//
// The one-slot cache, keyed on the array's identity, is only about where the
// function is called from: a zustand selector runs on every store write, and
// again during any render it causes. Most writes during a meeting do not
// touch `chunks` at all, and the ones that do call this twice with the same
// array — so the cache skips a 500-element scan in both cases. Still a pure
// function: same array in, same count out (the store never mutates a chunks
// array in place; every update maps it to a new one).
let speakerCountCacheKey: readonly TranscriptChunk[] | null = null;
let speakerCountCacheValue = 0;

export function countDistinctSpeakers(chunks: readonly TranscriptChunk[]): number {
  if (chunks === speakerCountCacheKey) return speakerCountCacheValue;
  const seen = new Set<string>();
  for (const c of chunks) {
    if (c.speaker) seen.add(c.speaker);
  }
  speakerCountCacheKey = chunks;
  speakerCountCacheValue = seen.size;
  return seen.size;
}

// ---------------------------------------------------------------------------
// Search / filter
// ---------------------------------------------------------------------------

export function chunkMatchesQuery(chunk: TranscriptChunk, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  return (
    chunk.original.toLowerCase().includes(q) ||
    (chunk.translation ?? "").toLowerCase().includes(q) ||
    (chunk.speaker ?? "").toLowerCase().includes(q)
  );
}

export function filterChunks(chunks: TranscriptChunk[], query: string): TranscriptChunk[] {
  const q = query.trim();
  if (!q) return chunks;
  return chunks.filter((c) => chunkMatchesQuery(c, q));
}

export interface HighlightSegment {
  text: string;
  hit: boolean;
}

/**
 * Split `text` into segments marking case-insensitive occurrences of `query`,
 * for <mark> rendering. Returns a single non-hit segment when query is empty
 * or absent from the text.
 */
export function splitByQuery(text: string, query: string): HighlightSegment[] {
  const q = query.trim();
  if (!q || !text) return [{ text, hit: false }];
  const lowerText = text.toLowerCase();
  const lowerQ = q.toLowerCase();

  const segments: HighlightSegment[] = [];
  let pos = 0;
  while (pos < text.length) {
    const idx = lowerText.indexOf(lowerQ, pos);
    if (idx === -1) {
      segments.push({ text: text.slice(pos), hit: false });
      break;
    }
    if (idx > pos) segments.push({ text: text.slice(pos, idx), hit: false });
    segments.push({ text: text.slice(idx, idx + q.length), hit: true });
    pos = idx + q.length;
  }
  return segments.length ? segments : [{ text, hit: false }];
}
