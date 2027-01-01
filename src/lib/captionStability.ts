// WP-H4 (2026-08-19): caption stability for the transcript's two volatile,
// pre-final surfaces -- the live hypothesis line and the draft-tier ASR
// caption. Pure, no DOM, no store -- transcriptSlice.ts is the only caller.
// Committed/confirmed rows are already stable-by-construction (upsert by
// uid, discrete rev-keyed revisions) and are deliberately out of scope here.
//
// The problem (checklist item 53): a streaming ASR hypothesis is a fresh
// full re-guess of the same growing utterance on every message, so naively
// showing "whatever the latest message says" flickers -- a word shown at
// position 4 can be silently replaced by a different word a moment later,
// only to firm back up once more audio disambiguates it. Published fixes for
// exactly this (Microsoft's StablePartialResultThreshold, Google's
// render-suppression work, whisper_streaming's LocalAgreement-n) all reduce
// to the same idea: don't show a word until independent passes agree on it,
// and never take back what has already been shown.
//
// This module implements LocalAgreement-N (see STABILITY_N in
// transcriptSlice.ts for why N=2): a token is displayed once it has
// appeared, AT THE SAME POSITION, in the last N consecutive hypotheses for
// the same utterance. The displayed prefix is monotonic -- once shown, a
// token is never un-shown short of an explicit reset (a new utterance
// starting, or the session ending).

import { HANGUL_RE } from "./transcript";

export interface StabilityState {
  /** The most recent raw hypotheses for this utterance, oldest first,
   *  capped at the agreement window size (n). */
  lastHyps: string[];
  /** The longest token-for-token prefix agreed by the last n hypotheses so
   *  far, as a literal substring of whichever hypothesis produced it (never
   *  tokens rejoined with a synthesized separator), so whitespace is always
   *  exactly what the ASR produced. Monotonic across calls -- see
   *  stabilizePartial's doc comment. */
  committedPrefix: string;
}

export const INITIAL_STABILITY_STATE: StabilityState = { lastHyps: [], committedPrefix: "" };

interface Token {
  text: string;
  /** Character offset in the source string right after this token. */
  end: number;
}

/**
 * Token boundaries fall at whitespace AND at every Hangul syllable -- a run
 * of Latin letters/digits/punctuation is one token (word-level, right for
 * English), but Hangul is split syllable by syllable. Korean streaming ASR
 * output tends to be stable at the syllable level even when a pass reflows
 * the SPACING between syllables (word segmentation, not the syllables
 * themselves, is what whisper tends to waffle on for Korean), so word-level
 * tokenization would systematically under-agree on Korean text and hold
 * back stable content longer than English -- syllable-level tokenization
 * avoids that asymmetry.
 */
function tokenizeWithOffsets(text: string): Token[] {
  const tokens: Token[] = [];
  let buf = "";
  const flush = (end: number) => {
    if (buf) tokens.push({ text: buf, end });
    buf = "";
  };
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (/\s/.test(ch)) {
      flush(i);
      continue;
    }
    if (HANGUL_RE.test(ch)) {
      flush(i);
      tokens.push({ text: ch, end: i + 1 });
      continue;
    }
    buf += ch;
  }
  flush(text.length);
  return tokens;
}

/** Exported for direct testing of the tokenization rule itself. */
export function tokenizeCaption(text: string): string[] {
  return tokenizeWithOffsets(text).map((tok) => tok.text);
}

/**
 * The longest prefix length at which every token list agrees, position by
 * position. Position-sensitive by construction: a token appearing at a
 * DIFFERENT index in two lists is not agreement, even if the same word
 * appears somewhere else in both.
 */
function commonPrefixLength(tokenLists: string[][]): number {
  if (tokenLists.length === 0) return 0;
  const shortest = Math.min(...tokenLists.map((toks) => toks.length));
  let i = 0;
  for (; i < shortest; i++) {
    const want = tokenLists[0][i];
    if (tokenLists.some((toks) => toks[i] !== want)) break;
  }
  return i;
}

/**
 * WP-H4(a): LocalAgreement-N. Feeds one fresh hypothesis for a growing
 * utterance and returns the text that has earned display -- the longest
 * prefix agreed, token for token, by the last `n` hypotheses (including this
 * one). The unstable remainder (if any) is simply not part of `display`; the
 * caller renders whatever "more is coming" affordance it wants (Malbit's
 * existing pulse-cursor glyph) alongside it.
 *
 * `display` is always a verbatim substring of `next` (never tokens rejoined
 * with a synthesized space), so Hangul spacing is always exactly what the
 * ASR produced.
 *
 * Monotonic: if a later hypothesis's newly-agreed prefix would CONTRADICT a
 * token already committed (a different token at an already-shown position),
 * that disagreement is ignored and the existing committedPrefix is kept
 * rather than un-showing or silently swapping a word the room already read.
 * Only a strict, contradiction-free EXTENSION ever advances the display --
 * so `display` never shrinks and never changes already-shown content across
 * calls with the same state, short of a reset (a fresh
 * INITIAL_STABILITY_STATE for the next utterance).
 */
export function stabilizePartial(
  state: StabilityState,
  next: string,
  n: number
): { state: StabilityState; display: string } {
  const windowSize = Math.max(1, Math.floor(n) || 1);
  const trimmed = next.trim();
  const lastHyps = [...state.lastHyps, trimmed].slice(-windowSize);

  let committedPrefix = state.committedPrefix;

  if (lastHyps.length >= windowSize) {
    const priorTokens = tokenizeCaption(committedPrefix);
    const tokenLists = lastHyps.map(tokenizeCaption);
    const agreedCount = commonPrefixLength(tokenLists);

    if (agreedCount > priorTokens.length) {
      const latestOffsets = tokenizeWithOffsets(trimmed);
      const freshPrefixTokens = latestOffsets.slice(0, agreedCount).map((tok) => tok.text);
      const stillAgrees = priorTokens.every((tok, i) => freshPrefixTokens[i] === tok);
      if (stillAgrees) {
        committedPrefix = trimmed.slice(0, latestOffsets[agreedCount - 1].end);
      }
      // A disagreement with the already-committed prefix is deliberately
      // dropped on the floor here, not merged or reconciled -- see the
      // monotonicity guarantee above.
    }
  }

  return { state: { lastHyps, committedPrefix }, display: committedPrefix };
}

/**
 * WP-H4(b): normalize a caption string for the no-op repaint gate. Trims,
 * collapses internal whitespace, and strips a trailing ellipsis/pulse-cursor
 * glyph, so a message that only re-sends the same content (or differs only
 * in a glyph the UI itself appends for display) is recognized as carrying
 * nothing new to render.
 */
export function normalizeCaptionText(text: string): string {
  return text.trim().replace(/\s+/g, " ").replace(/[…▍]+$/u, "").trim();
}
