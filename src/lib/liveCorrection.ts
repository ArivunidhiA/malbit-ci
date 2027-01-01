// 2026-08-06 audit (F-4): the pure half of live tap-to-correct.
//
// The HUD is a hostile place for a form — the text is scrolling, the meeting
// is running, and the user has one hand. So the interaction asks for exactly
// two short strings ("what it said" / "what it should say") and DERIVES both
// artifacts from them:
//
//   * a corrections.jsonl row (the training-data intake that feeds M-8/E-10),
//     whose corrected text is the line with the substitution applied;
//   * a protected-term entry, when the user says the term will recur.
//
// Everything here is deliberately refusal-shaped: if a value cannot produce a
// correction that actually changes something, these functions return null and
// the panel keeps the button disabled, rather than sending a frame that the
// sidecar accepts and that quietly does nothing.

/** Which of the two lines on a transcript row the user is fixing. */
export type CorrectionSide = "heard" | "translated";

/** The subset of a TranscriptChunk a correction needs. */
export interface CorrectableRow {
  uid?: number;
  original: string;
  translation: string;
}

export interface CorrectionCommand {
  utt_id: string;
  error_side: "asr" | "mt";
  corrected_asr?: string;
  corrected_mt?: string;
  note: string;
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Replace every case-insensitive occurrence of `wrong` with `right`.
 *
 * Returns null when the substitution would change nothing — either because
 * the user mistyped what they heard, or because the two strings are the same
 * text. Both cases would otherwise produce a signal-free training row: the
 * sidecar's `build_correction` only rejects an EMPTY correction, not one
 * identical to the original, so this is the guard that keeps the derived
 * training set honest.
 */
export function applyReplacement(
  line: string,
  wrong: string,
  right: string
): string | null {
  const needle = wrong.trim();
  const replacement = right.trim();
  if (!needle || !replacement) return null;
  const next = line.replace(
    new RegExp(escapeRegExp(needle), "gi"),
    () => replacement
  );
  return next === line ? null : next;
}

/** The line on the row that `side` refers to. */
export function sideText(row: CorrectableRow, side: CorrectionSide): string {
  return side === "heard" ? row.original : row.translation;
}

// Mirrors terminology.validate_live_term. The sidecar stays authoritative and
// re-checks every one of these; duplicating them here is only so the button
// can be disabled with a reason BEFORE a permanent glossary entry is sent,
// rather than the user discovering the refusal from an error banner.
const TERM_MIN_LEN = 2;
const TERM_MAX_LEN = 48;
const TERM_MAX_WORDS = 6;

// The bare/legacy placeholder spellings terminology.contains_placeholder_residue
// also rejects. Without these the mirror is not a mirror: "PROT_3" would pass
// here, be sent, and come back as a protocol error the user has to read.
const PLACEHOLDER_RESIDUE = /(?:\bPROT\s*_\s*\d+\b|\bGLOSS\s*_\s*\d+\b)/i;

/**
 * A plain-language reason the term cannot be made permanent, or null when it
 * can. No jargon: this string is read mid-meeting.
 */
export function termIssue(raw: string): string | null {
  const term = raw.normalize("NFC").trim();
  if (!term) return "Type the correct term first";
  // The protect -> translate -> restore contract is carried by [[P0]]/[[G0]]
  // tags (CLAUDE.md invariant 3). A term containing that syntax could shadow a
  // real tag, so it never becomes permanent.
  if (term.includes("[[") || term.includes("]]") || PLACEHOLDER_RESIDUE.test(term)) {
    return "A term cannot contain placeholder syntax";
  }
  // C0 *and* C1: Python's `unicodedata.category(ch) == "Cc"` covers both
  // ranges, so a mirror that stops at C0 lets through a term the sidecar
  // then refuses.
  if (/[\u0000-\u001f\u007f-\u009f]/.test(term)) return "A term cannot span lines";
  if (term.length < TERM_MIN_LEN) return "Too short to be a term";
  if (term.length > TERM_MAX_LEN) return `Terms are at most ${TERM_MAX_LEN} characters`;
  if (term.split(/\s+/).length > TERM_MAX_WORDS) {
    return "That is a phrase, not a term";
  }
  if (!/[\p{L}\p{N}]/u.test(term)) return "A term needs a letter or number";
  return null;
}

/**
 * Build the `correction` command for one edit, or null when the row cannot
 * carry one.
 *
 * `uid` is required because corrections.jsonl joins to utterances.jsonl on
 * `utt_{uid}`; a row without one (an older sidecar, a replayed transcript)
 * would produce an unjoinable row, which is worse than no row at all.
 */
export function buildCorrection(
  row: CorrectableRow,
  side: CorrectionSide,
  wrong: string,
  right: string
): CorrectionCommand | null {
  if (row.uid == null) return null;
  const corrected = applyReplacement(sideText(row, side), wrong, right);
  if (corrected === null) return null;
  const note = `${wrong.trim()} → ${right.trim()}`;
  return side === "heard"
    ? { utt_id: `utt_${row.uid}`, error_side: "asr", corrected_asr: corrected, note }
    : { utt_id: `utt_${row.uid}`, error_side: "mt", corrected_mt: corrected, note };
}

/** Offer only a single exact lexical replacement from a saved archive edit.
 * Surrounding text must match. Repeated occurrences must use the same pair.
 * This proposes a term only; the user still chooses Add or Save as name.
 */
export function singleTermReplacement(before: string, after: string): { heard: string; term: string } | null {
  const words = /([\p{L}\p{M}\p{N}]+(?:[-'’][\p{L}\p{M}\p{N}]+)*)/u;
  const left = before.normalize("NFC").split(words);
  const right = after.normalize("NFC").split(words);
  if (left.length !== right.length) return null;
  let replacement: { heard: string; term: string } | null = null;
  for (let i = 0; i < left.length; i += 1) {
    if (left[i] === right[i]) continue;
    if (i % 2 === 0 || /\p{N}/u.test(left[i] + right[i])) return null;
    if (termIssue(left[i]) || termIssue(right[i])) return null;
    if (replacement && (replacement.heard !== left[i] || replacement.term !== right[i])) return null;
    replacement = { heard: left[i], term: right[i] };
  }
  return replacement;
}
