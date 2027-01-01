import type { StateCreator } from "zustand";
import type { AppState } from "../types";

/** Early target spelling checks; the sidecar owns authoritative validation. */
export function correctSpellingIssue(raw: string): boolean {
  const spelling = raw.normalize("NFC").trim();
  return !spelling || [...spelling].length > 48 || spelling.split(/\s+/u).length > 6
    || /[\u0000-\u001f\u007f-\u009f]/u.test(spelling)
    || spelling.includes("[[") || spelling.includes("]]")
    || /(?:\bPROT\s*_\s*\d+\b|\bGLOSS\s*_\s*\d+\b)/i.test(spelling)
    || !/[\p{L}\p{N}]/u.test(spelling);
}

// Plan 14 (2026-08-19/20) — self-learning glossary, frontend half (WP-G2/G3
// pushed the candidate, WP-G5 built confirm_candidate_term; this is the
// review surface neither of those shipped with).
//
// Deliberately its own slice rather than folding into uiSlice's `termPrompt`
// or preferencesSlice's `learnedRewrites`:
//
//   * `termPrompt` (uiSlice.ts) is a single-slot, self-expiring, MID-MEETING
//     pill for "you just corrected a mishearing — remember it?". It is
//     unrelated data (a live correction, not a mined recurring term) and its
//     one-at-a-time shape cannot hold more than one candidate at a time by
//     design. Repurposing it would either lose candidates or turn a quiet
//     pill into a queue it was never built to be.
//   * `learnedRewrites` (preferencesSlice.ts) is the D-8 settings-panel
//     review list of ALREADY-CONFIRMED dictionary rules — a receipt, not an
//     inbox. A term_candidate is still a proposal; it has no business in
//     that list until (if ever) a `user_dictionary` confirmation writes it
//     there for real.
//
// This slice owns exactly the proposal queue and the outgoing-payload
// shaping, matching changeReviewSlice.ts's own split for the structurally
// identical P6 feature (detect -> queue -> human confirms/rejects -> sidecar
// is the only thing that can mark it decided).

/** term_variants.py's three miners. "proper_noun" is a generic capitalized
 * phrase (a part/process name) per term_mining's own extractor — NEVER a
 * person's identity. This pipeline has no name-guessing feature at all, and
 * nothing here should grow into one. */
export type TermCandidateKind = "acronym" | "proper_noun" | "hangul";

export type TermCandidateSuggestedAction =
  | "protected_terms"
  | "user_dictionary"
  | "domain_glossary";

export type TermCandidateAction = TermCandidateSuggestedAction | "reject";

/**
 * term_variants.py's `_newly_qualified_payload` — the `term_candidate` wire
 * shape. Parsed defensively by `parseTermCandidate` below like every other
 * feature payload in this codebase (the sidecar is a separate, independently
 * versioned process; a malformed or older/newer field set must not crash the
 * HUD), never trusted structurally.
 */
export interface TermCandidate {
  candidate_id: string;
  kind: TermCandidateKind;
  canonical: string;
  variants: string[];
  count: number;
  sessions: number;
  samples: string[];
  suggested_action: TermCandidateSuggestedAction;
  suggested_translation: string | null;
}

// Keep the review queue small. The
// MIN_SESSIONS=2/MIN_COUNT=2 gate in term_variants.py already keeps real
// traffic to a handful of candidates per seal event, so this cap is a
// defensive backstop against a runaway mining bug, not a limit meant to bind
// in practice. FIFO once full — the OLDEST still-pending candidate is
// dropped to make room for the new one, on the same "recent evidence wins"
// logic the mining store itself uses.
export const MAX_PENDING_TERM_CANDIDATES = 20;
const MAX_STORE_REVISION = Number.MAX_SAFE_INTEGER;

function asRecord(raw: unknown): Record<string, unknown> | null {
  return typeof raw === "object" && raw !== null && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
}

function str(raw: unknown, fallback = ""): string {
  return typeof raw === "string" ? raw : fallback;
}

function strArray(raw: unknown): string[] {
  return Array.isArray(raw) ? raw.filter((v): v is string => typeof v === "string") : [];
}

function num(raw: unknown, fallback = 0): number {
  return typeof raw === "number" && Number.isFinite(raw) ? raw : fallback;
}

const KINDS: readonly TermCandidateKind[] = ["acronym", "proper_noun", "hangul"];
const SUGGESTED_ACTIONS: readonly TermCandidateSuggestedAction[] = [
  "protected_terms", "user_dictionary", "domain_glossary",
];

/** Validates the full public `term_candidate` shape; returns null for
 * anything unreadable rather than rendering a half-populated card. */
export function parseTermCandidate(raw: unknown): TermCandidate | null {
  const row = asRecord(raw);
  if (!row) return null;
  const candidateId = str(row.candidate_id);
  const canonical = str(row.canonical);
  const kind = KINDS.includes(row.kind as TermCandidateKind)
    ? (row.kind as TermCandidateKind)
    : null;
  const suggestedAction = SUGGESTED_ACTIONS.includes(
    row.suggested_action as TermCandidateSuggestedAction
  )
    ? (row.suggested_action as TermCandidateSuggestedAction)
    : null;
  if (!candidateId || !canonical || !kind || !suggestedAction) return null;
  return {
    candidate_id: candidateId,
    kind,
    canonical,
    variants: strArray(row.variants),
    count: num(row.count),
    sessions: num(row.sessions),
    samples: strArray(row.samples),
    suggested_action: suggestedAction,
    suggested_translation:
      typeof row.suggested_translation === "string" ? row.suggested_translation : null,
  };
}

/** A term the user just corrected by hand. Queued quietly (never a popup) and
 * offered in Settings > Glossary & Data. */
export interface SuggestedTerm {
  id: number;
  term: string;
  heard?: string;
}
export const MAX_SUGGESTED_TERMS = 12;

export interface TermLearningSlice {
  suggestedTerms: SuggestedTerm[];
  queueSuggestedTerm: (term: SuggestedTerm) => void;
  removeSuggestedTerm: (id: number) => void;
  pendingTermCandidates: TermCandidate[];
  /** Last authoritative candidate-store generation applied by this HUD. */
  termCandidateSnapshotRevision: number;
  /** Last generation supplied by a complete bounded snapshot (as opposed to
   * one of several one-shot candidate pushes from the same store commit). */
  termCandidateAuthoritativeSnapshotRevision: number;
  /** Server-side count before the fixed 20-card review bound. */
  termCandidateSnapshotTotal: number;
  termCandidateSnapshotTruncated: boolean;
  /**
   * candidate_id(s) currently awaiting the sidecar's ack/error for a
   * confirm/reject write. A per-id list, not one global slot (contrast
   * eomSlice's `verify.pendingId`): unlike VerifySection's one-line-at-a-time
   * flow, every pending candidate renders as its own card at once (see
   * TermCandidates in Settings), so more than one can plausibly be
   * mid-submit together.
   */
  pendingTermCandidateWrites: string[];
  /** Exact renderer request currently owed for each candidate. */
  pendingTermCandidateRequests: { [candidateId: string]: string };
  /** Exact decision paired with that request; a stale ACK for a different
   * action must not retire the card. */
  pendingTermCandidateActions: { [candidateId: string]: TermCandidateAction };
  /** A refusal never deletes the owner's proposal; it stays retryable here. */
  termCandidateWriteErrors: { [candidateId: string]: string };
  /** `term_candidate` broadcast handler — parses and enqueues (dedup by
   * candidate_id, capped). Silently ignores anything unparseable, matching
   * every other best-effort seal-time addition in this codebase. */
  applyTermCandidate: (msg: Record<string, unknown>) => void;
  /** Exact-request reconnect snapshot; malformed or older generations never
   * replace an already trustworthy queue. */
  applyTermCandidateSnapshot: (msg: Record<string, unknown>) => void;
  /**
   * The `confirm_candidate_term` payload for one decision, or null when the
   * decision cannot be sent yet: a blank domain translation or invalid explicit
   * correct spelling. The sidecar remains authoritative for durable validation.
   */
  buildConfirmCandidateRequest: (
    candidateId: string,
    action: TermCandidateAction,
    translation?: string,
    correctSpelling?: string,
  ) => Record<string, unknown> | null;
  /** Marks one candidate's accepted transport write in flight. */
  termCandidateWriteSent: (
    candidateId: string, requestId: string, action: TermCandidateAction,
  ) => void;
  /**
   * Only the exact success receipt resolves and removes a candidate. A refusal
   * retains the decision and input so it can be retried.
   */
  resolveTermCandidateWrite: (candidateId: string, requestId: string) => void;
  rejectTermCandidateWrite: (
    candidateId: string, requestId: string | undefined, error: string,
  ) => void;
}

export const createTermLearningSlice: StateCreator<AppState, [], [], TermLearningSlice> = (
  set
) => ({
  suggestedTerms: [],
  queueSuggestedTerm: (term) => set((s) => {
    if (s.suggestedTerms.some((item) => item.term === term.term && item.heard === term.heard)) return {};
    return { suggestedTerms: [...s.suggestedTerms, term].slice(-MAX_SUGGESTED_TERMS) };
  }),
  removeSuggestedTerm: (id) => set((s) => ({
    suggestedTerms: s.suggestedTerms.filter((item) => item.id !== id),
  })),
  pendingTermCandidates: [],
  pendingTermCandidateWrites: [],
  pendingTermCandidateRequests: {},
  pendingTermCandidateActions: {},
  termCandidateWriteErrors: {},
  termCandidateSnapshotRevision: -1,
  termCandidateAuthoritativeSnapshotRevision: -1,
  termCandidateSnapshotTotal: 0,
  termCandidateSnapshotTruncated: false,

  applyTermCandidate: (msg) => {
    const candidate = parseTermCandidate(msg);
    if (!candidate) return;
    const rawRevision = msg.store_revision;
    const revision = rawRevision === undefined
      ? null
      : (Number.isSafeInteger(rawRevision) && Number(rawRevision) >= 0
        ? Number(rawRevision)
        : null);
    if (rawRevision !== undefined && revision === null) return;
    set((s) => {
      if (revision !== null && revision < s.termCandidateSnapshotRevision) return {};
      // One store commit can emit several one-shot candidates. A reconnect
      // snapshot for that same revision already contains the authoritative
      // hot prefix and order; a delayed push must not move an existing card to
      // the tail or insert a server-truncated card by evicting a hotter one.
      // Before any snapshot, equal-revision pushes must remain admissible so a
      // multi-candidate seal event is not collapsed to its first card.
      if (
        revision !== null
        && revision <= s.termCandidateAuthoritativeSnapshotRevision
      ) return {};
      // Re-broadcast of an id already queued (not expected today — the
      // sidecar only pushes a candidate once, the call it "newly qualified"
      // — but a duplicate must update in place, never duplicate the card).
      const withoutDup = s.pendingTermCandidates.filter(
        (c) => c.candidate_id !== candidate.candidate_id
      );
      const overflow = withoutDup.length + 1 - MAX_PENDING_TERM_CANDIDATES;
      const bounded = overflow > 0 ? withoutDup.slice(overflow) : withoutDup;
      const pendingTermCandidates = [...bounded, candidate];
      const retained = new Set(pendingTermCandidates.map((item) => item.candidate_id));
      return {
        pendingTermCandidates,
        termCandidateSnapshotRevision: revision === null
          ? s.termCandidateSnapshotRevision
          : Math.max(s.termCandidateSnapshotRevision, revision),
        termCandidateSnapshotTotal: Math.max(
          s.termCandidateSnapshotTotal,
          pendingTermCandidates.length,
        ),
        pendingTermCandidateWrites: s.pendingTermCandidateWrites.filter((id) => retained.has(id)),
        pendingTermCandidateRequests: Object.fromEntries(
          Object.entries(s.pendingTermCandidateRequests).filter(([id]) => retained.has(id)),
        ),
        pendingTermCandidateActions: Object.fromEntries(
          Object.entries(s.pendingTermCandidateActions).filter(([id]) => retained.has(id)),
        ),
        termCandidateWriteErrors: Object.fromEntries(
          Object.entries(s.termCandidateWriteErrors).filter(([id]) => retained.has(id)),
        ),
      };
    });
  },

  applyTermCandidateSnapshot: (msg) => {
    const revision = msg.store_revision;
    const total = msg.total_pending;
    const rows = msg.candidates;
    const truncated = msg.truncated;
    if (
      !Number.isSafeInteger(revision)
      || Number(revision) < 0
      || Number(revision) > MAX_STORE_REVISION
      || !Number.isSafeInteger(total)
      || Number(total) < 0
      || !Array.isArray(rows)
      || rows.length > MAX_PENDING_TERM_CANDIDATES
      || Number(total) < rows.length
      || typeof truncated !== "boolean"
      || truncated !== (Number(total) > rows.length)
    ) return;
    const candidates: TermCandidate[] = [];
    const ids = new Set<string>();
    for (const row of rows) {
      const candidate = parseTermCandidate(row);
      if (!candidate || ids.has(candidate.candidate_id)) return;
      ids.add(candidate.candidate_id);
      candidates.push(candidate);
    }
    set((s) => {
      if (Number(revision) < s.termCandidateSnapshotRevision) return {};
      const retained = ids;
      return {
        pendingTermCandidates: candidates,
        termCandidateSnapshotRevision: Number(revision),
        termCandidateAuthoritativeSnapshotRevision: Number(revision),
        termCandidateSnapshotTotal: Number(total),
        termCandidateSnapshotTruncated: truncated,
        pendingTermCandidateWrites: s.pendingTermCandidateWrites.filter((id) => retained.has(id)),
        pendingTermCandidateRequests: Object.fromEntries(
          Object.entries(s.pendingTermCandidateRequests).filter(([id]) => retained.has(id)),
        ),
        pendingTermCandidateActions: Object.fromEntries(
          Object.entries(s.pendingTermCandidateActions).filter(([id]) => retained.has(id)),
        ),
        termCandidateWriteErrors: Object.fromEntries(
          Object.entries(s.termCandidateWriteErrors).filter(([id]) => retained.has(id)),
        ),
      };
    });
  },

  buildConfirmCandidateRequest: (candidateId, action, translation, correctSpelling) => {
    const payload: Record<string, unknown> = {
      type: "confirm_candidate_term",
      candidate_id: candidateId,
      action,
    };
    if (action === "user_dictionary" && correctSpelling !== undefined) {
      if (correctSpellingIssue(correctSpelling)) return null;
      payload.correct_spelling = correctSpelling.normalize("NFC").trim();
    }
    if (action === "domain_glossary") {
      const trimmed = (translation ?? "").trim();
      // Blocked here rather than sent-and-refused: term_variants.
      // confirm_candidate raises for exactly this (an empty/missing
      // translation), and catching it client-side means the user can just
      // switch to user_dictionary/reject instead of spending a round trip to
      // be told what this function already knew.
      if (!trimmed) return null;
      payload.translation = trimmed;
    }
    return payload;
  },

  termCandidateWriteSent: (candidateId, requestId, action) =>
    set((s) => ({
      pendingTermCandidateWrites: s.pendingTermCandidateWrites.includes(candidateId)
        ? s.pendingTermCandidateWrites
        : [...s.pendingTermCandidateWrites, candidateId],
      pendingTermCandidateRequests: {
        ...s.pendingTermCandidateRequests,
        [candidateId]: requestId,
      },
      pendingTermCandidateActions: {
        ...s.pendingTermCandidateActions,
        [candidateId]: action,
      },
      termCandidateWriteErrors: Object.fromEntries(
        Object.entries(s.termCandidateWriteErrors).filter(([id]) => id !== candidateId),
      ),
    })),

  resolveTermCandidateWrite: (candidateId, requestId) =>
    set((s) => {
      if (s.pendingTermCandidateRequests[candidateId] !== requestId) return {};
      return {
        pendingTermCandidates: s.pendingTermCandidates.filter(
          (c) => c.candidate_id !== candidateId
        ),
        pendingTermCandidateWrites: s.pendingTermCandidateWrites.filter(
          (id) => id !== candidateId
        ),
        pendingTermCandidateRequests: Object.fromEntries(
          Object.entries(s.pendingTermCandidateRequests).filter(([id]) => id !== candidateId),
        ),
        pendingTermCandidateActions: Object.fromEntries(
          Object.entries(s.pendingTermCandidateActions).filter(([id]) => id !== candidateId),
        ),
        termCandidateWriteErrors: Object.fromEntries(
          Object.entries(s.termCandidateWriteErrors).filter(([id]) => id !== candidateId),
        ),
      };
    }),

  rejectTermCandidateWrite: (candidateId, requestId, error) =>
    set((s) => {
      if (
        requestId !== undefined
        && s.pendingTermCandidateRequests[candidateId] !== requestId
      ) return {};
      const requests = Object.fromEntries(
        Object.entries(s.pendingTermCandidateRequests).filter(([id]) => id !== candidateId),
      );
      const actions = Object.fromEntries(
        Object.entries(s.pendingTermCandidateActions).filter(([id]) => id !== candidateId),
      );
      return {
        pendingTermCandidateWrites: s.pendingTermCandidateWrites.filter(
          (id) => id !== candidateId
        ),
        pendingTermCandidateRequests: requests,
        pendingTermCandidateActions: actions,
        termCandidateWriteErrors: { ...s.termCandidateWriteErrors, [candidateId]: error },
      };
    }),
});
