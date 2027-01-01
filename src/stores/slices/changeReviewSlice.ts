import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import type { CitedClaim } from "../../lib/chatAnswer";
import { parseClaim } from "../../lib/chatAnswer";

// P6 — change review: "three weeks ago you recorded 5 sccm; today someone
// said 3 sccm — are these the same thing?"
//
// sidecar/change_review.py is built around not being the dangerous version of
// that feature, and this slice inherits the same two rules:
//
// * A DETECTION IS A CANDIDATE, NEVER A FACT. Nothing here marks a candidate
//   confirmed. `status` is only ever taken from a payload the sidecar sent,
//   and the sidecar only produces "confirmed" out of `confirm_candidate`,
//   which requires a named human. There is deliberately no local optimistic
//   update: an amendment that appears applied before the append-only event
//   exists is exactly the automatic supersession P6.004 forbids, and it would
//   look identical on screen to a real one.
//
// * THE SCOPE IS THE USER'S. `ReviewScope` has no "all sessions" value, and
//   an empty scope raises rather than starting a global scan (P6.001). So
//   `buildScanRequest` returns null on an empty scope, and there is no action
//   that fills the scope in on the user's behalf.
//
// One more, from `_check_identity`: a confirmer must be a PERSON. "system",
// "auto", "unknown", "-" and friends are rejected by the sidecar, and they
// are rejected here too so the user finds out while they are typing rather
// than after they press the button on a supersession.

/** change_review.ItemFacts. */
export interface ItemFacts {
  item_id: string;
  session_id: string;
  entity: string;
  attribute: string;
  value: string;
  state: string;
  effective_time: number;
  claim: CitedClaim | null;
}

/** change_review.MatchResult — per-axis, so a reviewer can see WHY. */
export interface MatchResult {
  matched: boolean;
  entity: boolean;
  attribute: boolean;
  newer: boolean;
  changed: boolean;
  reasons: string[];
}

/** change_review.ChangeCandidate. A PROPOSAL. Nothing has been amended. */
export interface ChangeCandidate {
  candidate_id: string;
  status: string;
  confirmed_by: string | null;
  confirmed_at: number | null;
  rejection_reason: string | null;
  old: ItemFacts;
  new: ItemFacts;
  match: MatchResult;
}

/** One row of change_review.project_items — what amendments actually did. */
export interface ProjectedItem {
  status: string;
  superseded_by: string | null;
  confirmed_by: string | null;
  item: ItemFacts;
}

export interface ReviewScope {
  sessionIds: string[];
  /** The narrow case: the user pointed at specific earlier decisions. */
  priorItemIds: string[];
  label: string;
}

export const emptyReviewScope = (): ReviewScope => ({
  sessionIds: [],
  priorItemIds: [],
  label: "",
});

export function reviewScopeIsEmpty(scope: ReviewScope): boolean {
  return scope.sessionIds.length === 0 && scope.priorItemIds.length === 0;
}

// Mirrors change_review._NON_IDENTITIES. Kept in sync deliberately rather
// than guessed at: the sidecar is the authority and will refuse these anyway,
// but a user who only finds out after clicking "Confirm" on a supersession
// learns that the button is unreliable.
const NON_IDENTITIES = new Set([
  "", "local_user", "localuser", "unknown", "system", "auto", "automatic",
  "malbit", "none", "null", "-",
]);

/** Why this name cannot stand as a human confirmer, or null. */
export function confirmerProblem(name: string): string | null {
  const trimmed = (name || "").trim();
  if (!trimmed) return "A supersession has to be confirmed by a named person.";
  if (NON_IDENTITIES.has(trimmed.toLowerCase())) {
    return `“${trimmed}” is not a person. Use the name of whoever is confirming.`;
  }
  return null;
}

/** Human-readable reason the matcher did NOT propose a pair. */
export function explainMatchReason(reason: string): string {
  switch (reason) {
    case "entity_mismatch":
      return "These name different things.";
    case "attribute_mismatch":
      return "These describe different attributes.";
    case "not_newer":
      return "The newer record is not actually later — same moment, restated.";
    case "no_delta":
      return "The value and state are unchanged, so nothing was revised.";
    default:
      return reason;
  }
}

function asRecord(raw: unknown): Record<string, unknown> | null {
  return typeof raw === "object" && raw !== null && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
}

function str(raw: unknown, fallback = ""): string {
  return typeof raw === "string" ? raw : fallback;
}

function num(raw: unknown): number {
  return typeof raw === "number" && Number.isFinite(raw) ? raw : 0;
}

export function parseItemFacts(raw: unknown): ItemFacts | null {
  const row = asRecord(raw);
  if (!row) return null;
  const itemId = str(row.item_id);
  if (!itemId) return null;
  return {
    item_id: itemId,
    session_id: str(row.session_id),
    entity: str(row.entity),
    attribute: str(row.attribute),
    value: str(row.value),
    state: str(row.state, "open"),
    effective_time: num(row.effective_time),
    claim: row.claim ? parseClaim(row.claim) : null,
  };
}

export function parseCandidate(raw: unknown): ChangeCandidate | null {
  const row = asRecord(raw);
  if (!row) return null;
  const candidateId = str(row.candidate_id);
  const oldItem = parseItemFacts(row.old);
  const newItem = parseItemFacts(row.new);
  if (!candidateId || !oldItem || !newItem) return null;
  const match = asRecord(row.match) ?? {};
  return {
    candidate_id: candidateId,
    // Default "candidate", never "confirmed": an unreadable status must not
    // be able to make an unconfirmed relation look applied.
    status: str(row.status, "candidate"),
    confirmed_by: typeof row.confirmed_by === "string" ? row.confirmed_by : null,
    confirmed_at:
      typeof row.confirmed_at === "number" && Number.isFinite(row.confirmed_at)
        ? row.confirmed_at
        : null,
    rejection_reason:
      typeof row.rejection_reason === "string" ? row.rejection_reason : null,
    old: oldItem,
    new: newItem,
    match: {
      matched: match.matched === true,
      entity: match.entity === true,
      attribute: match.attribute === true,
      newer: match.newer === true,
      changed: match.changed === true,
      reasons: Array.isArray(match.reasons)
        ? match.reasons.filter((r): r is string => typeof r === "string")
        : [],
    },
  };
}

export interface ChangeReviewSlice {
  reviewScope: ReviewScope;
  /** The prior records the user chose to review against. */
  priorItems: ItemFacts[];
  /** The new statements to compare them with. */
  newFacts: ItemFacts[];
  candidates: ChangeCandidate[];
  /** candidate_id -> the sidecar's rendered side-by-side (P6.003). */
  comparisons: Record<string, string>;
  /** item_id -> what confirmed amendments actually did to it (P6.004). */
  projection: Record<string, ProjectedItem>;
  /** The session folder the amendment log lives in. */
  reviewSessionDir: string | null;
  /** The named human who will be recorded on any confirmation. */
  confirmerName: string;
  /** The candidate the user has opened for a decision. */
  openCandidateId: string | null;
  reviewPending: boolean;
  reviewError: string | null;
  /** The last recorded verdict, for an honest post-click confirmation. */
  lastVerdict: { candidate_id: string; kind: string; event_id: string } | null;

  setReviewScope: (scope: ReviewScope) => void;
  toggleReviewSession: (sessionId: string) => void;
  togglePriorItem: (itemId: string) => void;
  setPriorItems: (items: ItemFacts[]) => void;
  setNewFacts: (items: ItemFacts[]) => void;
  setConfirmerName: (name: string) => void;
  setOpenCandidate: (candidateId: string | null) => void;
  /** Why a scan cannot run, or null. */
  scanBlockedReason: () => string | null;
  /** The `change_review_scan` payload, or null when it must not be sent. */
  buildScanRequest: (sessionDir?: string | null) => Record<string, unknown> | null;
  /**
   * The `change_review_confirm` payload for one candidate, or null when the
   * confirmer is not a named person.
   */
  buildVerdictRequest: (
    candidateId: string,
    verdict: "confirm" | "reject",
    reason?: string,
  ) => Record<string, unknown> | null;
  reviewStarted: () => void;
  applyChangeCandidates: (msg: unknown) => void;
  applyChangeVerdict: (msg: unknown) => void;
  reviewFailed: (message: string) => void;
}

export const createChangeReviewSlice: StateCreator<
  AppState,
  [],
  [],
  ChangeReviewSlice
> = (set, get) => ({
  reviewScope: emptyReviewScope(),
  priorItems: [],
  newFacts: [],
  candidates: [],
  comparisons: {},
  projection: {},
  reviewSessionDir: null,
  confirmerName: "",
  openCandidateId: null,
  reviewPending: false,
  reviewError: null,
  lastVerdict: null,

  setReviewScope: (scope) => set({ reviewScope: scope }),

  toggleReviewSession: (sessionId) =>
    set((state) => {
      const has = state.reviewScope.sessionIds.includes(sessionId);
      return {
        reviewScope: {
          ...state.reviewScope,
          sessionIds: has
            ? state.reviewScope.sessionIds.filter((id) => id !== sessionId)
            : [...state.reviewScope.sessionIds, sessionId],
        },
      };
    }),

  // Picking specific prior items is the TIGHTER statement of intent and the
  // sidecar's `ReviewScope.allows` lets it win outright — selecting three
  // decisions must not also drag in their whole meetings.
  togglePriorItem: (itemId) =>
    set((state) => {
      const has = state.reviewScope.priorItemIds.includes(itemId);
      return {
        reviewScope: {
          ...state.reviewScope,
          priorItemIds: has
            ? state.reviewScope.priorItemIds.filter((id) => id !== itemId)
            : [...state.reviewScope.priorItemIds, itemId],
        },
      };
    }),

  setPriorItems: (items) => set({ priorItems: items }),
  setNewFacts: (items) => set({ newFacts: items }),
  setConfirmerName: (name) => set({ confirmerName: name }),
  setOpenCandidate: (candidateId) => set({ openCandidateId: candidateId }),

  scanBlockedReason: () => {
    const { reviewScope, priorItems, newFacts } = get();
    if (reviewScopeIsEmpty(reviewScope)) {
      return "Pick the meetings or the prior decisions to review. " +
        "There is no whole-archive scan.";
    }
    if (priorItems.length === 0) return "No prior records selected to compare against.";
    if (newFacts.length === 0) return "No new statements to compare.";
    return null;
  },

  buildScanRequest: (sessionDir) => {
    const state = get();
    if (state.scanBlockedReason() !== null) return null;
    const payload: Record<string, unknown> = {
      type: "change_review_scan",
      session_ids: state.reviewScope.sessionIds,
      prior_item_ids: state.reviewScope.priorItemIds,
      label: state.reviewScope.label,
      prior_items: state.priorItems.map(serializeItem),
      new_facts: state.newFacts.map(serializeItem),
    };
    const dir = sessionDir ?? state.reviewSessionDir;
    if (dir) payload.session_dir = dir;
    return payload;
  },

  // The two items are sent and the sidecar RECOMPUTES the match from them —
  // it never takes a `match` off the wire. So this payload deliberately does
  // not carry one: a client-asserted relation is precisely the automatic
  // supersession P6.004 exists to prevent.
  buildVerdictRequest: (candidateId, verdict, reason = "") => {
    const state = get();
    const candidate = state.candidates.find((c) => c.candidate_id === candidateId);
    if (!candidate) return null;
    if (confirmerProblem(state.confirmerName) !== null) return null;
    const name = state.confirmerName.trim();
    const payload: Record<string, unknown> = {
      type: "change_review_confirm",
      old: serializeItem(candidate.old),
      new: serializeItem(candidate.new),
    };
    if (state.reviewSessionDir) payload.session_dir = state.reviewSessionDir;
    if (verdict === "reject") {
      payload.reject = true;
      payload.rejected_by = name;
      payload.reason = reason;
    } else {
      payload.confirmed_by = name;
    }
    return payload;
  },

  reviewStarted: () => set({ reviewPending: true, reviewError: null }),

  applyChangeCandidates: (msg) => {
    const row = asRecord(msg) ?? {};
    const comparisons: Record<string, string> = {};
    const rawComparisons = asRecord(row.comparisons) ?? {};
    for (const [key, value] of Object.entries(rawComparisons)) {
      if (typeof value === "string") comparisons[key] = value;
    }
    const projection: Record<string, ProjectedItem> = {};
    const rawProjection = asRecord(row.projection) ?? {};
    for (const [itemId, value] of Object.entries(rawProjection)) {
      const entry = asRecord(value);
      if (!entry) continue;
      const item = parseItemFacts(entry.item);
      if (!item) continue;
      projection[itemId] = {
        // Same fail-safe direction as `parseCandidate`: an unreadable status
        // reads as "current", never as "superseded". Nothing is superseded
        // unless a confirmed amendment says so.
        status: str(entry.status, "current"),
        superseded_by:
          typeof entry.superseded_by === "string" ? entry.superseded_by : null,
        confirmed_by:
          typeof entry.confirmed_by === "string" ? entry.confirmed_by : null,
        item,
      };
    }
    set({
      reviewPending: false,
      reviewError: null,
      reviewSessionDir: typeof row.session_dir === "string"
        ? row.session_dir
        : get().reviewSessionDir,
      candidates: Array.isArray(row.candidates)
        ? row.candidates
            .map(parseCandidate)
            .filter((c): c is ChangeCandidate => c !== null)
        : [],
      comparisons,
      projection,
    });
  },

  /**
   * A human's verdict came back as a durable append-only event.
   *
   * The candidate's status is taken from the ACK's own candidate object, not
   * set locally — the sidecar is the only thing that can say "confirmed", and
   * it only says it after `confirm_candidate` accepted a named human and the
   * event reached the log. Until this arrives, the UI still shows a candidate.
   */
  applyChangeVerdict: (msg) => {
    const row = asRecord(msg) ?? {};
    const candidate = parseCandidate(row.candidate);
    const candidateId = str(row.candidate_id, candidate?.candidate_id ?? "");
    if (!candidateId) return;
    set((state) => ({
      reviewPending: false,
      reviewError: null,
      candidates: candidate
        ? state.candidates.map((c) =>
            c.candidate_id === candidateId ? candidate : c)
        : state.candidates,
      openCandidateId:
        state.openCandidateId === candidateId ? null : state.openCandidateId,
      lastVerdict: {
        candidate_id: candidateId,
        kind: str(row.kind),
        event_id: str(row.event_id),
      },
    }));
  },

  reviewFailed: (message) =>
    set({ reviewPending: false, reviewError: message }),
});

/** ItemFacts as the sidecar's `_item_facts_from_dict` expects it. */
export function serializeItem(item: ItemFacts): Record<string, unknown> {
  return {
    item_id: item.item_id,
    session_id: item.session_id,
    entity: item.entity,
    attribute: item.attribute,
    value: item.value,
    state: item.state,
    effective_time: item.effective_time,
    claim: item.claim
      ? {
          claim_id: item.claim.claim_id,
          text: item.claim.text,
          evidence: item.claim.evidence.map((span) => ({
            channel: span.channel,
            audio_start: span.audio_start,
            audio_end: span.audio_end,
            utterance_id: span.utterance_id,
            text: span.text,
          })),
          verified: item.claim.verified,
          failures: item.claim.failures,
        }
      : null,
  };
}
