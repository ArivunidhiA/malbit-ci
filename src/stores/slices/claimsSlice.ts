import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import {
  type ClaimVerdict,
  type ReviewClaim,
  type ReviewSpan,
  exportable,
} from "../../lib/claimReview";
import { formatClock } from "../../lib/transcript";

// P2 — cited claims, review state.
//
// The sidecar owns verification (sidecar/citations.py) and computes the export
// gate itself, "so no caller can export a claim by asserting it is verified".
// This slice therefore stores the sidecar's answer and adds exactly one thing
// on top: the reviewer's verdict.
//
// The composition is deliberately one-way. A reviewer may REJECT a claim whose
// checks passed — the checks are surface-level and cannot tell whether a claim
// is a fair summary. A reviewer may NOT accept a claim whose citations do not
// exist: accepting only ever subtracts from the sidecar's gate, never adds to
// it. `exportableClaims` is written so there is no code path where a click
// promotes an unverifiable claim into an exported document that then looks
// sourced.
//
// Nothing here is persisted. Verdicts are review state for the session in
// front of you; the claims themselves are re-derived from the session's own
// utterance manifest on every read, which stays the authority.

export interface ClaimEvidence extends ReviewSpan {
  utterance_id?: string | null;
}

/** A claim as it arrives on the wire, plus the local reviewer verdict. */
export interface ClaimView extends ReviewClaim {
  evidence: ClaimEvidence[];
  depends_on: string[];
  /** review_priority as the sidecar computed it (P2.005 — shown, not hidden). */
  priority?: number;
  schema?: number;
  /**
   * Set when the reviewer edited this claim's text. The edit invalidates the
   * sidecar's verification, because the checks are about THIS text against
   * THIS evidence — most sharply, whether every number the claim asserts
   * appears in the cited audio. Re-exporting on the strength of a verdict
   * earned by the pre-edit wording would turn the edit box into a laundry
   * for unverifiable claims, which is precisely what P2.008 forbids.
   */
  edited?: boolean;
}

export type ClaimStatusLevel = "verified" | "failed" | "unchecked";

export interface ClaimStatus {
  level: ClaimStatusLevel;
  label: string;
}

/**
 * How a claim's citations stand right now.
 *
 * The `unchecked` level exists because `claims_extract` returns candidates
 * that have not been through `verify_all` at all: they carry `verified:false`
 * with an empty failure list. Rendering those as "unverified" with no reason
 * would read as "the checks found something", and rendering them as verified
 * would be a lie. Neither is acceptable, so it is its own state.
 */
export function claimStatus(claim: ClaimView): ClaimStatus {
  if (claim.verified) return { level: "verified", label: "Citations check out" };
  if (claim.failures.length === 0) {
    return { level: "unchecked", label: "Citations not checked yet" };
  }
  return { level: "failed", label: "Citations do not check out" };
}

/** One evidence span, as a reader-facing "go listen here". */
export function formatSpan(span: ClaimEvidence): string {
  return `${span.channel} ${formatClock(span.audio_start)}` +
    `–${formatClock(span.audio_end)}`;
}

/**
 * The reviewed summary — mirrors citations.render_summary, minus anything the
 * reviewer rejected.
 *
 * Every line carries its timestamps, because being able to go listen to the
 * exact seconds is the entire value of the feature; a claim rendered without
 * them is just an unsourced sentence again.
 */
export function renderReviewedSummary(claims: ClaimView[]): string {
  if (claims.length === 0) return "# Summary\n\n_No verified claims._\n";
  const lines = ["# Summary", ""];
  for (const claim of claims) {
    const cites = claim.evidence.map(formatSpan).join(", ");
    lines.push(`- ${claim.text.trim()}  \n  _[${cites}]_`);
  }
  return lines.join("\n") + "\n";
}

// --------------------------------------------------------------------------
// Tolerant parsing. A malformed row is dropped, never fatal.
// --------------------------------------------------------------------------

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

function parseSpan(raw: unknown): ClaimEvidence | null {
  if (!isObject(raw)) return null;
  return {
    channel: typeof raw.channel === "string" ? raw.channel : "mic",
    audio_start: typeof raw.audio_start === "number" ? raw.audio_start : 0,
    audio_end: typeof raw.audio_end === "number" ? raw.audio_end : 0,
    text: typeof raw.text === "string" ? raw.text : "",
    utterance_id: typeof raw.utterance_id === "string" ? raw.utterance_id : null,
  };
}

export function parseClaim(raw: unknown): ClaimView | null {
  if (!isObject(raw)) return null;
  const claimId = typeof raw.claim_id === "string" ? raw.claim_id : "";
  if (!claimId) return null;
  return {
    claim_id: claimId,
    text: typeof raw.text === "string" ? raw.text : "",
    evidence: Array.isArray(raw.evidence)
      ? raw.evidence.flatMap((span) => {
          const parsed = parseSpan(span);
          return parsed ? [parsed] : [];
        })
      : [],
    depends_on: Array.isArray(raw.depends_on)
      ? raw.depends_on.filter((d): d is string => typeof d === "string")
      : [],
    // Anything that is not literally `true` is not verified. An older or
    // partial sidecar must fail closed here, not open.
    verified: raw.verified === true,
    failures: Array.isArray(raw.failures)
      ? raw.failures.filter((f): f is string => typeof f === "string")
      : [],
    verdict: "unreviewed",
    priority: typeof raw.priority === "number" ? raw.priority : undefined,
    schema: typeof raw.schema === "number" ? raw.schema : undefined,
  };
}

/** True when a re-read changed what the reviewer would actually be reading. */
function claimChanged(before: ClaimView, after: ClaimView): boolean {
  if (before.text !== after.text) return true;
  if (before.evidence.length !== after.evidence.length) return true;
  return before.evidence.some((span, i) => {
    const next = after.evidence[i];
    return span.channel !== next.channel ||
      span.audio_start !== next.audio_start ||
      span.audio_end !== next.audio_end;
  });
}

export interface ClaimsSlice {
  claims: ClaimView[];
  /** The session the current queue was derived from, as the sidecar resolved it. */
  claimsSessionDir: string | null;
  /** P2.003: true when the candidate cap bit, so the queue is a prefix. */
  claimsAtCap: boolean;
  /**
   * Claim ids the SIDECAR computed as exportable, or null if this set has not
   * been verified there. Never derived on this side.
   */
  claimsGate: string[] | null;
  claimsPending: boolean;
  claimsError: string | null;

  setClaimsPending: (pending: boolean) => void;
  /** Absorb a claims_candidates / claims_state / claims_verified broadcast. */
  applyClaimsMessage: (msg: Record<string, unknown>) => void;
  setClaimVerdict: (claimId: string, verdict: ClaimVerdict) => void;
  /**
   * P2.006's edit path. Rewriting a claim clears its verdict AND drops it
   * from the sidecar's gate, so it cannot be exported until `claims_verify`
   * has passed on the NEW text.
   */
  editClaim: (claimId: string, text: string) => void;
  /** The edited claims that still need re-verification. */
  claimsNeedingRecheck: () => ClaimView[];
  /** Payload for a `claims_verify` covering the edited claims. */
  buildRecheckRequest: () => Record<string, unknown> | null;
  claimsFailed: (message: string) => void;
  /** Verified by the sidecar AND not rejected by the reviewer. Nothing else. */
  exportableClaims: () => ClaimView[];
  claimsSummaryMarkdown: () => string;
}

export const createClaimsSlice: StateCreator<AppState, [], [], ClaimsSlice> = (
  set,
  get,
) => ({
  claims: [],
  claimsSessionDir: null,
  claimsAtCap: false,
  claimsGate: null,
  claimsPending: false,
  claimsError: null,

  setClaimsPending: (pending) => set({ claimsPending: pending }),

  applyClaimsMessage: (msg) => {
    const incoming = Array.isArray(msg.claims)
      ? msg.claims.flatMap((raw) => {
          const parsed = parseClaim(raw);
          return parsed ? [parsed] : [];
        })
      : [];

    // Carry verdicts across a re-read, but ONLY where the claim a reviewer
    // decided on is still the claim in front of them. If the text or the
    // cited spans moved, the old verdict was about something else and
    // silently reapplying it would launder a decision nobody made.
    const previous = new Map(get().claims.map((c) => [c.claim_id, c]));
    const claims = incoming.map((claim) => {
      const before = previous.get(claim.claim_id);
      if (!before || before.verdict === "unreviewed") return claim;
      return claimChanged(before, claim)
        ? claim
        : { ...claim, verdict: before.verdict };
    });

    set({
      claims,
      claimsSessionDir:
        typeof msg.session_dir === "string" ? msg.session_dir : null,
      claimsAtCap: msg.at_candidate_cap === true,
      claimsGate: Array.isArray(msg.exportable)
        ? msg.exportable.filter((id): id is string => typeof id === "string")
        : null,
      claimsPending: false,
      claimsError: null,
    });
  },

  setClaimVerdict: (claimId, verdict) =>
    set((state) => ({
      claims: state.claims.map((claim) =>
        claim.claim_id === claimId ? { ...claim, verdict } : claim,
      ),
    })),

  claimsFailed: (message) =>
    set({ claimsError: message, claimsPending: false }),

  exportableClaims: () => {
    const { claims, claimsGate } = get();
    // No gate means this set was never verified by the sidecar. Falling back
    // to the claims' own `verified` flag here would reintroduce exactly the
    // bypass P2.008 exists to close, so nothing is exportable instead.
    if (claimsGate === null) return [];
    const gate = new Set(claimsGate);
    // An edited claim is out until the sidecar re-verifies the new text.
    // Checking this here rather than only in the UI keeps the rule in the
    // one place the export actually reads.
    // The review rule itself stays in lib/claimReview so there is one
    // definition of it; this only intersects that answer with the sidecar's.
    const reviewed = new Set(exportable(claims).map((c) => c.claim_id));
    return claims.filter(
      (claim) =>
        !claim.edited &&
        reviewed.has(claim.claim_id) &&
        gate.has(claim.claim_id),
    );
  },

  editClaim: (claimId, text) =>
    set((state) => ({
      claims: state.claims.map((claim) =>
        claim.claim_id === claimId
          ? {
              ...claim,
              text,
              edited: true,
              // The old verdict and the old verification both described the
              // old wording. Neither survives the edit.
              verdict: "unreviewed" as ClaimVerdict,
              verified: false,
              failures: [],
            }
          : claim,
      ),
      // Drop it from the sidecar's gate too, so a stale gate cannot keep an
      // edited claim exportable.
      claimsGate:
        state.claimsGate === null
          ? null
          : state.claimsGate.filter((id) => id !== claimId),
    })),

  claimsNeedingRecheck: () => get().claims.filter((claim) => claim.edited),

  buildRecheckRequest: () => {
    const pending = get().claimsNeedingRecheck();
    if (pending.length === 0) return null;
    return {
      type: "claims_verify",
      claims: pending.map((claim) => ({
        claim_id: claim.claim_id,
        text: claim.text,
        evidence: claim.evidence,
        depends_on: claim.depends_on,
      })),
    };
  },

  claimsSummaryMarkdown: () => renderReviewedSummary(get().exportableClaims()),
});
