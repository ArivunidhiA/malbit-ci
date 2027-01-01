// P2.006 — the claim review surface's logic.
//
// Reviewer attention is the scarcest resource in this feature. A queue that
// shows 200 claims in arbitrary order gets abandoned after ten, and then
// nothing is reviewed at all — which is strictly worse than not having the
// feature, because the summary now carries an implicit "someone looked at
// this" that nobody did.
//
// So the ordering rules live here, as pure functions, mirroring the sidecar's
// review_priority (sidecar/citations.py). The two must agree; the sidecar owns
// the authoritative order and this exists so the UI can re-sort locally after
// a decision without a round trip.

export type ClaimVerdict = "unreviewed" | "accepted" | "rejected";

export interface ReviewSpan {
  channel: string;
  audio_start: number;
  audio_end: number;
  text: string;
}

export interface ReviewClaim {
  claim_id: string;
  text: string;
  evidence: ReviewSpan[];
  verified: boolean;
  failures: string[];
  verdict: ClaimVerdict;
}

const NUMBER_RE = /\d+(?:[.,]\d+)*/;

/** Mirrors sidecar citations.review_priority. Higher = review sooner. */
export function reviewPriority(claim: ReviewClaim): number {
  let score = 0;
  if (!claim.verified) score += 100;
  score += 10 * claim.failures.length;
  if (NUMBER_RE.test(claim.text)) score += 5;
  score += 2 * Math.max(0, claim.evidence.length - 1);
  return score;
}

/**
 * Ordering for the review queue.
 *
 * Already-decided claims sink to the bottom rather than disappearing: a
 * reviewer needs to be able to see and undo what they just did, and a claim
 * that vanishes on click makes a misclick unrecoverable.
 */
export function reviewQueue(claims: ReviewClaim[]): ReviewClaim[] {
  return [...claims].sort((a, b) => {
    const decided = Number(a.verdict !== "unreviewed") -
      Number(b.verdict !== "unreviewed");
    if (decided !== 0) return decided;
    const priority = reviewPriority(b) - reviewPriority(a);
    if (priority !== 0) return priority;
    return a.claim_id.localeCompare(b.claim_id);
  });
}

/** Human-readable reason a claim failed its citation checks. */
export function explainFailure(failure: string): string {
  if (failure.startsWith("number_not_in_evidence:")) {
    const value = failure.split(":")[1];
    return `The number ${value} does not appear in the cited audio.`;
  }
  if (failure === "no_evidence") return "No audio was cited for this claim.";
  if (failure.includes("outside_recording")) {
    return "The citation points past the end of the recording.";
  }
  if (failure.includes("reversed_span")) return "The cited span runs backwards.";
  if (failure.includes("empty_span")) return "The cited span has no duration.";
  if (failure.includes("no_text")) return "The cited span has no transcript.";
  if (failure.includes("negative_start")) {
    return "The citation starts before the recording does.";
  }
  if (failure.startsWith("unverified_dependency:")) {
    return `Rests on ${failure.split(":")[1]}, which did not check out.`;
  }
  if (failure.startsWith("missing_dependency:")) {
    return `Rests on ${failure.split(":")[1]}, which does not exist.`;
  }
  return failure;
}

/**
 * What may be exported after review.
 *
 * A reviewer can REJECT a claim the checks passed — human judgment overrides
 * a green machine check, since the checks are deliberately surface-level and
 * cannot tell whether a claim is a fair summary. The reverse is not allowed:
 * accepting cannot rescue a claim whose citations do not exist, because that
 * would let a tired reviewer click an unverifiable claim into a document that
 * then looks sourced.
 */
export function exportable(claims: ReviewClaim[]): ReviewClaim[] {
  return claims.filter((c) => c.verified && c.verdict !== "rejected");
}

export function reviewProgress(claims: ReviewClaim[]): {
  decided: number;
  total: number;
  remaining: number;
} {
  const total = claims.length;
  const decided = claims.filter((c) => c.verdict !== "unreviewed").length;
  return { decided, total, remaining: total - decided };
}
