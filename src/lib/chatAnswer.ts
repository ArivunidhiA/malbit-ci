// Parse the cited chat wire payload before it enters the store.
// Reject uncheckable evidence and preserve abstention as an explicit outcome.

/** One stretch of recorded audio, mirroring citations.EvidenceSpan. */
export interface CitedSpan {
  channel: string;
  audio_start: number;
  audio_end: number;
  utterance_id: string | null;
  text: string;
  speaker?: string;
  session_id?: string;
  /** The quoted source text came from the owner's correction overlay and may
   * not occur in the immutable raw transcript.txt. */
  correction_applied?: boolean;
  source_type?: "meeting" | "document" | "meeting_memory";
  source_id?: string;
  source_title?: string;
  source_hash?: string;
  segment_id?: string;
  locator?: Record<string, unknown>;
  /** Exact source lineage for a cross-meeting memory row. */
  program?: string | null;
  meeting_date?: string;
  kind?: string;
  who?: string;
  headline?: string;
  source_line_ids?: number[];
}

/** One clause of an answer, mirroring citations.Claim. */
export interface CitedClaim {
  claim_id: string;
  text: string;
  evidence: CitedSpan[];
  verified: boolean;
  failures: string[];
}

/** One retrieved passage the model was allowed to see. */
export interface ChatPassage {
  passage_id: string;
  session_id: string;
  score: number;
  span: CitedSpan | null;
}

/** The scope a question actually ran against. Displayed, never inferred. */
export interface ChatScope {
  allMeetings?: boolean;
  sessionIds: string[];
  projectId: string | null;
  knowledgeProjectIds?: string[];
  sourceIds?: string[];
  label: string;
}

/** cited_chat.CitedAnswer, in the shape the HUD consu[omitted]. */
export interface ChatAnswer {
  schema: number;
  question: string;
  scopeLabel: string;
  abstained: boolean;
  abstainReason: string | null;
  clauses: CitedClaim[];
  /** Clauses the sidecar DISCARDED because their citations did not hold up. */
  rejected: CitedClaim[];
  passages: ChatPassage[];
}

// cited_chat's named abstention reasons. Named rather than free text precisely
// so the UI can tell the user which NEXT STEP applies — "nothing matched" and
// "the model answered but its citations were fabricated" call for completely
// different actions from the user.
export const ABSTAIN_NO_EVIDENCE = "no_evidence_in_scope";
export const ABSTAIN_MODEL_UNAVAILABLE = "model_unavailable";
export const ABSTAIN_UNPARSEABLE = "model_output_unparseable";
export const ABSTAIN_MODEL_DECLINED = "model_declined";
export const ABSTAIN_NO_SUPPORTED_CLAUSE = "no_clause_survived_citation_check";
export const MAX_CITATION_AUDIO_SECONDS = 18 * 60 * 60;

function asRecord(raw: unknown): Record<string, unknown> | null {
  return typeof raw === "object" && raw !== null && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
}

function asString(raw: unknown, fallback = ""): string {
  return typeof raw === "string" ? raw : fallback;
}

function asStringList(raw: unknown): string[] {
  return Array.isArray(raw) ? raw.filter((v): v is string => typeof v === "string") : [];
}

/**
 * Parse one evidence span, or reject it.
 *
 * Fails closed on the provenance ON PURPOSE. The whole promise of P5.004 is
 * that the user can resolve the evidence behind a sentence: audio needs real
 * bounds, documents need immutable locators, and memory rows need exact source
 * lines. Rejecting an incomplete pointer makes the clause visibly uncited,
 * which is the honest rendering.
 */
export function parseSpan(raw: unknown): CitedSpan | null {
  const row = asRecord(raw);
  if (!row) return null;
  if (row.source_type === "document") {
    const locator = asRecord(row.locator);
    if (
      typeof row.source_id !== "string" || !row.source_id
      || typeof row.source_hash !== "string" || !row.source_hash
      || typeof row.segment_id !== "string" || !row.segment_id
      || !locator || Object.keys(locator).length === 0
      || typeof row.text !== "string" || !row.text.trim()
    ) return null;
    return {
      channel: "document",
      // Kept numeric for compatibility with meeting-only consumers. Document
      // citations are formatted from their canonical locator, never as audio.
      audio_start: 0,
      audio_end: 0,
      utterance_id: null,
      text: row.text,
      source_type: "document",
      source_id: row.source_id,
      source_title: asString(row.source_title, "Document"),
      source_hash: row.source_hash,
      segment_id: row.segment_id,
      locator,
    };
  }
  if (row.source_type === "meeting_memory") {
    const sourceLineIds = row.source_line_ids;
    if (
      typeof row.session_id !== "string" || !row.session_id.trim()
      || typeof row.meeting_date !== "string" || !row.meeting_date.trim()
      || typeof row.text !== "string" || !row.text.trim()
      || !Array.isArray(sourceLineIds)
      || sourceLineIds.length === 0
      || sourceLineIds.length > 64
      || sourceLineIds.some((value) =>
        typeof value !== "number" || !Number.isSafeInteger(value) || value <= 0)
      || new Set(sourceLineIds).size !== sourceLineIds.length
      || !(row.program === null || row.program === undefined || typeof row.program === "string")
    ) return null;
    return {
      channel: "meeting_memory",
      // Kept numeric for compatibility with audio-only consumers. Memory
      // citations are formatted from source_line_ids, never as ti[omitted]tamps.
      audio_start: 0,
      audio_end: 0,
      utterance_id: null,
      text: row.text,
      session_id: row.session_id.trim(),
      source_type: "meeting_memory",
      program: typeof row.program === "string" ? row.program : null,
      meeting_date: row.meeting_date.trim(),
      kind: typeof row.kind === "string" && row.kind.trim() ? row.kind.trim() : undefined,
      who: typeof row.who === "string" && row.who.trim() ? row.who.trim() : undefined,
      headline: typeof row.headline === "string" && row.headline.trim()
        ? row.headline.trim() : undefined,
      source_line_ids: [...sourceLineIds],
    };
  }
  const start = row.audio_start;
  const end = row.audio_end;
  if (typeof start !== "number" || !Number.isFinite(start)) return null;
  if (typeof end !== "number" || !Number.isFinite(end)) return null;
  if (start < 0 || end <= start || end > MAX_CITATION_AUDIO_SECONDS) return null;
  return {
    channel: asString(row.channel),
    audio_start: start,
    audio_end: end,
    utterance_id: typeof row.utterance_id === "string" ? row.utterance_id : null,
    text: asString(row.text),
    speaker: typeof row.speaker === "string" && row.speaker.trim()
      ? row.speaker.trim() : undefined,
    session_id: typeof row.session_id === "string" && row.session_id.trim()
      ? row.session_id.trim() : undefined,
    correction_applied: row.correction_applied === true || undefined,
  };
}

export function parseClaim(raw: unknown): CitedClaim | null {
  const row = asRecord(raw);
  if (!row) return null;
  const text = asString(row.text);
  if (!text) return null;
  const evidence = Array.isArray(row.evidence)
    ? row.evidence.map(parseSpan).filter((s): s is CitedSpan => s !== null)
    : [];
  return {
    claim_id: asString(row.claim_id),
    text,
    evidence,
    verified: row.verified === true,
    failures: asStringList(row.failures),
  };
}

/** Exact evidence identity used both at the wire boundary and for UI routing. */
export function sameCitedSpan(left: CitedSpan | null, right: CitedSpan): boolean {
  if (!left) return false;
  if (left.source_type === "meeting_memory" || right.source_type === "meeting_memory") {
    return left.source_type === "meeting_memory"
      && right.source_type === "meeting_memory"
      && left.session_id === right.session_id
      && left.meeting_date === right.meeting_date
      && left.program === right.program
      && left.kind === right.kind
      && left.who === right.who
      && left.headline === right.headline
      && left.text === right.text
      && JSON.stringify(left.source_line_ids) === JSON.stringify(right.source_line_ids);
  }
  if (left.source_type === "document" || right.source_type === "document") {
    return left.source_type === "document"
      && right.source_type === "document"
      && left.source_id === right.source_id
      && left.source_title === right.source_title
      && left.source_hash === right.source_hash
      && left.segment_id === right.segment_id
      && left.text === right.text
      && JSON.stringify(left.locator) === JSON.stringify(right.locator);
  }
  return left.channel === right.channel
    && left.audio_start === right.audio_start
    && left.audio_end === right.audio_end
    && left.utterance_id === right.utterance_id
    && left.text === right.text
    && left.speaker === right.speaker
    && left.session_id === right.session_id
    && left.correction_applied === right.correction_applied;
}

export function parsePassage(raw: unknown): ChatPassage | null {
  const row = asRecord(raw);
  if (!row) return null;
  const passageId = asString(row.passage_id);
  if (!passageId) return null;
  const sessionId = asString(row.session_id);
  const span = parseSpan(row.span);
  if (span?.source_type === "meeting_memory" && span.session_id !== sessionId) return null;
  if (span && span.source_type !== "document" && span.session_id
      && span.session_id !== sessionId) return null;
  return {
    passage_id: passageId,
    session_id: sessionId,
    score: typeof row.score === "number" && Number.isFinite(row.score) ? row.score : 0,
    span,
  };
}

/**
 * Parse a `chat_answer` payload's `answer` object.
 *
 * Returns null only when there is no answer object at all — a malformed clause
 * is dropped, not fatal, matching how the transcript slice treats `notes_state`
 * (an older or newer sidecar must never crash the HUD). Note the direction of
 * the [omitted]: dropping a clause can only ever make the answer LESS
 * confident, which lands on the safe side.
 */
export function parseChatAnswer(raw: unknown): ChatAnswer | null {
  const row = asRecord(raw);
  if (!row) return null;
  const schema = typeof row.schema === "number" ? row.schema : 0;
  const passages = Array.isArray(row.passages)
    ? row.passages.map(parsePassage).filter((p): p is ChatPassage => p !== null)
    : [];
  const parsedWireClauses = Array.isArray(row.clauses)
    ? row.clauses.map((rawClaim) => {
      const claimRow = asRecord(rawClaim);
      const rawEvidence = claimRow?.evidence;
      const claim = parseClaim(rawClaim);
      if (!claim) return null;
      const supported = schema === 1
        && claim.verified
        && claim.failures.length === 0
        && Array.isArray(rawEvidence)
        && rawEvidence.length > 0
        && claim.evidence.length === rawEvidence.length
        && claim.evidence.every((span) =>
          passages.some((passage) => sameCitedSpan(passage.span, span)));
      return { claim, supported };
    }).filter((item): item is { claim: CitedClaim; supported: boolean } => item !== null)
    : [];
  const clauses = parsedWireClauses
    .filter((item) => item.supported).map((item) => item.claim);
  const rejected = [
    ...parsedWireClauses.filter((item) => !item.supported).map((item) => item.claim),
    ...(Array.isArray(row.rejected)
      ? row.rejected.map(parseClaim).filter((c): c is CitedClaim => c !== null)
      : []),
  ];
  const reason = row.abstain_reason;
  return {
    schema,
    question: asString(row.question),
    scopeLabel: asString(row.scope_label),
    abstained: row.abstained === true || schema !== 1 || clauses.length === 0,
    abstainReason: schema !== 1 && row.abstained !== true
      ? ABSTAIN_UNPARSEABLE
      : typeof reason === "string" && reason ? reason : null,
    clauses,
    rejected,
    passages,
  };
}

/** Parse the `scope` echoed back on a `chat_answer`. */
export function parseChatScope(raw: unknown): ChatScope {
  const row = asRecord(raw);
  if (!row) return {
    sessionIds: [], projectId: null, knowledgeProjectIds: [], sourceIds: [], label: "",
  };
  const projectId = row.project_id;
  return {
    allMeetings: row.all_meetings === true,
    sessionIds: asStringList(row.session_ids),
    projectId: typeof projectId === "string" && projectId ? projectId : null,
    knowledgeProjectIds: asStringList(row.knowledge_project_ids),
    sourceIds: asStringList(row.source_ids),
    label: asString(row.label),
  };
}

/** The unverified recap tier (F1.B) — a sibling of the answer, never a part of it. */
export interface ChatRecap {
  text: string;
  passageIds: string[];
}

/**
 * Parse the sibling `recap` key on a `chat_answer` payload.
 *
 * `row.verified === true` rejects the recap rather than trusting it — NOT a
 * typo. `sidecar/cited_chat.py::recap_answer` hardcodes `verified: False`;
 * a recap claiming otherwise is malformed by contract and dropped, the same
 * fail-closed direction as `parseSpan` rejecting an uncheckable ti[omitted]tamp.
 */
export function parseRecap(raw: unknown): ChatRecap | null {
  const row = asRecord(raw);
  if (!row) return null;
  if (typeof row.text !== "string" || !row.text.trim()) return null;
  if (row.verified === true) return null;
  return { text: row.text, passageIds: asStringList(row.passage_ids) };
}

/**
 * Whether a question may be sent at all.
 *
 * Returns the reason it may NOT, or null when it may. Mirrors the sidecar's
 * `_chat_scope`, which rejects a scope-less question outright. All meetings
 * requires an explicit user selection; document sources stay separate.
 */
export function chatBlockedReason(question: string, scope: ChatScope): string | null {
  if (!question.trim()) return "Type a question first.";
  if (
    !scope.allMeetings && scope.sessionIds.length === 0
    && (scope.knowledgeProjectIds?.length ?? 0) === 0
    && (scope.sourceIds?.length ?? 0) === 0
  ) {
    return "Pick a meeting or document first";
  }
  return null;
}
