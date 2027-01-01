// P3.006 / P3.007 — the decision-ledger views, as pure functions.
//
// Mirrors sidecar/decision_ledger.py's `open_actions`, `carry_forward`,
// `metrics` and `field_display`. The sidecar computes all four and ships them
// with every `ledger_state`; this exists so the panel can re-derive a view
// locally right after a click (the ack carries no state) without the list
// silently going stale, and so the wording of "we do not know" is unit-
// testable on this side too. The sidecar stays authoritative — where its
// answer is present the panel prefers it.
//
// Three rules here ARE the feature and must not be softened by a refactor:
//
// 1. Confirmed-only views. A candidate is a machine's guess at what somebody
//    said. Putting it on an open-actions list is how a guess acquires an
//    owner and a due date, and by next week's agenda it reads as a fact that
//    nothing but the passage of time ever confirmed.
//
// 2. An unknown owner or due date renders as explicitly unknown — never an
//    empty cell (which reads as "nobody bothered to type it"), never the
//    speaker's name, never "unassigned". `fieldDisplay` is the only place a
//    field turns into a string, so there is no second wording to drift.
//
// 3. Two metric buckets that never merge. One headline number is exactly how
//    an unreviewed candidate ends up quoted as a plant commitment, and once
//    they are added together they cannot be taken apart again.

export type LedgerAxis = "review" | "commitment" | "execution" | "validity";

export const AXES: readonly LedgerAxis[] = [
  "review",
  "commitment",
  "execution",
  "validity",
];

/** Mirrors decision_ledger.LEGAL_TRANSITIONS, so a button never offers a move
 *  the reducer will refuse. The reducer stays the authority; this only keeps
 *  the UI from inviting a refusal. */
export const LEGAL_TRANSITIONS: Record<LedgerAxis, Record<string, string[]>> = {
  review: {
    candidate: ["confirmed", "rejected"],
    confirmed: ["rejected"],
    // rejected -> confirmed in one step is deliberately absent: it would let
    // a single click undo somebody's rejection with no second look.
    rejected: ["candidate"],
  },
  commitment: {
    none: ["proposed"],
    proposed: ["committed", "declined", "withdrawn"],
    committed: ["withdrawn"],
    declined: ["proposed"],
    withdrawn: ["proposed"],
  },
  execution: {
    // not_started -> done is absent by design; recording a completion with no
    // record that work ever began erases the trace the axis exists for.
    not_started: ["in_progress", "blocked", "cancelled"],
    in_progress: ["blocked", "done", "cancelled"],
    blocked: ["in_progress", "cancelled"],
    done: ["in_progress"],
    cancelled: [],
  },
  validity: {
    valid: ["superseded", "void"],
    superseded: ["void"],
    void: [],
  },
};

export const DECISION_KINDS = ["decision", "action"] as const;

export interface LedgerIdentity {
  account_id: string;
  device_id: string;
  role: string;
}

export interface LedgerApproval {
  approval_id: string;
  identity: LedgerIdentity;
  at: number;
  revoked: boolean;
}

export interface LedgerSpan {
  channel: string;
  audio_start: number;
  audio_end: number;
  text?: string;
}

/** One field plus the story of how it got its value (P3.003). */
export interface LedgerField {
  name: string;
  value: unknown;
  provenance: string;
  evidence: LedgerSpan | null;
  amended_by: LedgerIdentity | null;
  amendment_reason: string | null;
  prior_value: unknown;
  prior_provenance: string | null;
  at: number;
}

export interface LedgerRefusal {
  axis: string;
  from_state: string;
  to_state: string;
  reason: string;
  at: number;
}

export interface LedgerDecision {
  decision_id: string;
  session_id: string | null;
  kind: string;
  text: string;
  risk_profile: string;
  axes: Record<LedgerAxis, string>;
  fields: Record<string, LedgerField>;
  approvals: LedgerApproval[];
  approval_deficit: string[];
  lapsed_authority: string[];
  refused: LedgerRefusal[];
  created_at: number;
  updated_at: number;
}

export interface LedgerMetrics {
  workload: {
    total_captured: number;
    candidates: number;
    confirmed: number;
    rejected: number;
    amended_fields: number;
  };
  official: {
    confirmed_valid: number;
    committed: number;
    open_actions: number;
    blocked: number;
    unknown_owner: number;
    lapsed_authority: number;
  };
}

// --------------------------------------------------------------------------
// Tolerant parsing. A malformed row is dropped, never fatal: the ledger is a
// live append-only log whose tail can be torn mid-meeting, and one bad row
// must not take the whole panel down with it.
// --------------------------------------------------------------------------

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const str = (v: unknown, fallback = ""): string =>
  typeof v === "string" ? v : fallback;

const num = (v: unknown, fallback = 0): number =>
  typeof v === "number" && Number.isFinite(v) ? v : fallback;

const strList = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

function parseIdentity(raw: unknown): LedgerIdentity | null {
  if (!isObject(raw)) return null;
  return {
    account_id: str(raw.account_id),
    device_id: str(raw.device_id),
    role: str(raw.role),
  };
}

function parseSpan(raw: unknown): LedgerSpan | null {
  if (!isObject(raw)) return null;
  return {
    channel: str(raw.channel, "mic"),
    audio_start: num(raw.audio_start),
    audio_end: num(raw.audio_end),
    text: typeof raw.text === "string" ? raw.text : undefined,
  };
}

export function parseField(name: string, raw: unknown): LedgerField {
  if (!isObject(raw)) {
    // An absent or unreadable field is the explicit null, not a blank. This
    // is the safe direction: it reads as "unknown", never as "unassigned".
    return {
      name,
      value: null,
      provenance: "unstated",
      evidence: null,
      amended_by: null,
      amendment_reason: null,
      prior_value: null,
      prior_provenance: null,
      at: 0,
    };
  }
  return {
    name: str(raw.name, name),
    value: raw.value === undefined ? null : raw.value,
    provenance: str(raw.provenance, "unstated"),
    evidence: parseSpan(raw.evidence),
    amended_by: parseIdentity(raw.amended_by),
    amendment_reason:
      typeof raw.amendment_reason === "string" ? raw.amendment_reason : null,
    prior_value: raw.prior_value === undefined ? null : raw.prior_value,
    prior_provenance:
      typeof raw.prior_provenance === "string" ? raw.prior_provenance : null,
    at: num(raw.at),
  };
}

function parseAxes(raw: unknown): Record<LedgerAxis, string> {
  const source = isObject(raw) ? raw : {};
  const initial: Record<LedgerAxis, string> = {
    review: "candidate",
    commitment: "none",
    execution: "not_started",
    validity: "valid",
  };
  for (const axis of AXES) {
    const value = source[axis];
    if (typeof value === "string" && value) initial[axis] = value;
  }
  return initial;
}

export function parseDecision(raw: unknown): LedgerDecision | null {
  if (!isObject(raw)) return null;
  const decisionId = str(raw.decision_id);
  if (!decisionId) return null;

  const rawFields = isObject(raw.fields) ? raw.fields : {};
  const fields: Record<string, LedgerField> = {};
  for (const [name, value] of Object.entries(rawFields)) {
    fields[name] = parseField(name, value);
  }

  return {
    decision_id: decisionId,
    session_id: typeof raw.session_id === "string" ? raw.session_id : null,
    kind: str(raw.kind, "decision"),
    text: str(raw.text),
    risk_profile: str(raw.risk_profile, "standard"),
    axes: parseAxes(raw.axes),
    fields,
    approvals: Array.isArray(raw.approvals)
      ? raw.approvals.flatMap((entry) => {
          if (!isObject(entry)) return [];
          const identity = parseIdentity(entry.identity);
          if (!identity) return [];
          return [{
            approval_id: str(entry.approval_id),
            identity,
            at: num(entry.at),
            revoked: entry.revoked === true,
          }];
        })
      : [],
    approval_deficit: strList(raw.approval_deficit),
    lapsed_authority: strList(raw.lapsed_authority),
    refused: Array.isArray(raw.refused)
      ? raw.refused.flatMap((entry) =>
          isObject(entry)
            ? [{
                axis: str(entry.axis),
                from_state: str(entry.from_state),
                to_state: str(entry.to_state),
                reason: str(entry.reason),
                at: num(entry.at),
              }]
            : [],
        )
      : [],
    created_at: num(raw.created_at),
    updated_at: num(raw.updated_at),
  };
}

export function parseDecisions(raw: unknown): LedgerDecision[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((entry) => {
    const parsed = parseDecision(entry);
    return parsed ? [parsed] : [];
  });
}

// --------------------------------------------------------------------------
// P3.004 — the explicit-null rendering. One wording, one place.
// --------------------------------------------------------------------------

export function isExplicitNull(field: LedgerField | null | undefined): boolean {
  return !field || (field.value === null && field.provenance === "unstated");
}

/**
 * The exact string for a field, INCLUDING the unknown case.
 *
 * Mirrors decision_ledger.field_display. Guessing who owns an action is the
 * most damaging fabrication this feature can produce, because unlike a wrong
 * number nobody in the room ever hears it read back — so an unknown owner
 * says so out loud rather than rendering as whitespace.
 */
export function fieldDisplay(field: LedgerField | null | undefined): string {
  if (!field || isExplicitNull(field)) {
    if (field && field.amended_by) {
      // Cleared by an admin: still unknown, but the record says who put it
      // back to unknown, so it does not read as "never captured".
      return `unknown — not stated (cleared by ${field.amended_by.account_id}` +
        `: ${field.amendment_reason ?? "no reason given"})`;
    }
    return "unknown — not stated";
  }
  if (field.provenance === "admin_amended") {
    const prior = field.prior_value === null || field.prior_value === undefined
      ? "—"
      : String(field.prior_value);
    const who = field.amended_by ? field.amended_by.account_id : "?";
    return `${String(field.value)} (amended by ${who}: ` +
      `${field.amendment_reason ?? "no reason given"}; was ${prior})`;
  }
  if (field.provenance === "spoken" && field.evidence) {
    return `${String(field.value)} (spoken, ` +
      `${field.evidence.audio_start.toFixed(1)}–` +
      `${field.evidence.audio_end.toFixed(1)}s)`;
  }
  return `${String(field.value)} (${field.provenance})`;
}

// --------------------------------------------------------------------------
// P3.006 — confirmed-only views.
// --------------------------------------------------------------------------

const byCreation = (a: LedgerDecision, b: LedgerDecision): number =>
  a.created_at - b.created_at ||
  a.decision_id.localeCompare(b.decision_id);

/**
 * Work that is confirmed, still stands, and is not finished.
 *
 * The `review === "confirmed"` clause is the acceptance criterion, not a
 * nicety: without it a machine's guess lands on somebody's open-actions list.
 */
export function openActions(
  decisions: LedgerDecision[],
  kinds: readonly string[] = DECISION_KINDS,
): LedgerDecision[] {
  return decisions
    .filter((d) =>
      kinds.includes(d.kind) &&
      d.axes.review === "confirmed" &&
      d.axes.validity === "valid" &&
      d.axes.execution !== "done" &&
      d.axes.execution !== "cancelled")
    .sort(byCreation);
}

/**
 * Open items from EARLIER sessions, for this meeting's agenda.
 *
 * Same confirmed-only filter, plus "not from the meeting you are currently
 * in" — carrying this meeting's own items into its own agenda is noise, and
 * worse, it makes the agenda look reviewed.
 */
export function carryForward(
  decisions: LedgerDecision[],
  currentSessionId: string | null,
  kinds: readonly string[] = DECISION_KINDS,
): LedgerDecision[] {
  return openActions(decisions, kinds).filter(
    (d) => d.session_id !== null && d.session_id !== currentSessionId,
  );
}

// --------------------------------------------------------------------------
// P3.007 — metrics, in two buckets that never merge.
// --------------------------------------------------------------------------

/**
 * Two separate answers to two separate questions.
 *
 * `workload` counts everything the pipeline produced, candidates included:
 * "how much review is outstanding". `official` counts only what a human
 * confirmed and that still stands: "what has this plant actually agreed to".
 * There is deliberately no merged total.
 */
export function ledgerMetrics(decisions: LedgerDecision[]): LedgerMetrics {
  const official = decisions.filter(
    (d) => d.axes.review === "confirmed" && d.axes.validity === "valid",
  );
  return {
    workload: {
      total_captured: decisions.length,
      candidates: decisions.filter((d) => d.axes.review === "candidate").length,
      confirmed: decisions.filter((d) => d.axes.review === "confirmed").length,
      rejected: decisions.filter((d) => d.axes.review === "rejected").length,
      amended_fields: decisions.reduce(
        (total, d) =>
          total +
          Object.values(d.fields).filter(
            (f) => f.provenance === "admin_amended",
          ).length,
        0,
      ),
    },
    official: {
      confirmed_valid: official.length,
      committed: official.filter((d) => d.axes.commitment === "committed")
        .length,
      open_actions: openActions(decisions).length,
      blocked: official.filter((d) => d.axes.execution === "blocked").length,
      // P3.004 made visible: how much confirmed work has nobody attached to
      // it. Reported, never filled in.
      unknown_owner: official.filter((d) => isExplicitNull(d.fields.owner))
        .length,
      lapsed_authority: decisions.filter((d) => d.lapsed_authority.length > 0)
        .length,
    },
  };
}

// --------------------------------------------------------------------------
// Plain language for the things the reducer refuses.
// --------------------------------------------------------------------------

/** Which moves the reducer will accept from here. Empty = terminal state. */
export function legalTargets(axis: LedgerAxis, from: string): string[] {
  return LEGAL_TRANSITIONS[axis]?.[from] ?? [];
}

const NEEDS_APPROVALS = /^needs_(\d+)_approvals_has_(\d+)$/;

/** Why a decision may not be committed yet, in words a reader can act on. */
export function explainDeficit(reason: string): string {
  const needs = NEEDS_APPROVALS.exec(reason);
  if (needs) {
    const [, required, have] = needs;
    return `Needs ${required} approval${required === "1" ? "" : "s"}; ` +
      `${have} recorded.`;
  }
  if (reason === "approvals_not_from_distinct_accounts") {
    return "The approvals are not from two different accounts.";
  }
  if (reason === "approvals_not_from_distinct_devices") {
    return "The approvals are not from two different devices.";
  }
  return reason;
}

/**
 * Why a transition the user asked for did not happen.
 *
 * A silent refusal reads as a bug and gets worked around, which is how a
 * policy stops being a policy — so the refusal is shown, with its reason.
 */
export function explainRefusal(refusal: LedgerRefusal): string {
  const move = `${refusal.axis}: ${refusal.from_state} → ${refusal.to_state}`;
  if (refusal.reason === "illegal_transition") {
    return `${move} is not a legal move.`;
  }
  if (refusal.reason === "review_not_confirmed") {
    return `${move} was refused — nobody has confirmed this is really what ` +
      `was said.`;
  }
  const deficits = refusal.reason
    .split(";")
    .filter(Boolean)
    .map(explainDeficit);
  if (deficits.length > 0) return `${move} was refused — ${deficits.join(" ")}`;
  return `${move} was refused (${refusal.reason}).`;
}
