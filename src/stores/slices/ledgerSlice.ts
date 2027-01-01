import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import {
  type LedgerDecision,
  type LedgerMetrics,
  carryForward,
  ledgerMetrics,
  openActions,
  parseDecisions,
} from "../../lib/ledgerView";

// P3 — the decision ledger.
//
// Same shape as the notes slice, for the same reason: the sidecar's
// append-only JSONL is the source of truth and this store only mirrors the
// reduced state it broadcasts back. A lost or late `ledger_state` costs a
// redelivery, never a decision.
//
// The sidecar also computes the two views and the metrics (P3.006/P3.007) and
// sends them alongside the decisions. Those authoritative id lists are kept
// verbatim; the pure functions in lib/ledgerView exist so the panel can
// re-derive a view after a click — the `ack` for a ledger event carries only
// an event id, so without local derivation the list would sit visibly stale
// until the next read.
//
// What this slice must never do is fill in a blank. An unknown owner or due
// date arrives as an explicit null and is rendered as explicitly unknown by
// lib/ledgerView.fieldDisplay; there is no default in this file, and adding
// one would be the single most damaging fabrication the feature can produce.

/**
 * Keep only what BOTH the local confirmed-only filter and the sidecar's own
 * view agree on, in the sidecar's order. An empty id list means the sidecar
 * has not sent that view (an older build, or a read that has not landed yet),
 * so the locally-derived list stands on its own — it is the same rule, and
 * dropping to nothing there would make the panel look empty rather than
 * honest.
 */
function inSidecarOrder<T extends LedgerDecision>(
  local: T[],
  ids: string[],
): T[] {
  if (ids.length === 0) return local;
  const order = new Map(ids.map((id, index) => [id, index]));
  return local
    .filter((d) => order.has(d.decision_id))
    .sort((a, b) =>
      (order.get(a.decision_id) ?? 0) - (order.get(b.decision_id) ?? 0));
}

// 2026-08-06 audit (X-8, follow-on to 06511a2 "retire the live open-items
// panel"): that commit stopped MOUNTING LedgerPanel but left the component,
// its `showLedger` flag and the "ledger" exclusive-panel key behind, so the
// HUD carried a panel nothing could reach and a toggle nothing could see. The
// component is gone now, and with it the only sender of `ledger_read`,
// `ledger_event` and `open_items_export`.
//
// So read this slice as DORMANT, not live. `ledger_state` is a reply, never a
// broadcast (sidecar/protocol_handlers.py), so with nobody asking, nothing
// calls applyLedgerMessage and `decisions` stays empty. It is kept rather than
// deleted because the sidecar half is entirely intact and this is the only
// client-side parser of that message — and because the parsing rules here are
// the load-bearing ones: an unknown owner stays an explicit null, and both
// views stay confirmed-only. Re-point any future open-items surface at this
// slice rather than writing a second, laxer reader.
//
// Also on the record, because deleting the panel is what made it provable:
// open_items.xlsx is written ONLY by the `open_items_export` handler, which
// only LedgerPanel ever sent. post_job_runner.run_open_items writes ledger
// events but never calls open_items.export_xlsx, and SessionBrowser can only
// OPEN a file that already exists. A meeting recorded today therefore produces
// no .xlsx at all — a regression that arrived with 06511a2, not with this
// deletion, and one no test noticed because the extractor still runs.
export interface LedgerSlice {
  decisions: LedgerDecision[];
  /** Decision ids the SIDECAR computed for each confirmed-only view. */
  ledgerOpenActionIds: string[];
  ledgerCarryForwardIds: string[];
  /** Two buckets, exactly as the sidecar reported them. Never merged. */
  ledgerMetricsFromSidecar: LedgerMetrics | null;
  ledgerMarkdown: string;
  ledgerSessionDir: string | null;
  ledgerPending: boolean;
  ledgerError: string | null;

  setLedgerPending: (pending: boolean) => void;
  /** Absorb a `ledger_state` broadcast. */
  applyLedgerMessage: (msg: Record<string, unknown>) => void;
  ledgerFailed: (message: string) => void;
  /** Confirmed, valid, unfinished work. Candidates never appear here. */
  ledgerOpenActions: () => LedgerDecision[];
  /** Open work from earlier meetings only. */
  ledgerCarryForward: (currentSessionId: string | null) => LedgerDecision[];
  ledgerCounts: () => LedgerMetrics;
}

export const createLedgerSlice: StateCreator<AppState, [], [], LedgerSlice> = (
  set,
  get,
) => ({
  decisions: [],
  ledgerOpenActionIds: [],
  ledgerCarryForwardIds: [],
  ledgerMetricsFromSidecar: null,
  ledgerMarkdown: "",
  ledgerSessionDir: null,
  ledgerPending: false,
  ledgerError: null,

  setLedgerPending: (pending) => set({ ledgerPending: pending }),

  applyLedgerMessage: (msg) => {
    const strings = (raw: unknown): string[] =>
      Array.isArray(raw)
        ? raw.filter((id): id is string => typeof id === "string")
        : [];
    const metrics = msg.metrics;
    set({
      decisions: parseDecisions(msg.decisions),
      ledgerOpenActionIds: strings(msg.open_actions),
      ledgerCarryForwardIds: strings(msg.carry_forward),
      ledgerMetricsFromSidecar:
        typeof metrics === "object" && metrics !== null
          ? (metrics as LedgerMetrics)
          : null,
      ledgerMarkdown: typeof msg.markdown === "string" ? msg.markdown : "",
      ledgerSessionDir:
        typeof msg.session_dir === "string" ? msg.session_dir : null,
      ledgerPending: false,
      ledgerError: null,
    });
  },

  ledgerFailed: (message) =>
    set({ ledgerError: message, ledgerPending: false }),

  // Both views are filtered TWICE — once by the sidecar, once here. A
  // decision has to be confirmed under both filters to appear, so no wire
  // payload can put a candidate on an open-actions list on its own say-so,
  // and a payload from a sidecar that has not sent its lists yet still gets
  // the confirmed-only rule applied.
  ledgerOpenActions: () =>
    inSidecarOrder(openActions(get().decisions), get().ledgerOpenActionIds),

  ledgerCarryForward: (currentSessionId) =>
    inSidecarOrder(
      carryForward(get().decisions, currentSessionId),
      get().ledgerCarryForwardIds,
    ),

  // The sidecar's numbers win when it has sent any; the local computation is
  // the post-click stand-in, not a competing definition.
  ledgerCounts: () =>
    get().ledgerMetricsFromSidecar ?? ledgerMetrics(get().decisions),
});
