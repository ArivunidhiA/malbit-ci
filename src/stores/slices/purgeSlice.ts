import type { StateCreator } from "zustand";
import type { PurgeReport } from "../../types";
import type { AppState } from "../types";

/**
 * MX.003b delete, frontend half (2026-08-08 audit, F-16).
 *
 * The sidecar answers `purge_session_preview` with a bounded summary
 * (`purge_preview`), `purge_session` with a terminal summary (`purge_done`),
 * and either with a refusal (`error`/`purge_refused`) — and the frontend had a
 * handler for none of the three. So the confirmation dialog was written from
 * the frontend's imagination ("its audio, transcript, notes and every document
 * it produced"), the user approved that sentence, the delete was fired, and
 * the panel never learned whether anything happened. A refusal — deleting the
 * session that is recording right now is refused — was invisible, and the list
 * still showed the session either way.
 *
 * The state machine below is the fix, and the ordering is the point: the
 * question is only asked once the backend has counted what it would remove.
 * The server binds that summary to a one-shot full-plan digest and rechecks it
 * immediately before deletion; paths and diagnostics stay server-side.
 */
export type PurgePhase = "previewing" | "confirm" | "deleting" | "done" | "refused";

export interface PurgeState {
  phase: PurgePhase;
  sessionId: string;
  /** Present in "confirm" (bounded counts) and "done" (bounded outcome). */
  report: PurgeReport | null;
  /** One-shot server lease. Present only while exact preview consent is live. */
  previewId: string | null;
  /** Present in "refused" — the sidecar's own words. */
  reason: string | null;
}

export interface PurgeSlice {
  purge: PurgeState | null;

  /** The user asked; the preview request is on the wire. Nothing is confirmed
   *  and nothing can be deleted from this state. */
  purgePreviewRequested: (sessionId: string) => void;
  /** The user approved the digest-bound counts; the delete is on the wire. */
  purgeConfirmed: () => void;
  /** Close the dialog without deleting (also used for "Keep"). */
  purgeDismissed: () => void;
  /** `purge_preview` / `purge_done`, through the unified storage validator. */
  applyPurgeMessage: (msg: Record<string, unknown>) => void;
  /** `error` with code `purge_refused` / `purge_failed`. */
  purgeRefused: (reason: string) => void;
}

export const createPurgeSlice: StateCreator<AppState, [], [], PurgeSlice> = (set, get) => ({
  purge: null,

  purgePreviewRequested: (sessionId) =>
    set({ purge: {
      phase: "previewing", sessionId, previewId: null, report: null, reason: null,
    } }),

  // Deliberately only reachable from "confirm": the confirm button does not
  // exist in any other phase, and if a late message moved the machine on
  // underneath the click, this refuses rather than deleting on a stale answer.
  purgeConfirmed: () => {
    const current = get().purge;
    if (!current || current.phase !== "confirm") return;
    set({ purge: { ...current, phase: "deleting" } });
  },

  purgeDismissed: () => set({ purge: null }),

  applyPurgeMessage: (msg) => get().applyPreferencesMessage(msg),

  purgeRefused: (reason) => {
    const current = get().purge;
    if (!current) return;
    set({ purge: { ...current, phase: "refused", previewId: null, reason } });
  },
});
