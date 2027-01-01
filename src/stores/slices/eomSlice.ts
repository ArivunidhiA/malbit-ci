import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import type { MeetingSummaryJson } from "../../types";

// END_OF_MEETING_UX §4.2 — the wrap-up state machine.
//
// This slice owns only data: `handlePostJobUpdate` upserts a job card;
// `handlePostJobComplete` hands over an actual minutes artifact. It never
// fetches anything itself. The summary-text fetch and the 5s poll fallback
// are WrapUpOverlay effects (§4.4), matching this codebase's existing
// convention that slices don't reach into services.ts directly.

// Plan 12 (2026-08-19), WP-A4, §2 "four places must agree": this allowlist
// is one of the four job-kind registries that must stay in lockstep with
// `job_scheduler.py`'s POST_JOB_ARTIFACTS/POST_JOB_ORDER, its
// `_write_post_job_state` valid-kind set, and `post_job_runner.main()`'s
// argv gate. "archive" (transcript_archive.txt, MALBIT_ARCHIVE_REGEN,
// default off) is additive only -- `asPostJobKind` below silently DROPS any
// wire message whose kind isn't in this array (item 23i's binding rule), so
// omitting it here would make a real `post_job_update`/`post_job_complete`
// for the new kind vanish rather than merely render generically.
// Plan 16 (2026-08-19) §4, WP-VM4: "vad_recovery" (transcript_recovered.txt,
// MALBIT_VAD_RECOVERY, default off, catalog item 42) is the same kind of
// additive-only entry, for the identical reason -- see
// `sidecar/job_scheduler.py`'s POST_JOB_ARTIFACTS/POST_JOB_ORDER/
// POST_JOB_DEPS and `docs/CONTRACTS.md`'s job-kind registry section.
export type PostJobKind =
  | "finalize" | "notes_export" | "diarization"
  | "summary" | "minutes" | "open_items" | "archive" | "vad_recovery"
  | "meeting_memory";
export type PostJobStatus =
  | "queued" | "blocked" | "running" | "complete" | "failed" | "deferred"
  | "disabled"; // Durable native snapshot non-work; not a live sidecar status.
export type PostJobBlockedReason = "recording" | "admission_timeout";

const POST_JOB_KINDS: readonly PostJobKind[] = [
  "finalize", "notes_export", "diarization", "summary", "minutes", "open_items",
  "archive", "vad_recovery", "meeting_memory",
];
const POST_JOB_STATUSES: readonly PostJobStatus[] = [
  "queued", "blocked", "running", "complete", "failed", "deferred", "disabled",
];

export interface EomJobCard {
  kind: PostJobKind;
  status: PostJobStatus;
  detail: string | null;
  blockedReason: PostJobBlockedReason | null;
  artifact: string | null;
}

export interface EomSlice {
  wrapUp: {
    sessionId: string; // == session directory basename (§2.2)
    openedAt: number;
    startedAt: number | null; // recording start epoch ms, for duration line
    utteranceCount: number;
  } | null;
  eomJobs: Partial<Record<PostJobKind, EomJobCard>>;
  /** Live selected-session authority, distinct from native/file display hydration. */
  eomSummaryLiveStatus: PostJobStatus | null;
  eomSummaryLiveRevision: number;
  eomSummaryText: string | null;
  /** F4: populated by post_job_complete whenever summarize.py's v2 pipeline
   * (summarize_v2, on by default — MALBIT_SUMMARY_V2=0 disables) produced
   * structured JSON for this meeting; null when the v1 fallback ran, and
   * WrapUpOverlay then renders the plain summary.txt text instead. */
  eomSummaryJson: MeetingSummaryJson | null;
  /** The sidecar's rolling in-meeting notes (`rolling_summary_update`): the
   * newest saved sections for the live meeting, kept through Stop so the
   * wrap-up can show them while the final summary is still being produced.
   * Only ever the live or just-ended meeting; null before the first update. */
  rollingSummary: RollingSummaryView | null;
  handleRollingSummary: (msg: Record<string, unknown>) => void;
  /**
   * 2026-08-08 (minimalism pass): the meeting that most recently sealed, kept
   * whether or not the overlay was presented for it. This is what makes the
   * wrap-up reachable ON DEMAND instead of unconditionally in the user's face
   * — see `sealSession`.
   */
  lastSealedSession: {
    sessionId: string;
    utteranceCount: number;
    startedAt: number | null;
  } | null;

  /**
   * A session sealed. Decides whether the wrap-up is PRESENTED, which is a
   * different question from whether it exists.
   *
   * Every nonempty sealed meeting presents its own summary by default.
   * The explicit Show meeting wrap-up setting and manual Done still win;
   * optional documents remain separate per-meeting user requests.
   */
  sealSession: (
    sessionId: string, utteranceCount: number, startedAt: number | null,
  ) => void;
  openWrapUp: (sessionId: string, utteranceCount: number, startedAt: number | null) => void;
  /** Reopen the wrap-up for the last sealed meeting (the on-demand path). */
  reopenLastWrapUp: () => void;
  dismissWrapUp: () => void;
  /** Exact field names per §2.2: msg.session_id / kind / status / detail /
   * blocked_reason / artifact — never hand-renamed on this side (the
   * `lang`-vs-`language` drift trap, AUDIT §3.4). */
  handlePostJobUpdate: (msg: Record<string, unknown>, source?: "snapshot") => void;
  /** F4 §3.3/§7.3: post_job_complete delivers the summary content directly
   * (no follow-up readSessionFile round trip needed on the happy path) --
   * exact field names per CONTRACTS.md's "Meeting-end summary" section:
   * msg.session_id / kind / status / detail / summary_text / summary_json.
   * Summary acts only for the matching open wrap-up. Minutes uses the
   * terminal artifact_path to avoid offering a skipped/nonexistent document;
   * native verification remains the authority when the user opens it. */
  handlePostJobComplete: (msg: Record<string, unknown>) => void;
  setEomSummaryText: (text: string | null) => void;
  setEomSummaryJson: (json: MeetingSummaryJson | null) => void;

}

export interface RollingSummaryPoint {
  text: string;
  owner: string | null;
  due: string | null;
  needsReview: boolean;
}
export const ROLLING_SUMMARY_SECTIONS = ["decisions", "open_items", "numbers", "risks"] as const;
export type RollingSummarySection = (typeof ROLLING_SUMMARY_SECTIONS)[number];
export interface RollingSummaryView {
  sessionId: string;
  sections: Record<RollingSummarySection, RollingSummaryPoint[]>;
  pendingRows: number;
}

function asRollingPoints(value: unknown): RollingSummaryPoint[] {
  if (!Array.isArray(value)) return [];
  const points: RollingSummaryPoint[] = [];
  for (const item of value) {
    if (typeof item !== "object" || item === null) continue;
    const row = item as Record<string, unknown>;
    if (typeof row.text !== "string" || row.text.trim() === "") continue;
    points.push({
      text: row.text,
      owner: typeof row.owner === "string" && row.owner ? row.owner : null,
      due: typeof row.due === "string" && row.due ? row.due : null,
      needsReview: row.needs_review === true,
    });
  }
  return points;
}

function asPostJobKind(value: unknown): PostJobKind | null {
  return typeof value === "string" && (POST_JOB_KINDS as readonly string[]).includes(value)
    ? (value as PostJobKind)
    : null;
}

function asPostJobStatus(value: unknown): PostJobStatus | null {
  return typeof value === "string" && (POST_JOB_STATUSES as readonly string[]).includes(value)
    ? (value as PostJobStatus)
    : null;
}

/**
 * 2026-08-08 (minimalism pass): how many times the wrap-up presents ITSELF
 * before it becomes on-demand only, and where that count lives.
 *
 * Persisted in localStorage next to the HUD settings, not in the settings blob:
 * this is not a preference the user sets, it is a fact about how much of the
 * feature they have already seen. Three is enough to be discovered and few
 * enough never to become a ritual.
 */
const WRAP_UP_AUTO_SHOW_KEY = "malbit.hud.wrapup-autoshown.v1";
export const WRAP_UP_AUTO_SHOW_LIMIT = 3;

export function wrapUpAutoShowCount(): number {
  try {
    const n = Number.parseInt(localStorage.getItem(WRAP_UP_AUTO_SHOW_KEY) ?? "", 10);
    return Number.isFinite(n) && n > 0 ? n : 0;
  } catch {
    return 0;
  }
}

function recordWrapUpAutoShow(): void {
  try {
    localStorage.setItem(WRAP_UP_AUTO_SHOW_KEY, String(wrapUpAutoShowCount() + 1));
  } catch {
    /* a HUD that cannot write localStorage still has to end meetings */
  }
}

export const createEomSlice: StateCreator<AppState, [], [], EomSlice> = (set, get) => ({
  wrapUp: null,
  eomJobs: {},
  eomSummaryLiveStatus: null,
  eomSummaryLiveRevision: 0,
  eomSummaryText: null,
  eomSummaryJson: null,
  rollingSummary: null,
  lastSealedSession: null,

  handleRollingSummary: (msg) => {
    const sessionId = typeof msg.session_id === "string" ? msg.session_id : null;
    const raw = msg.sections;
    if (!sessionId || typeof raw !== "object" || raw === null || Array.isArray(raw)) return;
    // Live meeting, or the one whose wrap-up is open (the last stretch can
    // land just after Stop). Anything else has nowhere to be shown.
    const { activeSessionId, wrapUp } = get();
    if (sessionId !== activeSessionId && sessionId !== wrapUp?.sessionId) return;
    const sections = Object.fromEntries(ROLLING_SUMMARY_SECTIONS.map((key) => [
      key, asRollingPoints((raw as Record<string, unknown>)[key]),
    ])) as RollingSummaryView["sections"];
    const pendingRows = typeof msg.pending_rows === "number" && msg.pending_rows > 0
      ? Math.floor(msg.pending_rows) : 0;
    set({ rollingSummary: { sessionId, sections, pendingRows } });
  },

  sealSession: (sessionId, utteranceCount, startedAt) => {
    // Duplicate seal delivery must not reset a summary or reopen Done.
    if (get().lastSealedSession?.sessionId === sessionId) return;
    set({ lastSealedSession: { sessionId, utteranceCount, startedAt } });
    // The explicit off-switch still wins over everything below.
    if (!get().settings.showWrapUp) return;
    const lifecycle = get().sessionLifecycle;
    const transcriptNeedsAttention = lifecycle.sessionId === sessionId
      && (lifecycle.recordComplete === false || lifecycle.transcriptIncomplete === true);
    if (utteranceCount === 0 && !transcriptNeedsAttention) return;
    // Keep the historical display counter as metadata, never admission.
    recordWrapUpAutoShow();
    get().openWrapUp(sessionId, utteranceCount, startedAt);
  },

  reopenLastWrapUp: () => {
    const last = get().lastSealedSession;
    if (!last) return;
    get().openWrapUp(last.sessionId, last.utteranceCount, last.startedAt);
  },

  // 2026-08-14 (M-40 fix): the wrap-up is a full-panel takeover (inset-0), and
  // a collapsed HUD is now a 44 px window that clips its own overflow — so a
  // meeting sealing while collapsed would hand the whole end-of-meeting review
  // over inside a title-bar strip. It is not always the user's own doing
  // either: a dead capture helper seals without passing through any control
  // that expands (HUD's useCaptureSupervision -> performStopRecording). The
  // overlay is only ever opened deliberately or at the end of a meeting, so
  // expanding here cannot fight a user who just collapsed.
  openWrapUp: (sessionId, utteranceCount, startedAt) =>
    set({
      isCollapsed: false,
      wrapUp: { sessionId, openedAt: Date.now(), startedAt, utteranceCount },
      eomJobs: {},
      eomSummaryLiveStatus: null,
      eomSummaryLiveRevision: 0,
      eomSummaryText: null,
      eomSummaryJson: null,
    }),

  // §11 DO-NOT 13: the overlay must never auto-reopen for the same session
  // after Done — eomJobs is deliberately left intact (harmless: nothing
  // reads it while wrapUp is null) so a late post_job_update arriving right
  // after dismissal doesn't need special-casing, only `wrapUp` is nulled.
  dismissWrapUp: () => set({ wrapUp: null }),

  handlePostJobUpdate: (msg, source) => {
    const sessionId = typeof msg.session_id === "string" ? msg.session_id : null;
    const kind = asPostJobKind(msg.kind);
    const status = asPostJobStatus(msg.status);
    if (!sessionId || !kind || !status) return;
    const detail = typeof msg.detail === "string" ? msg.detail : null;
    const blockedReason =
      msg.blocked_reason === "recording" || msg.blocked_reason === "admission_timeout"
        ? msg.blocked_reason
        : null;
    const artifact = typeof msg.artifact === "string" ? msg.artifact : null;

    const { wrapUp } = get();
    if (wrapUp !== null && sessionId === wrapUp.sessionId) {
      set((s) => ({
        ...(kind === "summary" && source !== "snapshot"
          ? { eomSummaryLiveStatus: status, eomSummaryLiveRevision: s.eomSummaryLiveRevision + 1 } : {}),
        ...(kind === "summary" && status === "disabled"
          ? { eomSummaryText: null, eomSummaryJson: null } : {}),
        eomJobs: {
          ...s.eomJobs,
          [kind]: { kind, status, blockedReason,
            // Session snapshots carry status only. Keep the live reason until the next attempt.
            detail: source === "snapshot" && kind === "summary" && status === "failed"
              && detail === null && s.eomJobs.summary?.detail === "empty_recording"
              ? "empty_recording" : detail,
            artifact: kind === "minutes" || kind === "open_items"
              ? status === "complete" && s.eomJobs[kind]?.status === "complete"
                ? s.eomJobs[kind]?.artifact ?? null : null
              : artifact },
        },
      }));
      return;
    }
    // A job update names the nominal artifact even when generation is skipped.
    // Only the terminal payload can announce a produced document.
  },

  handlePostJobComplete: (msg) => {
    const sessionId = typeof msg.session_id === "string" ? msg.session_id : null;
    const { wrapUp } = get();
    if (!sessionId || msg.status !== "complete") return;
    if (msg.kind === "minutes" || msg.kind === "open_items") {
      const kind = msg.kind;
      const artifact = typeof msg.artifact_path === "string" && msg.artifact_path.trim()
        ? kind === "minutes" ? "minutes.docx" : "open_items.xlsx" : null;
      if (wrapUp !== null && sessionId === wrapUp.sessionId) {
        set((s) => ({ eomJobs: { ...s.eomJobs, [kind]: {
          kind, status: "complete",
          detail: typeof msg.detail === "string" ? msg.detail : null,
          blockedReason: null, artifact,
        } } }));
      }
      return;
    }
    if (msg.kind !== "summary") return;
    if (wrapUp === null) return;
    if (sessionId !== wrapUp.sessionId) return;
    set((s) => ({
      eomSummaryLiveStatus: "complete",
      eomSummaryLiveRevision: s.eomSummaryLiveRevision + 1,
      eomSummaryText: typeof msg.summary_text === "string" ? msg.summary_text : "",
      eomSummaryJson: (msg.summary_json ?? null) as MeetingSummaryJson | null,
    }));
  },

  setEomSummaryText: (text) => set({ eomSummaryText: text }),
  setEomSummaryJson: (json) => set({ eomSummaryJson: json }),

});
