import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import type { MeetingSummarySourceLine } from "../../types";
import type { SessionQuery } from "../../lib/sessions";
import { nextToastId } from "./shared";
import { decodeMinutesRequestStatus, type MinutesRequestStatus } from "../../lib/minutesRequestStatus";
import { nextActionRequestId } from "../../lib/actionRequestId";
import { isCloseGeneration } from "../../lib/closeGeneration";

/** 2026-08-03 (END_OF_MEETING_UX §9.4): every footer/settings panel that can
 * be "open", for openExclusivePanel. Not the wrap-up overlay -- that is an
 * overlay, not a stacked panel, and is not part of this mutual-exclusion set. */
// 2026-08-06 audit (X-8): "ledger" left this union with LedgerPanel. Keeping
// an unreachable key here is not harmless — it is the one place the compiler
// could have told us the panel was gone, and a key that closes a panel nobody
// can open makes openExclusivePanel look like it has more members than the HUD
// has surfaces.
export type ExclusivePanelKey =
  | "settings" | "notes" | "chat" | "sessions";

export type ReliabilityIncident = {
  kind: "engine-restarted" | "capture-recovery";
  sessionId: string | null;
  /** Which capture source stopped, when the sidecar says. */
  source?: "mic" | "system";
};

export type ReliabilityIncidents = {
  engineRestarted: ReliabilityIncident | null;
  captureRecovery: ReliabilityIncident | null;
};

export type OptionalDeliverableKind = "minutes" | "open_items" | "meeting_memory";
export type OptionalDeliverableAction = {
  requestId: string;
  startedAt: number;
  phase: "pending" | "accepted" | "uncertain" | "rejected";
};

export interface UiSlice {
  /** Explicit owners survive view/session changes; never an automatic send queue. */
  optionalDeliverableActions: Record<string, Partial<Record<OptionalDeliverableKind, OptionalDeliverableAction>>>;
  beginOptionalDeliverable: (sessionId: string, kind: OptionalDeliverableKind, failedRequestId?: string) => string | null;
  markOptionalDeliverableUnconfirmed: (sessionId: string, kind: OptionalDeliverableKind, requestId: string, notSent?: boolean) => void;
  reconcileOptionalDeliverable: (sessionId: string, kind: OptionalDeliverableKind, requestId: string) => void;
  minutesHandoverRefusals: Record<string, true>;
  minutesHandoverRefusalSaturated: boolean;
  minutesStatusEpoch: number;
  minutesStatusRequests: Record<string, { requestId: string; epoch: number; requestedAt: number }>;
  minutesRequestStatuses: Record<string, MinutesRequestStatus | null>;
  resetMinutesRequestStatus: () => void;
  beginMinutesRequestStatus: (sessionId: string, requestId: string) => boolean;
  applyMinutesRequestStatus: (message: Record<string, unknown>) => void;
  isCollapsed: boolean;
  showSettings: boolean;
  showSessions: boolean;
  /** Live transcript Search / Transcript options are tucked in the header "…"
   * menu while recording; this reveals them for that meeting. */
  transcriptTools: "search" | "options" | null;
  setTranscriptTools: (tools: "search" | "options" | null) => void;
  /** List controls survive panel unmounts in memory only. */
  sessionBrowserQuery: SessionQuery;
  setSessionBrowserQuery: (patch: Partial<SessionQuery>) => void;
  showOnboarding: boolean;
  /** Persistent operational truth: survives a component remount until an
   * authoritative recovery event clears it. */
  /** The slow-save episode a later "recovery_required" must match. Internal
   *  ownership only; nothing is shown for it. */
  captureDurabilityProgress: { sessionId: string; episodeId: string; operation: string } | null;
  reliabilityIncidents: ReliabilityIncidents;
  /** F4 §7.4: set by the wrap-up's "Open transcript" slow-path button so
   * SessionBrowser jumps straight to that session's transcript on open,
   * instead of landing on the bare list. Cleared the moment it's consumed. */
  pendingSessionFocus: string | null;
  pendingSummarySource: MeetingSummarySourceLine | null;
  /** Exact cited words to mark when AI opens a meeting transcript. */
  pendingTranscriptHighlight: string | null;
  /** One-based transcript-entry locators for meeting-memory citations. */
  pendingTranscriptLineIds: number[] | null;
  /** A citation backed by a human correction opens this reviewed utterance,
   * because the corrected quote may not exist in raw transcript.txt. */
  pendingReviewUtteranceId: string | null;
  /** Bounded terminal receipts for manual archived-session speaker labels.
   * A ring is required because broadcasts can arrive faster than React
   * effects consume them; a singleton slot could overwrite the exact reply. */
  speakerRenameReplies: Array<{
    requestId: string;
    sessionId: string | null;
    ok: boolean;
    old?: string;
    name?: string;
    changed?: number;
    error?: string;
  }>;
  /** Exact durable terminal receipts for the two live term-learning writes. */
  termWriteReplies: Array<{
    requestId: string;
    command: "dictionary_term" | "glossary_term";
    ok: boolean;
    properNoun?: boolean;
    error?: string;
  }>;
  /** Bounded terminal receipts for correction commands. WebSocket replies are
   * broadcasts, so consumers must match request + session + utterance before
   * claiming a durable save. */
  correctionReplies: Array<{
    requestId: string;
    sessionId: string;
    utteranceId: string;
    ok: boolean;
    error?: string;
  }>;
  /** Bounded terminal receipts for a failed post-job retry request. */
  postJobRetryReplies: Array<{
    requestId: string;
    sessionId: string;
    kind: string;
    ok: boolean;
    error?: string;
  }>;
  /**
   * 2026-08-08 (owner report): the Wispr-Flow move.
   *
   * "If it mishears a term, I correct the spelling once, and the
   * app recognizes it as a new term… a small pop-up saying, this is a new
   * term, do you want to add it to the dictionary."
   *
   * That is one quiet offer AFTER the fix has already been recorded — never a
   * decision the user has to make in order to fix the line, and never a modal.
   * The correction is already saved by the time this appears; declining costs
   * nothing.
   */
  termPrompt: { id: number; term: string; heard?: string } | null;
  /**
   * F-20: a close the user asked for while a meeting is still recording.
   *
   * Store state rather than component-local, because two surfaces raise the
   * same question: the HUD's own X button, and the native `close-requested`
   * event (the red traffic light, Cmd+W, Quit). They must not be able to put
   * two different dialogs on screen, and only the native one has a Rust-side
   * request waiting for an answer — hence `native`, which decides whether
   * backing out has to call `cancel_close_window` or is simply local.
   */
  closeConfirm: {
    native: boolean;
    generation: number | null;
    sessionId: string | null;
    /** Closes remaining before Rust stops asking. 0 when not applicable. */
    pressesUntilForce: number;
  } | null;
  lastCloseGeneration: number;

  setCollapsed: (collapsed: boolean) => void;
  setShowSettings: (show: boolean) => void;
  setShowSessions: (show: boolean) => void;
  setShowOnboarding: (show: boolean) => void;
  setReliabilityNotice: (notice: ReliabilityIncident) => void;
  /** Clear exactly one resolved or explicitly acknowledged incident. */
  clearReliabilityNotice: (kind: ReliabilityIncident["kind"]) => void;
  setPendingSessionFocus: (name: string | null, source?: MeetingSummarySourceLine) => void;
  setPendingTranscriptHighlight: (text: string | null) => void;
  setPendingTranscriptLineIds: (ids: number[] | null) => void;
  setPendingReviewUtteranceId: (id: string | null) => void;
  applySpeakerRenameReply: (message: Record<string, unknown>) => void;
  applyTermWriteReply: (message: Record<string, unknown>) => void;
  applyCorrectionReply: (message: Record<string, unknown>) => void;
  applyPostJobRetryReply: (message: Record<string, unknown>) => void;
  /** Offer to remember a term the user just corrected.
   *
   * `heard` is the surface the ASR actually produced. It is optional because
   * only a HEARD-side fix is a mishearing; correcting the translated side is
   * an MT fix and must never be turned into an ASR rewrite rule. */
  offerTerm: (term: string, heard?: string) => void;
  dismissTermPrompt: () => void;
  requestCloseConfirm: (native: boolean, pressesUntilForce?: number, generation?: number) => void;
  clearCloseConfirm: (expected: UiSlice["closeConfirm"]) => void;
  /** Opens exactly one panel, closing every other one in the mutual-exclusion
   * set (AUDIT §3.3 "Mutually-exclusive panels" — stacking panels crushed the
   * transcript). Callers use this only when OPENING; closing stays a plain
   * toggle-off via the panel's own setter. */
  openExclusivePanel: (key: ExclusivePanelKey) => void;
}

/**
 * 2026-08-08 (owner report): which flag means "this panel is open".
 *
 * Typed as a total map over `ExclusivePanelKey`, which is the whole point:
 * adding a panel to that union without adding it here is a COMPILE ERROR, so
 * a future popup cannot quietly opt out of the layering treatment below. That
 * is the mechanism the owner asked for — "make it impossible for a future
 * popup to forget it" — rather than a convention someone has to remember.
 */
const PANEL_IS_OPEN: Record<ExclusivePanelKey, (s: AppState) => boolean> = {
  settings: (s) => s.showSettings,
  notes: (s) => s.showNotes,
  chat: (s) => s.showChat,
  sessions: (s) => s.showSessions,
};

/**
 * Is anything on layer 3 open?
 *
 * Layer 1 is the user's own desktop, layer 2 is the HUD, layer 3 is whatever
 * popup is in front of it. When this is true the HUD's live-translation region
 * stays sharp while the active popup takes focus instead of the two
 * planes competing.
 */
export function anyOverlayOpen(s: AppState): boolean {
  for (const isOpen of Object.values(PANEL_IS_OPEN)) {
    if (isOpen(s)) return true;
  }
  return (
    s.wrapUp !== null
    || s.showOnboarding
    || s.purge !== null
    || s.closeConfirm !== null
  );
}

export const createUiSlice: StateCreator<AppState, [], [], UiSlice> = (set, get) => ({
  isCollapsed: false,
  showSettings: false,
  showSessions: false,
  sessionBrowserQuery: { text: "", filter: "all", age: "any" },
  setSessionBrowserQuery: (patch) => set((state) => ({
    sessionBrowserQuery: { ...state.sessionBrowserQuery, ...patch },
  })),
  showOnboarding: false,
  captureDurabilityProgress: null,
  reliabilityIncidents: {
    engineRestarted: null,
    captureRecovery: null,
  },
  pendingSessionFocus: null,
  pendingSummarySource: null,
  pendingTranscriptHighlight: null,
  pendingTranscriptLineIds: null,
  pendingReviewUtteranceId: null,
  speakerRenameReplies: [],
  termWriteReplies: [],
  correctionReplies: [],
  postJobRetryReplies: [],
  optionalDeliverableActions: {},
  beginOptionalDeliverable: (sessionId, kind, failedRequestId) => {
    const state = get();
    const previous = state.optionalDeliverableActions[sessionId]?.[kind];
    if (previous?.phase === "pending"
        || (previous?.phase === "accepted" && previous.requestId !== failedRequestId)) return null;
    // An uncertain send may have committed. Preserve its owner on an
    // explicit retry; a matching fresh snapshot can confirm acceptance.
    const requestId = previous?.phase === "uncertain"
      ? previous.requestId : nextActionRequestId("post-job-create");
    set({ optionalDeliverableActions: { ...state.optionalDeliverableActions,
      [sessionId]: { ...state.optionalDeliverableActions[sessionId],
        [kind]: { requestId, startedAt: Date.now(), phase: "pending" } } } });
    return requestId;
  },
  markOptionalDeliverableUnconfirmed: (sessionId, kind, requestId, notSent = false) => {
    const state = get(), action = state.optionalDeliverableActions[sessionId]?.[kind];
    if (action?.requestId !== requestId || action.phase !== "pending") return;
    set({ optionalDeliverableActions: { ...state.optionalDeliverableActions,
      [sessionId]: { ...state.optionalDeliverableActions[sessionId],
        [kind]: { ...action, phase: notSent ? "rejected" : "uncertain" } } } });
  },
  reconcileOptionalDeliverable: (sessionId, kind, requestId) => {
    const state = get(), action = state.optionalDeliverableActions[sessionId]?.[kind];
    if (action?.requestId !== requestId
        || (action.phase !== "pending" && action.phase !== "uncertain"
          && action.phase !== "rejected")) return;
    set({ optionalDeliverableActions: { ...state.optionalDeliverableActions,
      [sessionId]: { ...state.optionalDeliverableActions[sessionId],
        [kind]: { ...action, phase: "accepted" } } } });
  },
  minutesStatusEpoch: 0,
  minutesHandoverRefusals: {},
  minutesHandoverRefusalSaturated: false,
  minutesStatusRequests: {},
  minutesRequestStatuses: {},
  resetMinutesRequestStatus: () => set((state) => ({ minutesStatusEpoch: state.minutesStatusEpoch + 1,
    minutesStatusRequests: {}, minutesRequestStatuses: {} })),
  beginMinutesRequestStatus: (sessionId, requestId) => {
    if (get().connectionStatus !== "connected" || !sessionId || sessionId.length > 255
        || !/^[!-~]{1,128}$/.test(requestId)) return false;
    set((state) => ({
      minutesStatusRequests: Object.fromEntries(Object.entries({ ...state.minutesStatusRequests,
        [sessionId]: { requestId, epoch: state.minutesStatusEpoch, requestedAt: Date.now() } }).slice(-32)),
      minutesRequestStatuses: Object.fromEntries(Object.entries({ ...state.minutesRequestStatuses,
        [sessionId]: null }).slice(-32)),
    }));
    return true;
  },
  applyMinutesRequestStatus: (message) => {
    const state = get();
    const sessionId = message.session_id;
    if (state.connectionStatus !== "connected" || typeof sessionId !== "string") return;
    const pending = state.minutesStatusRequests[sessionId];
    if (!pending || pending.epoch !== state.minutesStatusEpoch || pending.requestId !== message.request_id) return;
    const rejected = message.type === "error" && message.cmd === "minutes_request_status"
      && message.code === "minutes_request_status_rejected";
    if (message.type !== "minutes_request_status" && !rejected) return;
    const status = rejected ? null : decodeMinutesRequestStatus(message.status, sessionId);
    const requests = { ...state.minutesStatusRequests };
    delete requests[sessionId];
    let refusals = state.minutesHandoverRefusals;
    let saturated = state.minutesHandoverRefusalSaturated;
    if (status && ["renewal_available", "pending_explicit_request", "accepted_request"].includes(status.phase)
        && refusals[sessionId] !== true) {
      if (Object.keys(refusals).length < 32) refusals = { ...refusals, [sessionId]: true };
      else saturated = true;
    }
    set({ minutesStatusRequests: requests,
      minutesHandoverRefusals: refusals, minutesHandoverRefusalSaturated: saturated,
      minutesRequestStatuses: Object.fromEntries(Object.entries({ ...state.minutesRequestStatuses,
        [sessionId]: status }).slice(-32)) });
  },
  termPrompt: null,
  closeConfirm: null,
  lastCloseGeneration: 0,

  setCollapsed: (collapsed) => set({ isCollapsed: collapsed }),
  setShowSettings: (show) => set({ showSettings: show }),
  transcriptTools: null,
  setTranscriptTools: (transcriptTools) => set({ transcriptTools }),
  setShowSessions: (show) => set({ showSessions: show }),
  setShowOnboarding: (show) => set({ showOnboarding: show }),

  setReliabilityNotice: (notice) => set((state) => {
    const key = notice.kind === "engine-restarted" ? "engineRestarted" : "captureRecovery";
    const current = state.reliabilityIncidents[key];
    if (
      current?.kind === notice.kind
      && current?.sessionId === notice.sessionId
      && current?.source === notice.source
    ) return state;
    return {
      reliabilityIncidents: {
        ...state.reliabilityIncidents,
        [key]: notice,
      },
    };
  }),
  clearReliabilityNotice: (kind) => set((state) => {
    const key = kind === "engine-restarted" ? "engineRestarted" : "captureRecovery";
    if (state.reliabilityIncidents[key] === null) return state;
    return {
      reliabilityIncidents: {
        ...state.reliabilityIncidents,
        [key]: null,
      },
    };
  }),
  setPendingSessionFocus: (name, source) => set({
    pendingSessionFocus: name, pendingSummarySource: name ? source ?? null : null,
  }),
  setPendingTranscriptHighlight: (text) => set({ pendingTranscriptHighlight: text }),
  setPendingTranscriptLineIds: (ids) => set({ pendingTranscriptLineIds: ids }),
  setPendingReviewUtteranceId: (id) => set({ pendingReviewUtteranceId: id }),
  applySpeakerRenameReply: (message) => {
    const requestId = message.request_id;
    if (typeof requestId !== "string" || !requestId) return;
    if (message.type === "ack") {
      if (typeof message.old !== "string" || typeof message.new !== "string") return;
      const reply = {
          requestId,
          sessionId: typeof message.session_id === "string" ? message.session_id : null,
          ok: true,
          old: message.old,
          name: message.new,
          changed: typeof message.changed === "number" ? message.changed : 0,
        };
      set((state) => ({
        speakerRenameReplies: [
          ...state.speakerRenameReplies.filter((item) => item.requestId !== requestId),
          reply,
        ].slice(-64),
      }));
      return;
    }
    if (message.type === "error") {
      const reply = {
          requestId,
          sessionId: typeof message.session_id === "string" ? message.session_id : null,
          ok: false,
          error: typeof message.error === "string" && message.error.trim()
            ? message.error : "Speaker name could not be saved",
        };
      set((state) => ({
        speakerRenameReplies: [
          ...state.speakerRenameReplies.filter((item) => item.requestId !== requestId),
          reply,
        ].slice(-64),
      }));
    }
  },
  applyTermWriteReply: (message) => {
    const requestId = message.request_id;
    const command = message.cmd;
    if (
      typeof requestId !== "string" || requestId.length < 1 || requestId.length > 128
      || (command !== "dictionary_term" && command !== "glossary_term")
    ) return;
    const ok = message.type === "ack";
    if (!ok && message.type !== "error") return;
    const reply: UiSlice["termWriteReplies"][number] = {
      requestId,
      command,
      ok,
      ...(command === "dictionary_term" && message.proper_noun === true ? { properNoun: true } : {}),
      ...(ok ? {} : {
        error: typeof message.error === "string" && message.error.trim()
          ? message.error : "Term could not be saved",
      }),
    };
    set((state) => ({
      termWriteReplies: [
        ...state.termWriteReplies.filter((item) => item.requestId !== requestId),
        reply,
      ].slice(-64),
    }));
  },
  applyCorrectionReply: (message) => {
    const requestId = message.request_id;
    const sessionId = message.session_id;
    const utteranceId = message.utt_id;
    if (
      typeof requestId !== "string" || requestId.length < 1 || requestId.length > 128
      || typeof sessionId !== "string" || sessionId.length < 1 || sessionId.length > 255
      || typeof utteranceId !== "string" || utteranceId.length < 1 || utteranceId.length > 255
    ) return;
    const ok = message.type === "ack";
    if (!ok && !(message.type === "error" && message.code === "correction_rejected")) return;
    const reply = {
      requestId,
      sessionId,
      utteranceId,
      ok,
      ...(ok ? {} : {
        error: typeof message.error === "string" && message.error.trim()
          ? message.error : "Correction could not be saved",
      }),
    };
    set((state) => ({
      correctionReplies: [
        ...state.correctionReplies.filter((item) => item.requestId !== requestId),
        reply,
      ].slice(-32),
    }));
  },

  applyPostJobRetryReply: (message) => {
    const ok = message.type === "ack" && message.cmd === "post_job_retry";
    if (!ok && !(message.type === "error" && message.code === "post_job_retry_rejected")) return;
    const requestId = typeof message.request_id === "string" ? message.request_id : "";
    const sessionId = typeof message.session_id === "string" ? message.session_id : "";
    const kind = typeof message.kind === "string" ? message.kind : "";
    if (
      requestId.length < 1 || requestId.length > 128
      || sessionId.length < 1 || sessionId.length > 256
      || kind.length < 1 || kind.length > 64
    ) return;
    const error = typeof message.error === "string" ? message.error.slice(0, 500) : undefined;
    set((state) => {
      const optionalKind = kind === "minutes" || kind === "open_items" || kind === "meeting_memory" ? kind : null;
      const action = optionalKind ? state.optionalDeliverableActions[sessionId]?.[optionalKind] : undefined;
      const matchesOwner = action?.requestId === requestId
        && (action.phase === "pending" || action.phase === "uncertain");
      return { postJobRetryReplies: [
        ...state.postJobRetryReplies.filter((item) => item.requestId !== requestId),
        { requestId, sessionId, kind, ok, ...(error ? { error } : {}) },
      ].slice(-32),
      ...(optionalKind && matchesOwner
        ? { optionalDeliverableActions: { ...state.optionalDeliverableActions,
          [sessionId]: { ...state.optionalDeliverableActions[sessionId],
            [optionalKind]: { ...action!, phase: ok ? "accepted" as const : "rejected" as const } } } }
        : {}),
      };
    });
  },

  offerTerm: (term, heard) => {
    const cleaned = term.normalize("NFC").trim();
    if (!cleaned) return;
    // Only carry `heard` when it is a genuinely different surface: an
    // identical pair is a no-op rule the sidecar would refuse anyway, and
    // sending it would cost a round-trip to be told so.
    const misheard = heard?.normalize("NFC").trim();
    set({
      termPrompt: {
        id: nextToastId(),
        term: cleaned,
        heard: misheard && misheard !== cleaned ? misheard : undefined,
      },
    });
  },
  dismissTermPrompt: () => set({ termPrompt: null }),

  // 2026-08-14 (M-40 fix): the other question that ends a live meeting.
  //
  // This popover hangs BELOW the header (`top-full` in Header.tsx), and the
  // collapsed HUD is now a 44 px window whose panel clips its own overflow —
  // so while collapsed the question was drawn entirely outside the window. The
  // native half makes that dangerous rather than merely untidy: Rust stops
  // asking after three `close-requested` presses and force-closes, which ends
  // an unsealed meeting the user was never visibly asked about. Every entry
  // point (the header's X, Cmd+W, Quit, the red traffic light) funnels through
  // here, so expanding here covers all of them — including each repeat press,
  // which re-expands a HUD the user collapsed again in between.
  requestCloseConfirm: (native, pressesUntilForce = 0, generation) =>
    set((state) => {
      if (native) {
        if (!isCloseGeneration(generation) || generation <= state.lastCloseGeneration) return {};
        const sessionId = state.closeConfirm?.native ? state.closeConfirm.sessionId : state.stopPendingSessionId ?? state.activeSessionId;
        return { closeConfirm: { native, pressesUntilForce, generation, sessionId }, lastCloseGeneration: generation, isCollapsed: false };
      }
      if (state.closeConfirm?.native) return { isCollapsed: false };
      return { closeConfirm: { native, pressesUntilForce, generation: null, sessionId: state.stopPendingSessionId ?? state.activeSessionId }, isCollapsed: false };
    }),
  clearCloseConfirm: (expected) => set((state) => state.closeConfirm === expected ? { closeConfirm: null } : {}),

  openExclusivePanel: (key) =>
    set({
      showSettings: key === "settings",
      showNotes: key === "notes",
      showChat: key === "chat",
      showSessions: key === "sessions",
    }),
});
