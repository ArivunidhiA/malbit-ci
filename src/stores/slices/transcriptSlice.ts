import type { StateCreator } from "zustand";
import type {
  AsrRevisionSidecarMessage,
  TranscriptChunk,
  SidecarMessage,
  LatencyMetrics,
  TranslationDirection,
} from "../../types";
import { sidecarErrorText } from "../../lib/sidecarErrors";
import { emitUiSpanStage } from "../../lib/spanTrace";
import { publishAudioLevel, resetAudioLevel } from "../../lib/audioLevel";
import { HANGUL_RE, HANGUL_ALL_RE, KO_EN_HANGUL_RATIO_FLOOR } from "../../lib/transcript";
import {
  INITIAL_STABILITY_STATE, normalizeCaptionText, stabilizePartial, type StabilityState,
} from "../../lib/captionStability";
import type { AppState } from "../types";
import type { NoteView } from "./notesSlice";
import {
  MEETING_RECOVERED_CODE, MEETING_RECOVERED_TEXT, isFinishedMeetingBanner,
} from "../../lib/commandOutbox";
import { pruneForeignIncidents } from "../../lib/reliabilityScope";

/**
 * Clear the error banner on a healthy engine — except the one fact a healthy
 * engine does not refute.
 *
 * 2026-08-07. `status: ready` used to clear `sidecarError` unconditionally,
 * which is right for every banner it was written for: they all describe a
 * live engine condition, and an engine reporting ready has just disproved
 * them. The finished-meeting banners are not those. They are statements about
 * a meeting that already ended, and an engine coming back three minutes later
 * does not make either of them untrue — that moment is exactly when the user,
 * who walked away after pressing Stop, comes back and looks. Wiping them
 * there would leave a clean HUD and no evidence, which is the failure the
 * banner exists to prevent, just delayed.
 *
 * They are retired instead by `useWebSocket` when the user starts the next
 * meeting — the point at which they are demonstrably back at the HUD and have
 * moved on. Deliberately NOT on `session_state: starting`, which cannot be
 * relied on here: adopting a new session id requires `activeSessionId` to be
 * null already, and after an undelivered stop it is still the dead session's,
 * so that message is filtered out in exactly the case this banner exists for.
 */
function clearEngineBanner(state: AppState) {
  return isFinishedMeetingBanner(state.sidecarErrorCode)
    ? {}
    : { sidecarError: null, sidecarErrorCode: null };
}

// Retained transcript history window. Large enough that scrollback has real
// content while still bounding memory growth over long sessions.
const HISTORY_CAP = 500;
function unsavedTranslationSessions(
  chunks: readonly TranscriptChunk[],
): Record<string, true> {
  const sessions: Record<string, true> = {};
  for (const chunk of chunks) {
    if (chunk.translationUnsaved && chunk.sessionId) sessions[chunk.sessionId] = true;
  }
  return sessions;
}
// V22 (Meeting Plan V2): the single ephemeral live-draft line's uid. −1 can
// never collide with a real utterance id (0,1,…), matching the sidecar.
const DRAFT_UID = -1;

// WP-H4 (2026-08-19): LocalAgreement-2 -- a token displays only once it has
// appeared, at the same position, in 2 consecutive hypotheses. This is the
// value whisper_streaming ships (checklist item 35 -- the same MLX-Whisper
// stack) and the smallest N that filters one-shot flicker (a token appearing
// once and vanishing); it costs roughly one inter-hypothesis interval of
// added tail latency. A module constant, not a setting -- no new knob to
// wire, revisit only with measured evidence.
const STABILITY_N = 2;

/**
 * Messages in this set can mutate capture/session-owned UI state. Newer
 * sidecars attach `session_id`; older sidecars may omit it for one
 * compatibility release. Keep the list typed so adding or renaming a protocol
 * variant cannot silently turn into a misspelled, ineffective guard.
 */
const SESSION_SCOPED_MESSAGE_TYPES = [
  "hypothesis",
  "committed",
  "confirmed",
  "translation_partial",
  "translation",
  "terminal_translation",
  "speaker",
  "speaker_count_update",
  "speaker_update",
  "revision",
  "asr_revision",
  "overlap_update",
  "draft_asr",
  "draft_mt",
  "draft_retract",
  "draft_status",
  "audio_level",
  "metrics",
  "open_items_update",
  "capture_durability_progress",
  "storage_warning",
  "transcript_incomplete",
  "error",
  "session_state",
  "status",
  "session_resumed_as_new",
] as const satisfies readonly SidecarMessage["type"][];

type SessionScopedMessageType = (typeof SESSION_SCOPED_MESSAGE_TYPES)[number];

const SESSION_SCOPED_MESSAGE_TYPE_SET: ReadonlySet<SidecarMessage["type"]> =
  new Set(SESSION_SCOPED_MESSAGE_TYPES);

function isSessionScopedMessage(
  msg: SidecarMessage
): msg is SidecarMessage & { type: SessionScopedMessageType } {
  return SESSION_SCOPED_MESSAGE_TYPE_SET.has(msg.type);
}

/**
 * Accept session-owned messages only for the live capture or the session the
 * user explicitly opened for review. A missing id remains compatible with the
 * legacy protocol. `starting` and reconnect `status:recording` are the two
 * authoritative adoption events that establish an active session when none is
 * known locally.
 */
export function isSidecarMessageForVisibleSession(
  msg: SidecarMessage,
  state: Pick<AppState, "activeSessionId" | "viewedSessionId" | "stopPendingSessionId" | "wrapUp"
    | "capturePending" | "lastSealedSession" | "sessionLifecycle">
): boolean {
  // R-3 is the authoritative identity-rotation event. Its entire purpose is
  // to replace the locally remembered (now sealed) session id, so comparing
  // it to that stale id would make the recovery signal impossible to receive.
  // Require a concrete replacement identity; an id-less rotation cannot be
  // applied safely and must not produce a reassuring toast by itself.
  if (msg.type === "session_resumed_as_new") {
    return typeof msg.session_id === "string" && msg.session_id.trim().length > 0;
  }
  if (msg.type === "capture_durability_progress") {
    return (
      state.activeSessionId !== null
      && msg.session_id === state.activeSessionId
    );
  }
  if (msg.type === "audio_level" && msg.session_id) {
    return msg.session_id === state.activeSessionId
      && msg.session_id !== state.stopPendingSessionId;
  }
  if (!isSessionScopedMessage(msg) || !msg.session_id) return true;
  // A reviewed historical session may contribute transcript/lifecycle updates,
  // but it must never start or stop the live capture controls.
  if (msg.type === "status") {
    return (
      msg.session_id === state.activeSessionId
      || (
        state.activeSessionId === null
        && msg.status === "recording"
      )
    );
  }
  if (msg.type === "hypothesis") return msg.session_id === state.activeSessionId;
  if (msg.type === "session_state" && (msg.state === "starting" || msg.state === "recording")) {
    return msg.session_id === state.activeSessionId
      || (state.activeSessionId === null && msg.state === "starting");
  }
  if (
    msg.session_id === state.activeSessionId
    || msg.session_id === state.viewedSessionId
  ) {
    return true;
  }
  // The websocket explicitly requests terminal replay for the just-sealed
  // wrap-up session. Accept that exact result class here as well; otherwise
  // the sidecar sends the row, this guard discards it, and no ACK can advance
  // the durable delivery queue once activeSessionId has cleared.
  if (
    msg.type === "terminal_translation"
    && msg.session_id === state.wrapUp?.sessionId
  ) {
    return true;
  }
  // Open-item candidates can be produced by the post-Stop reconciliation
  // pass after activeSessionId has cleared. Keep that result available to the
  // matching wrap-up, but never let an older wrap-up overwrite a newer live
  // meeting if the two states briefly overlap during identity hand-off.
  if (
    msg.type === "open_items_update"
    && state.activeSessionId === null
    && msg.session_id === state.wrapUp?.sessionId
  ) {
    return true;
  }
  // A wrap-up correction is explicitly session-bound and may be refused after
  // live ownership has cleared. Admit only that exact wrap-up identity so its
  // correlated editor can retain the row and expose Retry.
  if (
    msg.type === "error"
    && msg.code === "correction_rejected"
    && msg.session_id === state.wrapUp?.sessionId
  ) {
    return true;
  }
  // A failed post-job retry belongs to the matching wrap-up card. It arrives
  // after live session ownership has cleared, so the generic session fence
  // must admit only this exact historical identity for correlation there.
  if (
    msg.type === "error"
    && msg.code === "post_job_retry_rejected"
    && msg.session_id === state.wrapUp?.sessionId
  ) {
    return true;
  }
  // Stop clears both activeSessionId and stopPendingSessionId as soon as the
  // durable `sealed` boundary arrives. Recovery/post-job lifecycle updates for
  // the wrap-up then arrive later and must still be able to turn an explicit
  // `record_complete: false` into true. Limit this exception to non-capture
  // lifecycle states: an old/open wrap-up can report its own completion, but
  // can never adopt `starting`/`recording` and steal the live controls.
  if (
    msg.type === "session_state"
    && msg.session_id === state.wrapUp?.sessionId
    && msg.state !== "starting"
    && msg.state !== "recording"
  ) {
    return true;
  }
  // The latest seal still owns the idle HUD after its wrap-up is dismissed.
  if (
    msg.type === "session_state"
    && (msg.state === "complete" || msg.state === "complete_degraded" || msg.state === "failed")
    && typeof msg.record_complete === "boolean"
    && state.activeSessionId === null && state.stopPendingSessionId === null && !state.capturePending
    && msg.session_id === state.lastSealedSession?.sessionId
    && msg.session_id === state.sessionLifecycle.sessionId
  ) {
    return true;
  }
  // END_OF_MEETING_UX §4.3: activeSessionId can already be nulled (or
  // reassigned to a new session) by the time the matching "sealed" broadcast
  // for the session that was just stopped arrives — a real race, not
  // hypothetical, which is why HUD.handleStopRecording captures the id into
  // stopPendingSessionId at the moment Stop is pressed. Without this, the
  // wrap-up's own stopPendingSessionId fallback (transcriptSlice's
  // "session_state" case) would never even see the message: this filter
  // would already have dropped it.
  if (
    msg.type === "session_state" && msg.state === "sealed"
    && msg.session_id === state.stopPendingSessionId
  ) {
    return true;
  }
  return false;
}

/**
 * Resolve the session half of transcript-row identity.
 *
 * Current sidecars put `session_id` on every capture-owned message. During
 * the one-release legacy window, an id-less message is attributed only to the
 * active (or explicitly reviewed) session; when neither exists it can touch
 * only an equally untagged legacy row. This intentionally never falls back to
 * "the first row with this uid": utterance ids restart at 1 for every meeting.
 */
function messageSessionId(
  msg: SidecarMessage,
  state: Pick<AppState, "activeSessionId" | "viewedSessionId">
): string | undefined {
  if (typeof msg.session_id === "string" && msg.session_id.trim()) {
    return msg.session_id;
  }
  return state.activeSessionId ?? state.viewedSessionId ?? undefined;
}

function isTranscriptRowForMessage(
  chunk: TranscriptChunk,
  uid: number | undefined,
  msg: SidecarMessage,
  state: Pick<AppState, "activeSessionId" | "viewedSessionId">
): boolean {
  return uid != null
    && chunk.uid === uid
    && chunk.sessionId === messageSessionId(msg, state);
}

/** React/store identity is session + utterance, never the per-session uid. */
function transcriptRowId(sessionId: string | undefined, uid: number): string {
  return `${sessionId ?? "legacy"}::u${uid}`;
}

/** The wire span as row fields, or {} when it is unknown. The sidecar writes
 *  0.0/0.0 for "no span", so only an end strictly after a non-negative start
 *  counts. Spread into a row: an unknown span leaves any existing one alone. */
function audioSpanOf(msg: SidecarMessage): { audio_start?: number; audio_end?: number } {
  const { audio_start: start, audio_end: end } = msg;
  return typeof start === "number" && typeof end === "number"
    && Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end > start
    ? { audio_start: start, audio_end: end }
    : {};
}

let chunkCounter = 0;

const PLACEHOLDER_RESIDUE = /\[\[\s*[PG]\s*_?\s*\d+\s*\]\]|[<(\[⟨]\s*(?:PROT|GLOSS)\s*_\s*\d+\s*[>)\]⟩]/i;
const SHA256_HEX = /^[0-9a-f]{64}$/;
// HANGUL_RE / HANGUL_ALL_RE / KO_EN_HANGUL_RATIO_FLOOR now live in
// lib/transcript.ts (WP-H2, 2026-08-19) so this guard and lineScript() share
// one definition instead of two that could quietly drift.

/**
 * WP-H2: the ONLY place `msg.language` is trusted. Anything other than the
 * two values this app actually decodes becomes "the pipeline did not
 * decide" rather than a silent lie -- an unrecognized value (a future third
 * language, a typo, a malformed message) must never coerce to "en" the way
 * `msg.language === "ko" ? "ko" : "en"` used to, at every one of the four
 * sites below. A no-op on today's traffic: the sidecar currently always
 * sends exactly "ko" or "en".
 */
const parseLang = (v: unknown): "ko" | "en" | "zh" | undefined =>
  v === "ko" || v === "en" || v === "zh" ? v : undefined;

/**
 * The row's `error` marker for a translation the UI refused to show. The value
 * is never rendered — TranscriptRow prints its own "Translation unavailable"
 * for any truthy `error` — but it has to be *something*, because "we have no
 * translation for this line" and "we have one and it is a lie" must not look
 * the same on screen.
 */
export const UNUSABLE_TRANSLATION = "unusable_translation";

function isCleanTranslation(
  text: string | undefined,
  direction?: string
): text is string {
  if (!text || !text.trim() || text.trim() === "…" || PLACEHOLDER_RESIDUE.test(text)) return false;
  // en-ko target is Korean: never render a translation that is pure Latin (raw
  // English echoed back — the untranslated-passthrough bug shown under the 🇰🇷
  // flag). Abbreviation-heavy but real Korean ("PPAP APQP 보고서") still has
  // Hangul, so require zero Hangul + real length before rejecting. The backend
  // now returns a sentinel for this case. Keep the source visible during retry.
  if (direction === "en-ko" || direction === "zh-ko") {
    const letters = (text.match(/[A-Za-z]/g) || []).length;
    if (letters >= 4 && !HANGUL_RE.test(text)) return false;
  }
  // 2026-08-08 audit (F-11): the symmetric half, which was simply missing.
  //
  // ko-en's target is English, and the circuit-breaker path broadcasts the
  // Korean SOURCE as `translation` (main.py's ko-en passthrough, done:true) —
  // so the guard above let it through, TranscriptRow stamped it `lang="en"`
  // with an "EN" badge, and the room read untranslated Korean labelled as the
  // English translation. Same rule and the same 0.15 floor the backend's
  // `korean_passthrough` validator uses, so the two sides agree on what an
  // English sentence is. A stray Hangul term inside a real English line
  // ("the 밸브 spec") stays under the floor and still renders.
  if (direction === "ko-en") {
    const hangul = (text.match(HANGUL_ALL_RE) || []).length;
    const letters = [...text].filter((ch) => /\p{L}/u.test(ch)).length;
    if (letters >= 4 && hangul / Math.max(letters, 1) > KO_EN_HANGUL_RATIO_FLOOR) {
      return false;
    }
  }
  if (direction === "zh-en" || direction === "zh-ko") {
    const letters = [...text].filter((ch) => /\p{L}/u.test(ch));
    if (letters.length >= 4 && letters.every((ch) => /\p{Script=Han}/u.test(ch))) {
      return false;
    }
  }
  return true;
}

/**
 * Validate M-53's complete public payload before applying any part of it.
 * Keeping this as one predicate is what makes source + translation replacement
 * atomic: a malformed language/direction pair cannot update one column while
 * leaving the other at the previous revision.
 */
function isValidAsrRevisionMessage(
  msg: SidecarMessage
): msg is SidecarMessage & AsrRevisionSidecarMessage {
  if (msg.type !== "asr_revision") return false;
  if (
    typeof msg.session_id !== "string"
    || !msg.session_id.trim()
    || !Number.isSafeInteger(msg.id)
    || (msg.id as number) < 0
    || !Number.isSafeInteger(msg.rev)
    || (msg.rev as number) < 1
    || typeof msg.text !== "string"
    || !msg.text.trim()
    || (msg.language !== "ko" && msg.language !== "en")
    || (msg.direction !== "ko-en" && msg.direction !== "en-ko")
    || (msg.channel !== "mic" && msg.channel !== "system")
    || !isCleanTranslation(msg.translation, msg.direction)
  ) {
    return false;
  }
  return msg.direction === (msg.language === "ko" ? "ko-en" : "en-ko");
}

/**
 * 2026-08-08 audit (A2): does this draft row belong to the channel a message
 * is about?
 *
 * Meeting mode runs two pipelines with two independent draft lines (uid −1 for
 * mic, −1,000,001 for system). `.filter((c) => !c.draft)` dropped BOTH of them
 * whenever either channel finalized an utterance, so the far end's live
 * caption vanished every time someone on this side finished a sentence.
 *
 * The undefined-tolerant form matches `speaker_update`'s existing rule: an
 * older sidecar labels neither side, and a draft that can never be matched is
 * a draft that never goes away.
 */
function draftBelongsToChannel(
  draft: TranscriptChunk,
  channel: "mic" | "system" | undefined
): boolean {
  return !draft.channel || !channel || draft.channel === channel;
}

/** The row id for a channel's ephemeral draft line. F-A1: this used to be the
 *  constant "draft-live", so in Meeting mode the two channels' drafts were two
 *  chunks under one React key. */
function draftRowId(
  uid: number,
  channel: "mic" | "system" | undefined,
  sessionId: string | undefined,
): string {
  return `draft-${sessionId ?? "legacy"}-${channel ?? "live"}-${uid}`;
}

/**
 * WP-H4: drop this channel's draft-tier stability bookkeeping alongside its
 * draft chunk(s). `committed`/`confirmed` already strip the channel's draft
 * ROWS defensively when a real utterance for that channel arrives (the same
 * belt-and-suspenders as `draft_retract`, in case retract wasn't sent or
 * arrived out of order) -- leaving stale StabilityState behind after that
 * would let the NEXT utterance's draft_asr get judged for token agreement
 * against a wholly unrelated PREVIOUS utterance's tail, since the draft uid
 * (-1 for mic, -1,000,001 for system) is a fixed per-channel constant reused
 * every utterance, not a fresh id.
 */
function clearChannelDraftStability(
  chunks: readonly TranscriptChunk[],
  draftStability: Readonly<Record<string, StabilityState>>,
  channel: "mic" | "system" | undefined,
  sessionId: string | undefined,
): Record<string, StabilityState> {
  const staleUids = chunks
    .filter((c) =>
      c.draft
      && c.uid != null
      && c.sessionId === sessionId
      && draftBelongsToChannel(c, channel)
    )
    .map((c) => c.uid as number);
  if (staleUids.length === 0) return draftStability;
  const next = { ...draftStability };
  for (const uid of staleUids) delete next[transcriptRowId(sessionId, uid)];
  return next;
}

function clearLiveHypothesisForRow(state: Pick<AppState, "activeSessionId">, sessionId: string | undefined) {
  if (state.activeSessionId !== null && sessionId !== state.activeSessionId) return {};
  return { hypothesis: "", hypothesisLang: "" as const, hypothesisStability: INITIAL_STABILITY_STATE };
}

/**
 * 2026-08-08 audit (F-12): drop every provisional caption.
 *
 * Called when capture ends (`status:stopped`) and when the session seals. The
 * live hypothesis and the ephemeral draft rows are predictions about an
 * utterance still in progress; after the meeting has ended nothing will ever
 * confirm or correct them, and a half-sentence left on screen reads exactly
 * like a real transcript line while being the one thing on screen that was
 * never written to disk.
 */
function retractProvisional(state: Pick<AppState, "chunks" | "hypothesis">): {
  chunks?: TranscriptChunk[];
  hypothesis: string;
  hypothesisLang: "";
  hypothesisStability: StabilityState;
  draftStability: Record<string, StabilityState>;
} {
  const chunks = state.chunks.some((c) => c.draft)
    ? state.chunks.filter((c) => !c.draft)
    : undefined;
  // WP-H4: every provisional caption's stability bookkeeping goes with it --
  // nothing will ever confirm or correct a hypothesis/draft after this, so
  // there is nothing left for a later hypothesis to be judged against.
  return {
    ...(chunks ? { chunks } : {}),
    hypothesis: "", hypothesisLang: "",
    hypothesisStability: INITIAL_STABILITY_STATE,
    draftStability: {},
  };
}

// How many sessions' committed counters to retain. The counters exist because
// `chunks` is capped (HISTORY_CAP) and a long meeting therefore under-reports
// itself; they are a handful of integers, but they must not grow forever
// either.
const SESSION_COUNT_CAP = 32;

function bumpSessionCount(
  counts: Readonly<Record<string, number>>,
  sessionId: string | undefined
): Record<string, number> {
  const key = sessionId ?? "";
  const next = { ...counts, [key]: (counts[key] ?? 0) + 1 };
  const keys = Object.keys(next);
  if (keys.length <= SESSION_COUNT_CAP) return next;
  for (const stale of keys.slice(0, keys.length - SESSION_COUNT_CAP)) delete next[stale];
  return next;
}

/**
 * How many utterances the sealed session actually produced.
 *
 * NOT `chunks.length`: that array is capped at HISTORY_CAP and spans every
 * meeting still in memory, so a two-hour meeting reported "500 utterances" and
 * a meeting recorded after a previous one reported both. The per-session
 * counter is incremented once per committed row and is uncapped.
 *
 * The fallback covers a legacy sidecar that stamps no session id anywhere: the
 * untagged rows in memory are then the only evidence there is.
 */
export function committedCountForSession(
  state: Pick<AppState, "chunks" | "sessionCommittedCounts">,
  sessionId: string
): number {
  const tracked = state.sessionCommittedCounts[sessionId];
  if (tracked != null) return tracked;
  return state.chunks.filter(
    (c) => !c.draft && !c.isHypothesis && c.sessionId == null
  ).length;
}

export interface OpenItemCounts {
  candidates: number;
  confirmed: number;
  rejected: number;
}

export interface TranscriptSlice {
  chunks: TranscriptChunk[];
  /** Derived only when translation rows change, so Header's reliability
   * selector is O(1) on high-frequency meter/hypothesis traffic. */
  unsavedTranslationSessions: Record<string, true>;
  hypothesis: string;
  hypothesisLang: "ko" | "en" | "";
  /**
   * WP-H4 (2026-08-19): LocalAgreement-2 bookkeeping for the live hypothesis
   * line. Not rendered directly -- `hypothesis` above already holds the
   * stabilized display text this produces (stabilizePartial,
   * lib/captionStability.ts). Reset on committed/confirmed and on
   * meeting-end retraction (retractProvisional) so the next utterance is
   * judged only on its own hypotheses.
   */
  hypothesisStability: StabilityState;
  /**
   * WP-H4: the same per-session and per-uid, for each channel's draft-tier ASR caption
   * (draft_asr). Entries are removed when their draft row is finalized
   * (superseded by a committed/confirmed row) or explicitly retracted.
   */
  draftStability: Record<string, StabilityState>;
  metrics: LatencyMetrics | null;
  authoritativeSpeakerCount: number | null;
  // F3 (2026-08-04): live open-items chip/badge state. `openItemUids` is the
  // UNION of every uid ever cited by a broadcast candidate this session --
  // string-normalized (never coerced to number, CONTRACTS.md's "Open items"
  // §3.4 trap) so `String(chunk.uid)` comparisons in TranscriptPanel/Footer
  // work regardless of whether the wire sent a string or number.
  openItemUids: string[];
  openItemCounts: OpenItemCounts;
  openItemsReconciled: boolean;
  /**
   * 2026-08-08 audit (F-10): committed utterances per session id, uncapped.
   * `chunks` is a bounded display window that also outlives the meeting it
   * belongs to; this is the count. Keyed by session id, with "" for rows a
   * legacy sidecar left untagged.
   */
  sessionCommittedCounts: Record<string, number>;

  clearChunks: () => void;
  handleSidecarMessage: (msg: SidecarMessage) => void;
}

const EMPTY_OPEN_ITEM_COUNTS: OpenItemCounts = { candidates: 0, confirmed: 0, rejected: 0 };

export const createTranscriptSlice: StateCreator<AppState, [], [], TranscriptSlice> = (
  set,
  get
) => {
  const earlyFinals = new Map<string, SidecarMessage>();
  return {
  chunks: [],
  unsavedTranslationSessions: {},
  hypothesis: "",
  hypothesisLang: "",
  hypothesisStability: INITIAL_STABILITY_STATE,
  draftStability: {},
  metrics: null,
  authoritativeSpeakerCount: null,
  openItemUids: [],
  openItemCounts: EMPTY_OPEN_ITEM_COUNTS,
  openItemsReconciled: false,
  sessionCommittedCounts: {},

  clearChunks: () => {
    earlyFinals.clear();
    chunkCounter = 0;
    set({
      chunks: [], hypothesis: "", hypothesisLang: "", authoritativeSpeakerCount: null,
      openItemUids: [], openItemCounts: EMPTY_OPEN_ITEM_COUNTS, openItemsReconciled: false,
      sessionCommittedCounts: {},
      unsavedTranslationSessions: {},
      hypothesisStability: INITIAL_STABILITY_STATE, draftStability: {},
    });
  },

  handleSidecarMessage: (msg: SidecarMessage) => {
    // F3 §8.3: reconciliation's own completion signal must survive
    // activeSessionId/viewedSessionId/stopPendingSessionId all having
    // already cleared by the time it arrives, up to ~1 minute after Stop
    // (the same class of problem post_job_update/post_job_complete solve by
    // full exclusion from SESSION_SCOPED_MESSAGE_TYPES -- session_state
    // can't be excluded wholesale since its OTHER payloads genuinely need
    // scoping, e.g. never starting/stopping capture for a reviewed
    // historical session). Checked BEFORE the gate, unconditionally.
    if (
      msg.type === "session_state"
      && msg.phase === "open_items"
      && msg.state === "complete"
    ) {
      set({ openItemsReconciled: true });
    }
    // Notes can settle after Stop or while a newer meeting is active. The
    // note reducer correlates the exact pending request and session itself.
    if (msg.type === "error" && msg.code === "note_rejected") {
      if (msg.cmd !== "notes_read") get().applyNoteSaveReply(msg as unknown as Record<string, unknown>);
      return;
    }
    if (!isSidecarMessageForVisibleSession(msg, get())) return;
    if (typeof msg.session_id === "string" && msg.session_id
      && (!get().noteSessionRecovered || msg.session_id !== get().activeSessionId) && (
      msg.type === "session_resumed_as_new"
      || (msg.type === "session_state" && (msg.state === "starting" || msg.state === "recording"))
      || (msg.type === "status" && msg.status === "recording")
    )) {
      get().switchNoteSession(msg.session_id);
    }
    switch (msg.type) {
      case "hypothesis": {
        const raw = msg.text || "";
        const lang = msg.language === "ko" || msg.language === "en" ? msg.language : "";
        // WP-H4: LocalAgreement-2 stabilization (a) + the normalized-no-op
        // repaint gate (b). Most hypothesis messages only add an unstable
        // tail that stabilizePartial holds back, so the no-op branch below
        // is the common case, not the exception -- a skipped write is a
        // skipped render for every subscriber (principally TranscriptPanel's
        // live line).
        set((s) => {
          const { state: hypothesisStability, display } = stabilizePartial(
            s.hypothesisStability, raw, STABILITY_N
          );
          if (
            normalizeCaptionText(display) === normalizeCaptionText(s.hypothesis)
            && lang === s.hypothesisLang
          ) {
            // hypothesisStability still has to persist every call (even a
            // no-op one) so a later hypothesis is judged against the true
            // recent window -- but hypothesis/hypothesisLang are
            // deliberately NOT included here, so a subscriber selecting only
            // those two (TranscriptPanel's useShallow) sees no change at all.
            return { hypothesisStability };
          }
          return { hypothesis: display, hypothesisLang: lang, hypothesisStability };
        });
        break;
      }

      case "committed": {
        if (!msg.full_text || !msg.full_text.trim()) break;
        const detectedLang = parseLang(msg.language);
        set((s) => {
          // Uids restart for every meeting. Upsert only the exact
          // (session, uid) row so a recovered-as-new meeting cannot rewrite
          // the previous meeting's uid 1 in place.
          const sessionId = messageSessionId(msg, s);
          const existing = s.chunks.some((c) =>
            isTranscriptRowForMessage(c, msg.id, msg, s)
          );
          if (existing) {
            return {
              chunks: s.chunks.map((c) =>
                isTranscriptRowForMessage(c, msg.id, msg, s)
                  ? {
                      ...c,
                      original: msg.full_text as string,
                      // FIX #4: only override language when explicitly provided;
                      // a streaming update that omits (or garbles) `language`
                      // must not flip ko→en, nor blank out a known language.
                      language: parseLang(msg.language) ?? c.language,
                      direction: (msg.direction as "en-ko" | "ko-en" | undefined) ?? c.direction,
                      speaker: msg.speaker ?? c.speaker,
                      speakerColor: msg.speakerColor ?? c.speakerColor,
                      channel: msg.channel ?? c.channel,
                      isHypothesis: false,
                      // FIX #5: do not force pending true on upsert. Preserve the
                      // existing pending so an out-of-order final `translation`
                      // (done:true) that already cleared it stays cleared. Only set
                      // pending when the chunk has no translation yet.
                      pending: c.translation ? c.pending : false,
                    }
                  : c
              ),
              ...clearLiveHypothesisForRow(s, sessionId),
            };
          }
          // 2026-08-08 audit (A2): only THIS channel's draft counts. The other
          // channel's live caption is still live, and treating it as the line
          // this chunk replaced would give this row the draft's quick-fade
          // entrance for something it had nothing to do with.
          const hadDraft = s.chunks.some(
            (c) => c.draft
              && c.sessionId === sessionId
              && draftBelongsToChannel(c, msg.channel)
          );
          const chunk: TranscriptChunk = {
            id: msg.id != null
              ? transcriptRowId(sessionId, msg.id)
              : `chunk-${++chunkCounter}`,
            uid: msg.id,
            channel: msg.channel,
            sessionId,
            timestamp: msg.timestamp || Date.now(),
            speaker: msg.speaker,
            speakerColor: msg.speakerColor,
            original: msg.full_text as string,
            translation: "",
            isHypothesis: false,
            language: detectedLang,
            direction: msg.direction as TranslationDirection | undefined,
            pending: false,
            justReplacedDraft: hadDraft,
          };
          return {
            // V22: drop the ephemeral live-draft line — the real
            // committed/confirmed line for this utterance now supersedes it.
            // Scoped to this channel (A2): the other pipeline's draft belongs
            // to an utterance nobody has finished saying yet.
            chunks: [
              ...s.chunks
                .slice(-(HISTORY_CAP - 1))
                .filter((c) => !(
                  c.draft
                  && c.sessionId === sessionId
                  && draftBelongsToChannel(c, msg.channel)
                )),
              chunk,
            ],
            ...clearLiveHypothesisForRow(s, sessionId),
            // WP-H4: this channel's draft-tier stability goes with its rows.
            draftStability: clearChannelDraftStability(
              s.chunks, s.draftStability, msg.channel, sessionId
            ),
            sessionCommittedCounts: bumpSessionCount(s.sessionCommittedCounts, sessionId),
          };
        });
        break;
      }

      case "confirmed": {
        if (!msg.text || !msg.text.trim()) break;
        const detectedLang = parseLang(msg.language);
        if (typeof msg.speaker_count === "number") {
          set({ authoritativeSpeakerCount: msg.speaker_count });
        }
        set((s) => {
          // Uids are unique only inside their session. A new session commonly
          // starts back at 1, including the resume-as-new recovery path.
          const sessionId = messageSessionId(msg, s);
          const existing = s.chunks.some((c) =>
            isTranscriptRowForMessage(c, msg.id, msg, s)
          );
          if (existing) {
            return {
              chunks: s.chunks.map((c) =>
                isTranscriptRowForMessage(c, msg.id, msg, s)
                  ? {
                      ...c,
                      original: msg.text as string,
                      translation: isCleanTranslation(msg.translation, msg.direction ?? c.direction)
                        ? msg.translation
                        : c.translation,
                      // FIX #4: only override language when explicitly provided;
                      // a streaming update that omits (or garbles) `language`
                      // must not flip ko→en, nor blank out a known language.
                      language: parseLang(msg.language) ?? c.language,
                      direction: (msg.direction as "en-ko" | "ko-en" | undefined) ?? c.direction,
                      speaker: msg.speaker ?? c.speaker,
                      speakerColor: msg.speakerColor ?? c.speakerColor,
                      channel: msg.channel ?? c.channel,
                      ...audioSpanOf(msg),
                      speakerProvisional: msg.speaker_provisional ?? c.speakerProvisional,
                      unclear: msg.unclear === true ? true : msg.unclear === false ? undefined : c.unclear,
                      // A re-sent row carries incomplete_clause:false; that clears the style.
                      incompleteClause: msg.incomplete_clause === true ? true
                        : msg.incomplete_clause === false ? undefined : c.incompleteClause,
                      isHypothesis: false,
                      // FIX #5: do not force pending true on upsert. Preserve the
                      // existing pending so an out-of-order final `translation`
                      // (done:true) that already cleared it stays cleared. Only set
                      // pending when the chunk has no translation yet.
                      pending:
                        msg.thought_complete === true
                          ? isCleanTranslation(msg.translation, msg.direction ?? c.direction) || c.translation
                            ? c.pending
                            : true
                          : false,
                    }
                  : c
              ),
              ...clearLiveHypothesisForRow(s, sessionId),
            };
          }
          // A2: this channel's draft only — see the matching note in `committed`.
          const hadDraft = s.chunks.some(
            (c) => c.draft
              && c.sessionId === sessionId
              && draftBelongsToChannel(c, msg.channel)
          );
          const chunk: TranscriptChunk = {
            id: msg.id != null
              ? transcriptRowId(sessionId, msg.id)
              : `chunk-${++chunkCounter}`,
            uid: msg.id,
            channel: msg.channel,
            ...audioSpanOf(msg),
            sessionId,
            timestamp: msg.timestamp || Date.now(),
            speaker: msg.speaker,
            speakerColor: msg.speakerColor,
            speakerProvisional: msg.speaker_provisional,
            original: msg.text as string,
            translation: isCleanTranslation(msg.translation, msg.direction) ? msg.translation : "",
            isHypothesis: false,
            language: detectedLang,
            direction: msg.direction as TranslationDirection | undefined,
            pending: msg.thought_complete === true,
            justReplacedDraft: hadDraft,
            ...(msg.unclear === true ? { unclear: true } : {}),
            ...(msg.incomplete_clause === true ? { incompleteClause: true } : {}),
          };
          return {
            // V22: drop the ephemeral live-draft line — the real
            // committed/confirmed line for this utterance now supersedes it.
            // Scoped to this channel (A2).
            chunks: [
              ...s.chunks
                .slice(-(HISTORY_CAP - 1))
                .filter((c) => !(
                  c.draft
                  && c.sessionId === sessionId
                  && draftBelongsToChannel(c, msg.channel)
                )),
              chunk,
            ],
            ...clearLiveHypothesisForRow(s, sessionId),
            // WP-H4: this channel's draft-tier stability goes with its rows.
            draftStability: clearChannelDraftStability(
              s.chunks, s.draftStability, msg.channel, sessionId
            ),
            sessionCommittedCounts: bumpSessionCount(s.sessionCommittedCounts, sessionId),
          };
        });
        if (msg.session_id && Number.isSafeInteger(msg.id) && msg.id !== undefined) {
          const key = transcriptRowId(msg.session_id, msg.id);
          const early = earlyFinals.get(key);
          if (early) {
            earlyFinals.delete(key);
            get().handleSidecarMessage(early);
          }
        }
        break;
      }

      case "translation_partial":
      case "translation": {
        const done = msg.type === "translation";
        if (done && msg.session_id && Number.isSafeInteger(msg.id) && msg.id !== undefined) {
          const state = get();
          if (!state.chunks.some((chunk) => isTranscriptRowForMessage(chunk, msg.id, msg, state))) {
            // A fast final can beat the source broadcast after durable admission.
            // Buffer only session-bound finals and replay through the normal validator.
            const key = transcriptRowId(msg.session_id, msg.id);
            earlyFinals.set(key, msg);
            if (earlyFinals.size > HISTORY_CAP) {
              const oldest = earlyFinals.keys().next();
              if (!oldest.done) earlyFinals.delete(oldest.value);
            }
            break;
          }
        }
        // 2026-08-08 audit (F-11): a rejected PARTIAL is simply not shown yet —
        // the final still has a chance, and the row keeps saying "translating…".
        // A rejected FINAL is the end of the line for this utterance, and the
        // row has to SAY so. Dropping it silently (what this did) left either a
        // blank under the source or, worse, whatever stale text was already
        // there — and for the ko-en passthrough it previously left the Korean
        // source rendered under an "EN" badge.
        let rendered = false;
        set((s) => {
          const chunks = s.chunks.map((c) => {
            // FIX (P2): guard against id-less translations. Without the `msg.id != null`
            // check, `undefined === undefined` matches every id-less chunk, letting one
            // id-less translation overwrite all of them.
            if (!isTranscriptRowForMessage(c, msg.id, msg, s)) return c;
            if (!isCleanTranslation(msg.translation, msg.direction ?? c.direction)) {
              if (!done) return c;
              // The sidecar also sends a final-shaped placeholder before retry.
              // Neither that nor an unavailable result is a rendered translation.
              const retrying = msg.recoverable === true && !msg.error;
              return {
                ...c,
                translation: "",
                error: retrying ? undefined : msg.error || UNUSABLE_TRANSLATION,
                translationUnsaved: false,
                pending: retrying,
              };
            }
            rendered = true;
            return {
              ...c,
              translation: msg.translation,
              error: msg.error,
              // A later successful final is authoritative and clears an
              // earlier retry badge; only an explicit wire signal sets it.
              translationUnsaved: msg.translation_unsaved === true,
              pending: done ? false : c.pending,
            };
          });
          return {
            chunks,
            unsavedTranslationSessions: unsavedTranslationSessions(chunks),
          };
        });
        // CM.005: the ninth and last stage of the capture->render span. It
        // fires only when the final translation actually landed on a chunk
        // that is IN the rendered transcript — an unmatched id, a rejected
        // translation, or a filtered session leaves the span open, which is
        // exactly the "or the run is invalid" half of the acceptance.
        if (done && rendered) emitUiSpanStage("ui_render_committed", msg.trace_ids);
        break;
      }

      case "terminal_translation": {
        const resultSha = msg.result_bundle_sha256;
        const manifestSha = msg.manifest_sha256;
        const payloadSha = msg.payload_sha256;
        const deliveryUid = msg.delivery_uid;
        const jobId = msg.job_id;
        const direction = msg.direction;
        const language = parseLang(msg.language);
        const channel = msg.channel;
        if (
          msg.id == null
          || !Number.isSafeInteger(msg.id)
          || msg.id < 0
          || typeof msg.session_id !== "string"
          || !msg.session_id
          || typeof jobId !== "string"
          || !jobId
          || typeof msg.text !== "string"
          || !msg.text
          || typeof msg.translation !== "string"
          || !isCleanTranslation(msg.translation, direction)
          || (direction !== "ko-en" && direction !== "en-ko"
            && direction !== "zh-en" && direction !== "zh-ko")
          || language !== direction.split("-", 1)[0]
          || (channel !== "mic" && channel !== "system")
          || typeof msg.speaker !== "string"
          || !msg.speaker
          || typeof resultSha !== "string"
          || !SHA256_HEX.test(resultSha)
          || typeof manifestSha !== "string"
          || !SHA256_HEX.test(manifestSha)
          || typeof payloadSha !== "string"
          || !SHA256_HEX.test(payloadSha)
          || typeof deliveryUid !== "string"
          || deliveryUid !== `translation:${resultSha}`
        ) {
          break;
        }
        const terminalDelivery = {
          uid: deliveryUid,
          jobId,
          resultBundleSha256: resultSha,
          manifestSha256: manifestSha,
          payloadSha256: payloadSha,
        };
        let rendered = false;
        set((s) => {
          const sessionId = msg.session_id as string;
          const recoveredPersistenceError =
            s.sidecarErrorCode === "final_result_persistence_failed"
              ? { sidecarError: null, sidecarErrorCode: null }
              : {};
          const existing = s.chunks.some((c) =>
            isTranscriptRowForMessage(c, msg.id, msg, s)
          );
          rendered = true;
          if (existing) {
            const chunks: TranscriptChunk[] = s.chunks.map((c) =>
              isTranscriptRowForMessage(c, msg.id, msg, s)
                ? {
                    ...c,
                    original: msg.text as string,
                    translation: msg.translation as string,
                    language,
                    direction: direction as "ko-en" | "en-ko",
                    speaker: msg.speaker,
                    channel,
                    isHypothesis: false,
                    pending: false,
                    error: undefined,
                    translationUnsaved: false,
                    terminalDelivery,
                  }
                : c
            );
            return {
              chunks,
              unsavedTranslationSessions: unsavedTranslationSessions(chunks),
              ...clearLiveHypothesisForRow(s, sessionId),
              ...recoveredPersistenceError,
            };
          }
          const hadDraft = s.chunks.some(
            (c) => c.draft
              && c.sessionId === sessionId
              && draftBelongsToChannel(c, channel)
          );
          const chunk: TranscriptChunk = {
            id: transcriptRowId(sessionId, msg.id as number),
            uid: msg.id,
            channel,
            sessionId,
            timestamp: Date.now(),
            speaker: msg.speaker,
            original: msg.text as string,
            translation: msg.translation as string,
            isHypothesis: false,
            language,
            direction,
            pending: false,
            justReplacedDraft: hadDraft,
            terminalDelivery,
          };
          const chunks = [
            ...s.chunks
              .slice(-(HISTORY_CAP - 1))
              .filter((c) => !(
                c.draft
                && c.sessionId === sessionId
                && draftBelongsToChannel(c, channel)
              )),
            chunk,
          ];
          return {
            chunks,
            unsavedTranslationSessions: unsavedTranslationSessions(chunks),
            ...clearLiveHypothesisForRow(s, sessionId),
            draftStability: clearChannelDraftStability(
              s.chunks, s.draftStability, channel, sessionId
            ),
            sessionCommittedCounts: bumpSessionCount(
              s.sessionCommittedCounts, sessionId
            ),
            ...recoveredPersistenceError,
          };
        });
        if (rendered) emitUiSpanStage("ui_render_committed", msg.trace_ids);
        break;
      }

      case "transcript_incomplete":
        // The pipeline shed audio before transcription: speech is missing from
        // the text (the recording itself is intact). Lifecycle only; no notice.
        set((state) => ({
          sessionLifecycle: (
            state.sessionLifecycle.sessionId === msg.session_id
            || state.activeSessionId === msg.session_id
          )
            ? {
              ...state.sessionLifecycle,
              sessionId: msg.session_id ?? state.sessionLifecycle.sessionId,
              transcriptIncomplete: true,
            }
            : state.sessionLifecycle,
        }));
        break;

      case "metrics":
        set((state) => ({
          metrics: {
            stt_p50: msg.stt_p50 ?? 0,
            stt_p95: msg.stt_p95 ?? 0,
            mt_first_p50: msg.mt_first_p50 ?? 0,
            mt_total_p50: msg.mt_total_p50 ?? 0,
            e2e_p50: msg.e2e_p50 ?? 0,
            e2e_p95: msg.e2e_p95 ?? 0,
            count: msg.count ?? 0,
            audio_dropped_ms: msg.audio_dropped_ms,
            transcript_incomplete: msg.transcript_incomplete,
            sleep_events: msg.sleep_events,
            clip_ratio: msg.clip_ratio,
            draft_dropped_ms: msg.draft_dropped_ms,
            audio_shed_count: msg.audio_shed_count,
            shed_burst_seq: msg.shed_burst_seq,
            draft_asr_failures: msg.draft_asr_failures,
            draft_mt_failures: msg.draft_mt_failures,
            draft_final_divergence: msg.draft_final_divergence,
            draft_asr_resource_sample: msg.draft_asr_resource_sample,
            thermal_state: msg.thermal_state,
            pressure_state: msg.pressure_state,
            audio_queue_age_p99: msg.audio_queue_age_p99,
            scheduler_queue_ms_p95: msg.scheduler_queue_ms_p95,
            event_loop_lag_p99: msg.event_loop_lag_p99,
            active_resource_job: msg.active_resource_job,
            deferred_job_count: msg.deferred_job_count,
            deferred_job_lifetime_total: msg.deferred_job_lifetime_total,
            runtime_version: msg.runtime_version,
            model_digest: msg.model_digest,
            channels: msg.channels,
          },
          sessionLifecycle: msg.transcript_incomplete === true && (
            state.sessionLifecycle.sessionId === msg.session_id
            || state.activeSessionId === msg.session_id
          )
            ? {
              ...state.sessionLifecycle,
              sessionId: msg.session_id ?? state.sessionLifecycle.sessionId,
              transcriptIncomplete: true,
            }
            : state.sessionLifecycle,
        }));
        break;

      case "audio_level":
        // 2026-08-06 audit (L-4): published, not stored. This is the packaged
        // app's only meter producer (~4×/sec, MALBIT_LEVEL_MSG) and it used to
        // be a store write, so it re-rendered every whole-store subscriber
        // four times a second for a canvas that repaints from its own rAF
        // loop. Tagged levels belong to the active capture, including when
        // the user is viewing a different session.
        publishAudioLevel(
          msg.level || 0,
          msg.channel === "mic" || msg.channel === "system" ? msg.channel : "mixed",
        );
        break;

      case "status":
        if (msg.status === "recovering") {
          // TCP is open, but the sidecar is still reconciling crash-owned
          // session state. Keep Record disabled until capture_ready is
          // explicitly published; otherwise a native helper can begin
          // streaming into a session the recovery cursor has not fenced yet.
          set({
            connectionStatus: "connected",
            captureReady: false,
            sidecarReady: false,
          });
        } else if (msg.status === "warming_translation") {
          // R-14: the sidecar used to announce "ready" while Ollama still had
          // 10-30s of model load ahead of it, so the first utterance of a cold
          // session silently paid for it. Capture genuinely IS ready here --
          // only translation is not -- so recording stays available and this
          // says the one true thing the user can act on: wait a moment, or
          // start anyway and expect the first translation to lag.
          set((state) => ({
            connectionStatus: "connected",
            captureReady: true,
            sidecarReady: true,
            ...clearEngineBanner(state),
          }));
        } else if (msg.status === "ready") {
          set((state) => ({
            connectionStatus: "connected", captureReady: true,
            sidecarReady: true,
            ...clearEngineBanner(state),
          }));
        } else if (msg.status === "recording") {
          // P0-8 (Jul 21 follow-up audit): the server owns session truth and
          // reports an ACTIVE recording session on (re)connect. A client that
          // dropped and reconnected must OBSERVE/RESUME it. Recording proves
          // capture admission, not speech-model health: capture-before-model
          // deliberately preserves audio while the model loads, and the Aug 10
          // incident produced a recording session whose model metadata was
          // unavailable. Preserve the independently reported readiness bit so
          // the HUD can say "Saving audio — speech unavailable" instead of
          // claiming that live translation exists.
          set((state) => ({
            connectionStatus: "connected",
            captureReady: true,
            ...(state.sidecarReady ? clearEngineBanner(state) : {}),
            // 2026-08-08 audit (A3): `msg.session_id ?? null` used to NULL the
            // active session for any id-less `status:recording` — and the
            // sidecar sends those. Losing the id mid-meeting breaks Stop
            // (HUD.performStopRecording reads it), the wrap-up's open trigger,
            // and the stop-confirm's session binding, i.e. exactly the damage
            // the `stopped` branch one case below was already careful about.
            // An id-less status is a message with nothing to say about
            // identity, so it says nothing about identity.
            activeSessionId: msg.session_id ?? state.activeSessionId,
            ...(msg.recording
              ? {
                isRecording: true,
                recordingStartedAt: state.isRecording
                  && (!msg.session_id || !state.activeSessionId || msg.session_id === state.activeSessionId)
                  ? state.recordingStartedAt ?? Date.now()
                  : Date.now(),
                capturePending: false,
              }
              : {}),
          }));
        } else if (msg.status === "stopped") {
          set((state) => ({
            isRecording: false,
            recordingStartedAt: null,
            capturePending: false,
            activeSessionId:
              !msg.session_id || state.activeSessionId === msg.session_id
                ? null
                : state.activeSessionId,
            // 2026-08-08 audit (F-12): retract every provisional caption.
            //
            // `hypothesis` and the ephemeral draft rows are guesses about an
            // utterance that is still being spoken. Once capture has stopped
            // nothing will ever confirm or correct them, so leaving them up
            // strands a half-sentence on screen after the meeting ended —
            // indistinguishable from a real transcript line, and never written
            // to disk. Their persisted finals, if the utterance got that far,
            // are already in `chunks` as committed rows.
            ...retractProvisional(state),
          }));
        } else if (msg.status === "loading") {
          // Once crash recovery explicitly opens the capture gate, recording
          // is safe even while STT/MT are loading. Older sidecars omit the
          // field and keep their established connected behavior.
          set({
            connectionStatus: "connected",
            captureReady: msg.capture_ready !== false,
            sidecarReady: false,
          });
        } else if (msg.status === "error" && msg.capture_ready === true) {
          // The terminal speech error can be the first snapshot on reconnect,
          // after the server has already opened durable capture.
          set({
            connectionStatus: "connected",
            captureReady: true,
            sidecarReady: false,
          });
        } else if (msg.status === "error" && msg.capture_ready === false) {
          set({
            connectionStatus: "connected",
            captureReady: false,
            sidecarReady: false,
            sidecarError: msg.detail
              || "Recovery unverified — recording blocked",
            sidecarErrorCode: null,
          });
        }
        break;

      case "ack": {
        // Windows: a Stop repeated after the sidecar already sealed the meeting is answered
        // by this ack, not by a second "sealed" broadcast.
        if (/Windows/.test(navigator.userAgent) && msg.cmd === "stop" && msg.state === "sealed"
          && msg.session_id === get().stopPendingSessionId) {
          set({ stopPendingSessionId: null });
          break;
        }
        // E-10: the wrap-up's verification flow counts a line as saved only
        // when the sidecar says it wrote it. SessionBrowser's own correction
        // editor goes through Tauri and never produces this ack, so there is
        // nothing to disambiguate here.
        if (msg.cmd === "correction") {
          get().applyCorrectionReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "change_review_confirm") {
          get().applyChangeVerdict(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "note_event") {
          get().applyNoteSaveReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "rename_speaker") {
          get().applySpeakerRenameReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "delete_dictionary_term" || msg.cmd === "set_dictionary_term_enabled"
            || msg.cmd === "reload_glossary") {
          get().applyPreferencesMessage(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "dictionary_term" || msg.cmd === "glossary_term") {
          get().applyTermWriteReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "post_job_retry") {
          get().applyPostJobRetryReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.cmd === "confirm_candidate_term") {
          // WP-G5: success is terminal for this candidate_id exactly like the
          // error branch below (protocol_handlers.py's confirm_candidate_term
          // branch never retries) -- take it out of the review queue either
          // way. `added: false` still means "handled, no write needed" (e.g.
          // the term was already present) rather than a failure, so it gets
          // the same quiet toast as a real write, not the error path.
          const candidateId = typeof msg.candidate_id === "string" ? msg.candidate_id : "";
          const requestId = typeof msg.request_id === "string" ? msg.request_id : undefined;
          if (
            !candidateId || !requestId
            || get().pendingTermCandidateRequests[candidateId] !== requestId
            || get().pendingTermCandidateActions[candidateId] !== msg.action
          ) break;
          get().resolveTermCandidateWrite(candidateId, requestId);
          break;
        }
        break;
      }

      case "speaker_count_update":
        if (typeof msg.count === "number") {
          set({ authoritativeSpeakerCount: msg.count });
        }
        break;

      case "revision": {
        // V23 (Meeting Plan V2): the second-thought pass replaced a line's
        // translation using the following utterance as context. Replace in
        // place (retranslation UX), monotonically by rev, keyed for a crossfade.
        // Additive — an older sidecar never sends this.
        if (msg.id == null || !msg.translation) break;
        const rev = msg.rev ?? 1;
        set((s) => ({
          chunks: s.chunks.map((c) =>
            isTranscriptRowForMessage(c, msg.id, msg, s) && rev > (c.rev ?? 0)
              ? { ...c, translation: msg.translation as string, rev, revisedAt: Date.now() }
              : c
          ),
        }));
        break;
      }

      case "asr_revision": {
        // M-53: a source correction is one indivisible pair. Match all three
        // pieces of row identity because uids are only meaningful inside a
        // session/channel, then advance only the source-revision sequence.
        // The wire may also contain private diagnostics such as previous_text;
        // none of them is copied into frontend state.
        if (!isValidAsrRevisionMessage(msg)) break;
        set((s) => {
          const index = s.chunks.findIndex(
            (chunk) => chunk.uid === msg.id
              && chunk.channel === msg.channel
              && chunk.sessionId === msg.session_id
          );
          if (index < 0) return s;
          const current = s.chunks[index];
          if (msg.rev <= (current.asrRevision ?? 0)) return s;

          const chunks = [...s.chunks];
          chunks[index] = {
            ...current,
            original: msg.text,
            translation: msg.translation,
            language: msg.language,
            direction: msg.direction,
            asrRevision: msg.rev,
            error: undefined,
            pending: false,
          };
          return { chunks };
        });
        break;
      }

      case "overlap_update": {
        // 2026-07-25 (MALBIT_OVERLAP_LIVE): a background per-utterance check
        // found crosstalk. Arrives AFTER the line is already shown — tag-only,
        // never suppresses/delays the live translation. Additive — an older
        // sidecar (or the flag off, the default) never sends this.
        if (msg.id == null || msg.crosstalk == null) break;
        set((s) => ({
          chunks: s.chunks.map((c) =>
            isTranscriptRowForMessage(c, msg.id, msg, s)
              ? { ...c, crosstalk: msg.crosstalk, overlapRatio: msg.overlap_ratio }
              : c
          ),
        }));
        break;
      }

      // V22 (Meeting Plan V2): Apple on-device DRAFT tier. A single ephemeral
      // live line (uid −1) shows a fast rough caption/translation while the
      // utterance is still being spoken; the real committed/confirmed line
      // then replaces it (handled in those cases above). Additive — an older
      // sidecar never sends these, so nothing changes when drafts are off.
      case "draft_asr": {
        if (!msg.text || !msg.text.trim()) break;
        const draftUid = msg.id ?? DRAFT_UID;
        set((s) => {
          const sessionId = messageSessionId(msg, s);
          // WP-H4(a): the draft-tier ASR caption gets the same LocalAgreement-2
          // treatment as the hypothesis line. The same channel uid is reused
          // across meetings, so index by the exact session and uid.
          const stabilityKey = transcriptRowId(sessionId, draftUid);
          const priorAsr = s.draftStability[stabilityKey] ?? INITIAL_STABILITY_STATE;
          const { state: nextAsr, display } = stabilizePartial(
            priorAsr, msg.text as string, STABILITY_N
          );
          const draftStability = { ...s.draftStability, [stabilityKey]: nextAsr };
          const detectedLang = parseLang(msg.language);
          const existing = s.chunks.find((c) =>
            c.draft && isTranscriptRowForMessage(c, draftUid, msg, s)
          );

          if (existing) {
            // WP-H4(b): no-op gate — keep the SAME chunks array (no new
            // chunk object) when nothing about this row visibly changed, so
            // TranscriptRow's memo sees an identical prop, not just an
            // identical-looking one.
            const unchanged =
              normalizeCaptionText(display) === normalizeCaptionText(existing.original)
              && (detectedLang ?? existing.language) === existing.language;
            if (unchanged) return { draftStability };
            return {
              draftStability,
              chunks: s.chunks.map((c) =>
                c.draft && isTranscriptRowForMessage(c, draftUid, msg, s)
                  ? { ...c, original: display, language: detectedLang, draft: true }
                  : c
              ),
            };
          }

          // WP-H4(a): the first draft_asr for a new utterance rarely has
          // anything stable yet (LocalAgreement-2 needs a second hypothesis
          // to agree against) — wait for real text before putting a row on
          // screen at all, rather than flashing an empty draft line for one
          // interval.
          if (!display) return { draftStability };

          const chunk: TranscriptChunk = {
            // 2026-08-08 audit (A1): the id used to be the constant
            // "draft-live". Meeting mode emits TWO draft uids (mic −1, system
            // −1,000,001), so both channels' drafts rendered under one React
            // key — duplicate keys, and whichever
            // one React reconciled second silently replaced the other.
            id: draftRowId(draftUid, msg.channel, sessionId),
            uid: draftUid,
            channel: msg.channel,
            sessionId,
            timestamp: Date.now(),
            original: display,
            translation: "",
            isHypothesis: false,
            language: detectedLang,
            pending: false,
            draft: true,
          };
          return { draftStability, chunks: [...s.chunks.slice(-(HISTORY_CAP - 1)), chunk] };
        });
        break;
      }

      case "draft_mt": {
        // A draft translation may only fill the draft line — never a real
        // one. WP-H4(b): normalized-no-op gate only — NOT the LocalAgreement
        // threshold draft_asr/hypothesis get. A draft translation is
        // regenerated wholesale by the MT step on each growing source
        // prefix, so it is not reliably prefix-stable the way ASR output is;
        // gating it on token-position agreement risks a translation that
        // never stabilizes (perpetually withheld) rather than a merely
        // flickery one.
        if (!msg.text) break;
        set((s) => {
          const draftUid = msg.id ?? DRAFT_UID;
          const existing = s.chunks.find((c) =>
            c.draft && isTranscriptRowForMessage(c, draftUid, msg, s)
          );
          if (
            !existing
            || normalizeCaptionText(existing.translation) === normalizeCaptionText(msg.text as string)
          ) {
            return {};
          }
          return {
            chunks: s.chunks.map((c) =>
              c.draft && isTranscriptRowForMessage(c, draftUid, msg, s)
                ? { ...c, translation: msg.text as string }
                : c
            ),
          };
        });
        break;
      }

      case "draft_retract": {
        const draftUid = msg.id ?? DRAFT_UID;
        set((s) => {
          // WP-H4: this uid's stability bookkeeping goes with its row —
          // the uid is a fixed per-channel constant reused every utterance,
          // so leaving it behind would let the NEXT utterance's draft_asr be
          // judged against this one's leftover tail.
          const draftStability = { ...s.draftStability };
          delete draftStability[transcriptRowId(messageSessionId(msg, s), draftUid)];
          return {
            chunks: s.chunks.filter((c) => !(
              c.draft && isTranscriptRowForMessage(c, draftUid, msg, s)
            )),
            draftStability,
          };
        });
        break;
      }

      // MX.003b (F-16): the two terminal answers to a delete. `purge_refused`
      // is an `error` and is routed in that case below.
      case "purge_preview":
      case "purge_done":
        get().applyPurgeMessage(msg as unknown as Record<string, unknown>);
        break;

      case "dictionary_terms":
      case "storage_status":
      case "retention_policy_preview":
      case "retention_policy_saved":
      case "storage_compaction_preview":
      case "storage_compaction_done":
      case "purge_expired_preview":
      case "purge_expired_done":
      case "retention_sweep_done":
        get().applyPreferencesMessage(msg as unknown as Record<string, unknown>);
        break;

      // Plan 14 (2026-08-19/20, self-learning glossary, WP-G2/G3): a
      // broadcast-only push, one per newly-qualified candidate, with no
      // corresponding frontend request — same shape as `dictionary_terms`
      // above, but routed to termLearningSlice.ts (a distinct concern from
      // the confirmed-rules list `dictionary_terms` feeds) rather than
      // preferencesSlice.
      case "term_candidate":
        get().applyTermCandidate(msg as unknown as Record<string, unknown>);
        break;

      case "storage_warning":
        // Storage level is not shown; only a recording that actually stops is.
        break;

      case "capture_durability_progress": {
        // Progress never changes capture lifecycle or ownership. An exact
        // recovery terminal leaves a persistent warning until acknowledged;
        // later storage success cannot establish that the fenced lane recovered.
        const sessionId = typeof msg.session_id === "string" ? msg.session_id : null;
        const episodeId = typeof msg.episode_id === "string" ? msg.episode_id : null;
        const operation = typeof msg.operation === "string" ? msg.operation : null;
        if (!sessionId || !episodeId || !operation) break;
        if (msg.status === "waiting") {
          set({ captureDurabilityProgress: { sessionId, episodeId, operation } });
        } else {
          set((state) => {
            const owner = state.captureDurabilityProgress;
            if (
              owner?.sessionId !== sessionId
              || owner.episodeId !== episodeId
              || owner.operation !== operation
            ) return {};
            return {
              captureDurabilityProgress: null,
              ...(msg.status === "recovery_required" ? {
                reliabilityIncidents: {
                  ...state.reliabilityIncidents,
                  captureRecovery: {
                    kind: "capture-recovery" as const,
                    sessionId,
                    ...(msg.source === "mic" || msg.source === "system" ? { source: msg.source } : {}),
                  },
                },
              } : {}),
            };
          });
        }
        break;
      }

      case "knowledge_sources":
      case "knowledge_imported":
      case "knowledge_deleted":
      case "knowledge_project":
      case "knowledge_health":
      case "knowledge_source_resolved":
        get().applyKnowledgeMessage(msg as unknown as Record<string, unknown>);
        break;

      case "session_resumed_as_new": {
        const sessionId = msg.session_id as string;
        if (sessionId !== get().activeSessionId) resetAudioLevel();
        // Identity rotation is one store commit. If the toast were the only
        // effect, every immediately-following lifecycle/translation message
        // for the replacement id would be rejected by the session gate. Keep
        // committed history from the sealed meeting, retract only provisional
        // state, and make uid reuse safe through the composite row keys above.
        set((state) => ({
          ...retractProvisional(state),
          activeSessionId: sessionId,
          viewedSessionId: null,
          stopPendingSessionId: null,
          isRecording: true,
          capturePending: false,
          recordingStartedAt: state.recordingStartedAt ?? Date.now(),
          metrics: null,
          authoritativeSpeakerCount: null,
          openItemUids: [],
          openItemCounts: EMPTY_OPEN_ITEM_COUNTS,
          openItemsReconciled: false,
          sessionLifecycle: {
            sessionId,
            state: "starting",
            completed: 0,
            total: 0,
            detail: null,
            recoverable: true,
          },
          reliabilityIncidents: {
            ...pruneForeignIncidents(state.reliabilityIncidents, sessionId),
            engineRestarted: { kind: "engine-restarted", sessionId },
          },
        }));
        break;
      }
      case "session_state": {
        // A deferred or unsaved caption can report complete_degraded while
        // capture is still active. Its separate error and caption messages
        // remain visible. Only a record-level update can settle the lifecycle.
        if (
          msg.phase === "final_mt" && msg.state === "complete_degraded"
          && typeof msg.record_complete !== "boolean"
        ) break;
        const lifecycleSessionId = typeof msg.session_id === "string"
          ? msg.session_id
          : null;
        const recordComplete = typeof msg.record_complete === "boolean"
          ? msg.record_complete
          : undefined;
        const transcriptIncomplete = typeof msg.transcript_incomplete === "boolean"
          ? msg.transcript_incomplete
          : undefined;
        const powerLossContract = typeof msg.power_loss_contract === "boolean"
          ? msg.power_loss_contract
          : undefined;
        const pendingFinalJobs =
          typeof msg.pending_final_jobs === "number"
          && Number.isSafeInteger(msg.pending_final_jobs)
          && msg.pending_final_jobs >= 0
            ? msg.pending_final_jobs
            : undefined;
        const pendingMtJobs =
          typeof msg.pending_mt_jobs === "number"
          && Number.isSafeInteger(msg.pending_mt_jobs)
          && msg.pending_mt_jobs >= 0
            ? msg.pending_mt_jobs
            : undefined;
        set((state) => {
          const sameSession = state.sessionLifecycle.sessionId === lifecycleSessionId;
          const engineRestartResolved = (
            msg.state === "complete"
            || msg.state === "complete_degraded"
            || msg.state === "failed"
          ) && state.reliabilityIncidents.engineRestarted?.sessionId === lifecycleSessionId;
          const lifecycleBelongsToOtherLiveSession = (
            state.activeSessionId !== null
            && lifecycleSessionId !== state.activeSessionId
            && (lifecycleSessionId !== null || state.sessionLifecycle.sessionId === state.activeSessionId)
          );
          return {
            ...(!lifecycleBelongsToOtherLiveSession ? {
              sessionLifecycle: {
                sessionId: lifecycleSessionId,
                state: msg.state ?? "idle",
                phase: msg.phase,
                completed: msg.completed ?? 0,
                total: msg.total ?? 0,
                detail: msg.detail ?? null,
                recoverable: msg.recoverable ?? true,
                // Post-job phase messages for this same sealed meeting omit
                // capture-completeness fields. Preserve the last validated
                // values until a later authoritative update changes them;
                // otherwise a harmless summary event turns an explicitly
                // incomplete record back into an implicit success claim.
                recordComplete: recordComplete !== undefined
                  ? recordComplete
                  : sameSession ? state.sessionLifecycle.recordComplete : undefined,
                transcriptIncomplete: transcriptIncomplete !== undefined
                  ? transcriptIncomplete
                  : sameSession ? state.sessionLifecycle.transcriptIncomplete : undefined,
                powerLossContract: powerLossContract !== undefined
                  ? powerLossContract
                  : sameSession ? state.sessionLifecycle.powerLossContract : undefined,
                pendingFinalJobs: pendingFinalJobs !== undefined
                  ? pendingFinalJobs
                  : sameSession ? state.sessionLifecycle.pendingFinalJobs : undefined,
                pendingMtJobs: pendingMtJobs !== undefined
                  ? pendingMtJobs
                  : sameSession ? state.sessionLifecycle.pendingMtJobs : undefined,
              },
            } : {}),
            ...(engineRestartResolved
              ? {
                reliabilityIncidents: {
                  ...state.reliabilityIncidents,
                  engineRestarted: null,
                },
              }
              : {}),
            ...(msg.state === "starting" || msg.state === "recording"
              ? {
                activeSessionId: lifecycleSessionId,
                // A new recording starts clean: only this meeting's own alerts survive.
                reliabilityIncidents: pruneForeignIncidents(
                  state.reliabilityIncidents,
                  lifecycleSessionId,
                ),
              }
              : {}),
          };
        });
        // END_OF_MEETING_UX §4.3: open (or toast past) the wrap-up the
        // instant a session this client is watching seals. Race guard:
        // activeSessionId can already be nulled by the time this arrives, so
        // stopPendingSessionId (captured at the moment Stop was pressed) is
        // accepted too.
        // F-12: a sealed session cannot still have a caption in progress.
        // `status:stopped` normally lands first, but the two are independent
        // broadcasts and either can be the one that arrives.
        if (msg.state === "sealed") {
          set((s) => {
            if (s.activeSessionId === null || !lifecycleSessionId || lifecycleSessionId === s.activeSessionId) {
              return retractProvisional(s);
            }
            // A historical seal may arrive through Review or the open wrap-up.
            // It cannot retract the next meeting's hypothesis or draft state.
            const chunks = s.chunks.filter((c) => !c.draft || c.sessionId !== lifecycleSessionId);
            if (chunks.length === s.chunks.length) return s;
            return {
              chunks,
              draftStability: clearChannelDraftStability(s.chunks, s.draftStability, undefined, lifecycleSessionId),
            };
          });
        }
        if (
          msg.state === "sealed" && msg.session_id &&
          (msg.session_id === get().activeSessionId
            || msg.session_id === get().stopPendingSessionId)
        ) {
          set({ stopPendingSessionId: null });
          // F-10: the count belongs to THIS session, and comes from the
          // uncapped per-session counter rather than `chunks` — which is a
          // 500-row display window shared with every other meeting still in
          // memory, so it both under-reported long meetings and over-reported
          // short ones recorded after them.
          const committed = committedCountForSession(get(), msg.session_id);
          get().sealSession(msg.session_id, committed, get().recordingStartedAt);
        }
        if (msg.state === "starting") get().dismissWrapUp();
        break;
      }

      // The rolling in-meeting notes. Not session-scoped: the reducer admits
      // the live meeting and the open wrap-up itself (a last stretch can land
      // after activeSessionId has cleared).
      case "rolling_summary_update":
        get().handleRollingSummary(msg as unknown as Record<string, unknown>);
        break;

      case "post_job_update":
        get().handlePostJobUpdate(msg as unknown as Record<string, unknown>);
        break;

      // F4 (2026-08-03): additive, same reasoning as post_job_update just
      // above -- NOT in SESSION_SCOPED_MESSAGE_TYPES, since activeSessionId
      // can already be null by the time this arrives after Stop. eomSlice
      // does its own session matching.
      case "post_job_complete":
        get().handlePostJobComplete(msg as unknown as Record<string, unknown>);
        break;

      // The wrap-up no longer offers a "check a line" batch; a sidecar that
      // still sends one is simply ignored.
      case "verify_batch":
        break;

      case "draft_status":
        break;

      case "speaker_update": {
        // V18 (Meeting Plan V2): the offline diarization pass retro-corrects
        // speaker labels after Stop. A HUD still open on this session must
        // patch in place rather than silently diverge from the rewritten
        // transcript.txt/utterances.jsonl. Additive — an older sidecar never
        // sends this. Corrections here are authoritative -> clear
        // speakerProvisional (unlike a `confirmed` upsert, which only sets it
        // from the message when explicitly present).
        if (typeof msg.speaker_count === "number") {
          set({ authoritativeSpeakerCount: msg.speaker_count });
        }
        const updates = msg.updates;
        if (Array.isArray(updates) && updates.length) {
          set((s) => ({
            chunks: s.chunks.map((c) => {
              // Speaker corrections are transcript mutations too. Uids restart
              // at 1 in every meeting, so a reviewed/late session's uid must
              // never relabel the active meeting's row with the same uid.
              if (c.sessionId !== messageSessionId(msg, s)) return c;
              const u = c.uid == null || c.sessionId !== messageSessionId(msg, s)
                ? undefined
                : updates.find(
                    (candidate) =>
                      candidate.thought_id === c.uid
                      && (!candidate.channel || !c.channel || candidate.channel === c.channel)
                  );
              return u
                ? {
                    ...c,
                    speaker: u.speaker,
                    speakerColor: u.speakerColor ?? c.speakerColor,
                    speakerProvisional: msg.final === false,
                  }
                : c;
            }),
          }));
        }
        break;
      }

      case "notes_state":
        // P1: the sidecar's append-only log is the source of truth; the store
        // only mirrors the reduced state it broadcasts back.
        // Tolerate any shape from an older/newer sidecar rather than
        // crashing the HUD: a malformed row is dropped, not fatal.
        if (msg.session_id && msg.session_id !== get().noteSessionId) break;
        set({
          notes: Array.isArray(msg.notes)
            ? (msg.notes.filter(
                (n): n is NoteView =>
                  typeof n === "object" && n !== null && "note_id" in n,
              ))
            : [],
        });
        break;

      // P2-P6: each feature owns its own reducer; this switch only routes.
      case "claims_candidates":
      case "claims_state":
      case "claims_verified":
        get().applyClaimsMessage(msg as unknown as Record<string, unknown>);
        break;
      case "open_items_update": {
        const uids = new Set(get().openItemUids);
        for (const c of (msg.candidates ?? []) as { uids?: (string | number)[] }[])
          for (const u of c.uids ?? []) uids.add(String(u));
        set({
          openItemUids: [...uids],
          openItemCounts: msg.counts ?? get().openItemCounts,
        });
        break;
      }

      case "open_items_exported":
        // Post-meeting UX only -- the panel is open because the owner
        // clicked Export, so a toast (not a live-meeting interruption) is
        // the right surface for this.
        break;

      case "ledger_state":
        get().applyLedgerMessage(msg as unknown as Record<string, unknown>);
        break;
      case "search_results":
        get().applySearchResults(msg as unknown as Record<string, unknown>);
        break;
      case "search_reindexed":
        get().applySearchReindexed(msg as unknown as Record<string, unknown>);
        break;
      case "chat_answer":
        get().applyChatAnswer(msg as unknown as Record<string, unknown>);
        break;
      case "change_candidates":
        get().applyChangeCandidates(msg as unknown as Record<string, unknown>);
        break;
      case "change_verdict":
        get().applyChangeVerdict(msg as unknown as Record<string, unknown>);
        break;

      case "health": {
        // Component-level health broadcast (on connect + on change). Tolerate
        // any shape — an older sidecar never sends this, a newer one may add
        // fields; both must render neutrally rather than crash.
        const components =
          msg.components && typeof msg.components === "object" ? msg.components : {};
        set((s) => ({
          health: {
            components,
            detail: typeof msg.detail === "string" ? msg.detail : "",
          },
          // 2026-08-03: an already-connected client's sidecarError banner had
          // no clearing signal short of a reconnect — a resolved transient MT
          // error stayed lit for the rest of the meeting. Clear it here, but
          // only when this health update confirms the SPECIFIC problem the
          // active error names is resolved (never a blanket clear-on-any-
          // health-message, which could hide an unrelated still-active error).
          ...(s.sidecarErrorCode === "translation_backend_unavailable" &&
          (components as Record<string, unknown>).mt === "ready"
            ? { sidecarError: null, sidecarErrorCode: null }
            : {}),
        }));
        break;
      }

      case "chat_progress":
        get().applyChatProgress(msg as unknown as Record<string, unknown>);
        break;

      case "error":
        if (msg.code === "speech_language_unsupported" || msg.code === "speech_language_uncertain") {
          break;
        }
        if (msg.code === "capture_recovery_required") {
          if (
            msg.session_id === get().activeSessionId
            && typeof msg.session_id === "string" && msg.session_id.length > 0
            && (msg.source === "mic" || msg.source === "system")
            && typeof msg.stream_epoch === "number"
            && Number.isSafeInteger(msg.stream_epoch) && msg.stream_epoch >= 0
          ) {
            get().setReliabilityNotice({
              kind: "capture-recovery",
              sessionId: msg.session_id,
              source: msg.source,
            });
          }
          break;
        }
        // A feature failure must not surface as a generic sidecar banner
        // that reads like the recording itself is broken.
        if (msg.code === "speaker_rename_rejected") {
          get().applySpeakerRenameReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.code === "post_job_retry_rejected") {
          get().applyPostJobRetryReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (msg.code === "claims_rejected") {
          get().claimsFailed(msg.error ?? "could not read claims"); break;
        }
        if (msg.code === "ledger_rejected") {
          get().ledgerFailed(msg.error ?? "could not read the ledger"); break;
        }
        if (msg.code === "search_rejected") {
          get().searchFailed(msg.error ?? "search failed"); break;
        }
        if (msg.code === "chat_rejected") {
          get().chatFailed(
            msg.error ?? "could not answer",
            msg.deferred === true,
            typeof msg.request_id === "string" ? msg.request_id : null,
          );
          break;
        }
        if (msg.code === "knowledge_rejected") {
          get().knowledgeFailed(
            msg.error ?? "knowledge-base request failed",
            msg.deferred === true,
            typeof msg.cmd === "string" ? msg.cmd : "",
            typeof msg.request_id === "string" ? msg.request_id : undefined,
            typeof msg.client_session_id === "string" ? msg.client_session_id : undefined,
          );
          break;
        }
        if (msg.code === "change_review_rejected") {
          get().reviewFailed(msg.error ?? "change review failed"); break;
        }
        // Storage errors are requester-correlated protocol frames. Unknown,
        // stale, cross-session, or malformed identities must never settle the
        // currently visible consent flow or escape as a generic recording
        // failure banner.
        if (
          msg.cmd === "storage_status"
          || msg.cmd === "retention_policy_preview"
          || msg.cmd === "set_retention_policy"
          || msg.cmd === "storage_compaction_preview"
          || msg.cmd === "storage_compaction_apply"
          || msg.cmd === "purge_expired_preview"
          || msg.cmd === "purge_expired"
          || msg.cmd === "purge_session_preview"
          || msg.cmd === "purge_session"
        ) {
          get().applyPreferencesMessage(msg as unknown as Record<string, unknown>);
          break;
        }
        // E-10: the wrap-up could not build a verification batch. Swallowed
        // deliberately, like export_refused above: the section simply never
        // appears, and the artifacts it sits under are unaffected. Raising the
        // global banner here would tell the owner their RECORDING is broken
        // because an additive review step could not be prepared.
        if (msg.code === "verify_sample_rejected") break;
        // 2026-08-07: a stop the outbox held and then delivered, arriving to
        // find its engine restarted. `_sealed_sessions` is per-process, so
        // the retry misses the re-ack branch and is refused. The refusal is
        // right; the registry wording ("Stale stop request was rejected") is
        // not something to hand a user who was told the meeting would be
        // sealed as soon as the engine came back. Say what became of the
        // recording instead, and make it stick like the other
        // finished-meeting banners.
        if (msg.code === "stale_stop_rejected") {
          set({
            sidecarError: MEETING_RECOVERED_TEXT,
            sidecarErrorCode: MEETING_RECOVERED_CODE,
          });
          break;
        }
        // A refused correction belongs on the line it was for, not in that
        // same generic banner.
        if (msg.code === "correction_rejected") {
          get().applyCorrectionReply(msg as unknown as Record<string, unknown>);
          break;
        }
        if (
          msg.code === "glossary_term_rejected" ||
          msg.code === "dictionary_term_rejected" ||
          msg.code === "glossary_reload_failed"
        ) {
          // 2026-08-06 audit (F-4): same rule as the six codes around it — a
          // refused term is a feature failure, not a broken recording. The
          // banner below has no dismiss control and is only cleared by the
          // next status message, so routing a typo there would leave a
          // meeting-long "something is wrong" alert over the captions.
          if (msg.cmd === "delete_dictionary_term" || msg.cmd === "set_dictionary_term_enabled"
              || msg.cmd === "reload_glossary") {
            get().applyPreferencesMessage(msg as unknown as Record<string, unknown>);
          } else if (msg.code !== "glossary_reload_failed") {
            get().applyTermWriteReply(msg as unknown as Record<string, unknown>);
          }
          break;
        }
        if (msg.code === "confirm_candidate_term_rejected") {
          // WP-G5: a refused/unknown candidate is a feature failure, not a
          // broken recording — same toast rule as glossary_term_rejected/
          // dictionary_term_rejected just above. The one difference: this
          // error releases only the exactly-correlated in-flight decision. It
          // retains the card and the owner's input so the refusal is visible
          // and retryable; only a durable success ACK removes the candidate.
          const candidateId = typeof msg.candidate_id === "string" ? msg.candidate_id : "";
          const requestId = typeof msg.request_id === "string" ? msg.request_id : undefined;
          if (
            !candidateId || !requestId
            || get().pendingTermCandidateRequests[candidateId] !== requestId
            || get().pendingTermCandidateActions[candidateId] !== msg.action
          ) break;
          get().rejectTermCandidateWrite(
            candidateId,
            requestId,
            sidecarErrorText(msg.code, msg.error),
          );
          break;
        }
        if (msg.code === "open_items_rejected") {
          // Reuses LedgerPanel's existing ledgerError banner -- the Export
          // button lives in that same panel, so a failure reads there too.
          get().ledgerFailed(msg.error ?? "could not export open items");
          break;
        }
        if (msg.code === "export_refused") {
          // MX.003c: this is Rust's own request (via a direct sidecar WS
          // connection, not this tab's), checking a destination BEFORE
          // export_transcript/diagnostics_export write anything. The Tauri
          // command's Result already carries the refusal back to whatever
          // called invoke() -- surfacing it a second time here, through a
          // connection this window didn't open, would double the message.
          break;
        }
        set({
          sidecarError: sidecarErrorText(msg.code, msg.error),
          sidecarErrorCode: typeof msg.code === "string" ? msg.code : null,
        });
        break;
    }
  },
  };
};
