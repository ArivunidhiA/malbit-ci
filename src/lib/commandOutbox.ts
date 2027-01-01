// 2026-08-07: what becomes of a command the HUD issues while the socket is down.
//
// `useWebSocket.sendMessage` used to drop those frames on the floor without a
// word. That silence was load-bearing in the worst place in the product.
// HUD's `performStopRecording` does its entire local teardown first — it
// captures `stopPendingSessionId`, quiesces browser capture, stops both native
// helpers, flushes the unsaved note, and flips the UI out of "Recording" — and
// only THEN asks the sidecar to seal. With the socket down that ask vanished:
// the HUD reported the meeting over, the confirmation popover had just
// promised in so many words that "This seals the recording", and nothing on
// disk was ever sealed. For a tool whose whole job is producing a reliable
// record of a customer programme meeting, "we told you it was saved and it was
// not" is the most serious class of failure it has.
//
// So a command now ends in exactly one of two honest outcomes: it is held and
// delivered on the next connection, or the user is told it was not sent. Which
// outcome a frame gets is decided here — with the reasoning, because the wrong
// answer is not "a lost command" but "one meeting's data written into another
// meeting's record".
//
// Note "frame", not "command type". The two are not interchangeable: the same
// `stop` is safe to hold when it names its session and catastrophic when it
// does not, and the same goes for `correction`. The rule below is therefore
// structural — it asks what is IN the message, not just what it is called.
//
// Audio is deliberately NOT part of this. `sendAudio` drops PCM when the
// socket is closed or the sidecar is not ready, and that drop is correct:
// buffering seconds of a live meeting in the renderer to replay into a sidecar
// that has moved on would be worse than the gap it papers over.

import type { UiLanguage } from "../types";
import {
  keyedUiMessage,
  renderKeyedUiMessage,
  type KeyedUiMessage,
  type UiMessageKey,
} from "./uiLanguage";

/**
 * What happened to a command handed to `useWebSocket.sendMessage`.
 *
 * `"held"` is a promise the hook has taken on: the frame goes out on the next
 * connection, or the user is told it did not. There is no fourth outcome, and
 * in particular there is no silent one.
 *
 * It lives in this leaf module rather than in the hook so that stores can read
 * it — `notesSlice.flushNoteNow` has to know whether its `note_event` actually
 * went out before it may mark the editor clean — without a store importing a
 * hook.
 */
export type SendOutcome = "sent" | "held" | "dropped";

/** One command the HUD wanted to send, and when it wanted to send it. */
export interface OutboxEntry {
  readonly data: Record<string, unknown>;
  /** Epoch ms at which the user asked for this — not at which we retried. */
  readonly queuedAt: number;
}

/**
 * Commands that reference no session at all, and are idempotent.
 *
 * `glossary_term` is the only one. `terminology.py`'s
 * `add_local_protected_term` returns `already_protected` for a term it already
 * holds, so a redelivery is a no-op ack, and there is no session for it to
 * land in the wrong one of.
 */
export const SESSION_FREE_REPLAYABLE: ReadonlySet<string> = new Set(["glossary_term"]);

/**
 * Commands that are safe to replay ONLY when the frame names its own session.
 *
 * This is the whole rule, and it is structural rather than a list of types,
 * because the same command type is safe or catastrophic depending on what is
 * in the frame:
 *
 *   * **`stop`** — with a `session_id`, the sidecar refuses to act on it under
 *     any other session: `protocol_handlers.py`'s stop branch re-acks
 *     `state:"sealed"` for a session already in `_sealed_sessions` without
 *     creating a second finalizer, and answers a `session_id` it does not hold
 *     with `stale_stop_rejected`. So a late one either seals the meeting the
 *     user actually stopped or is refused — never a different one, never
 *     twice. WITHOUT a `session_id` it is a different and much worse frame:
 *     the sidecar's staleness guard is `if requested_session is not None and
 *     requested_session != self.session_id`, so a null session_id skips the
 *     guard entirely and seals whatever meeting happens to be live when it
 *     lands. `HUD.performStopRecording` reads `activeSessionId`, which is null
 *     until the sidecar names the session — and the capture-supervision path
 *     can fire a stop in exactly that window. A held null stop could therefore
 *     seal the NEXT meeting. It is dropped instead, and the user is told.
 *
 *   * **`correction`** — as of the E-10 work the sidecar accepts a
 *     `session_id` (a bare folder name resolved against its own bases)
 *     precisely because the wrap-up's verification step runs AFTER Stop, when
 *     `_main._RECORDER` has already been rotated onto the next session. The
 *     wrap-up sends it; `TranscriptPanel`'s live "fix this line" editor does
 *     not, and falls back to `_RECORDER.dir`. So the wrap-up's correction is
 *     held and the live one is dropped — the same type, decided by the frame,
 *     which is the only thing that can actually tell them apart. Note this is
 *     also the window in which the socket is likeliest to be down: the sidecar
 *     is churning through finalisation right when the wrap-up is on screen.
 *
 * Everything not in either set is deliberately dropped, for one of four
 * reasons:
 *
 *   * **`note_event` is not safely replayable yet.** October 18 body saves
 *     carry explicit session/request identity, but ambiguous missing-ack
 *     reconciliation is not implemented. Legacy and visibility/delete frames
 *     may still omit session identity. Keep all note mutations out of this
 *     generic replay queue; their editor retains unsaved content instead.
 *
 *   * **`start`, `set_primary_lang`, `set_doc_langs`, `set_artifacts` are
 *     already replayed** by `useWebSocket`'s open handler, which rebuilds them
 *     from live store state. A queued copy would be a stale snapshot racing a
 *     fresh one, and could land the older value last.
 *
 *   * **Read and compute requests** — `search_query`, `chat_ask`,
 *     `claims_verify`, `claims_read`, `notes_read`, `search_reindex`,
 *     `change_review_scan`, `post_job_retry`, `verify_sample` — are asked
 *     because a user is looking at a panel now. The answer arriving twenty
 *     minutes later lands in a panel nobody has open, having spent GPU time
 *     nobody asked for. Re-asking costs one click.
 *
 *   * **Destructive or committing** — `purge_session`, `purge_session_preview`,
 *     `storage_compaction_preview`, `storage_compaction_apply`,
 *     `change_review_confirm`. A mutation the user requested against one state
 *     of the app must never fire itself later against a different one. These
 *     get a human in the loop again, always.
 */
export const SESSION_SCOPED_REPLAYABLE: ReadonlySet<string> = new Set(["stop", "correction"]);

/**
 * How long a held command stays a promise.
 *
 * `useWebSocket` retries the connection every 3s, so a sidecar the supervisor
 * can still bring back is picked up in single-digit seconds; two minutes is
 * forty attempts. Past that the engine is not coming back on its own, and
 * continuing to hold the user's stop would be a promise we cannot keep — which
 * is the exact failure being fixed, just slower. Note this bound is about when
 * to stop PROMISING, not about protecting the sidecar: a stop for a session
 * the sidecar no longer holds is refused on its side regardless of age.
 */
export const OUTBOX_TTL_MS = 120_000;

/**
 * Hard ceiling on held commands.
 *
 * With only two replayable kinds and identical-frame de-duplication below,
 * a real HUD never reaches two. This exists so no future caller — a retry
 * loop, a stuck effect — can grow the queue without bound while the engine is
 * down, which is the "replay twenty minutes of backlog into a sealed session"
 * failure in its other form.
 */
export const OUTBOX_LIMIT = 8;

function commandType(data: Record<string, unknown>): string {
  return typeof data.type === "string" ? data.type : "";
}

/** True if this exact frame is safe to deliver late. */
export function isReplayable(data: Record<string, unknown>): boolean {
  const type = commandType(data);
  if (SESSION_FREE_REPLAYABLE.has(type)) return true;
  if (!SESSION_SCOPED_REPLAYABLE.has(type)) return false;
  // The frame, not the type. A session-scoped command that does not name its
  // session would be applied to whatever session is live when it arrives.
  return typeof data.session_id === "string" && data.session_id.length > 0;
}

/**
 * Add one command to the outbox, subject to every bound at once.
 *
 * Returns the new outbox plus whatever had to be given up to make room, so
 * the caller can tell the user about each casualty rather than losing it the
 * same silent way this module exists to prevent.
 *
 * An identical frame already held is not held twice. That is not an
 * optimisation: `performStopRecording` has two callers that do not know about
 * each other — the confirmation popover and the capture-supervision failure
 * handler — and two queued stops for one session would flush as a real stop
 * followed by a `stale_stop_rejected` error banner shown immediately after a
 * seal that actually worked.
 */
export function admit(
  outbox: readonly OutboxEntry[],
  entry: OutboxEntry,
): { outbox: OutboxEntry[]; evicted: OutboxEntry[] } {
  const wire = JSON.stringify(entry.data);
  if (outbox.some((held) => JSON.stringify(held.data) === wire)) {
    // Keep the earlier copy: it carries the earlier `queuedAt`, so the
    // promise expires when the user's FIRST ask expires, not when their
    // second one does.
    return { outbox: [...outbox], evicted: [] };
  }
  const next = [...outbox, entry];
  const evicted: OutboxEntry[] = [];
  while (next.length > OUTBOX_LIMIT) {
    // Oldest first, but never the seal.
    //
    // A plain `shift()` here had the cap's victim always be the `stop`: it is
    // by construction the oldest entry, because everything else in the queue
    // was typed after the meeting was stopped. Nine glossary taps on the
    // transcript would have thrown away a seal that was still deliverable —
    // the cap eating the one command the whole module exists to protect.
    const victim = next.findIndex((held) => commandType(held.data) !== "stop");
    evicted.push(next.splice(victim === -1 ? 0 : victim, 1)[0]);
  }
  return { outbox: next, evicted };
}

/**
 * Split the outbox into what may still be delivered and what has expired.
 *
 * Callers use this both on reconnect (deliver the first list, report the
 * second) and on a timer with no reconnect in sight (there is nothing to
 * deliver, but the expired list still has to be reported — an unkept promise
 * nobody is told about is the original bug).
 */
export function partitionForFlush(
  outbox: readonly OutboxEntry[],
  now: number,
): { deliver: OutboxEntry[]; expired: OutboxEntry[] } {
  const deliver: OutboxEntry[] = [];
  const expired: OutboxEntry[] = [];
  for (const entry of outbox) {
    (now - entry.queuedAt < OUTBOX_TTL_MS ? deliver : expired).push(entry);
  }
  return { deliver, expired };
}

/** Epoch ms at which the oldest held command expires, or null if none is held. */
export function nextExpiryAt(outbox: readonly OutboxEntry[]): number | null {
  if (outbox.length === 0) return null;
  return Math.min(...outbox.map((e) => e.queuedAt)) + OUTBOX_TTL_MS;
}

// The user-facing half. Wording rule for everything below: name the thing that
// did not happen, in the user's terms, and never imply a guarantee we are not
// in a position to make. "Saved" and "sealed" are claims about disk, so they
// only ever appear here in the negative.

const HELD: Record<string, UiMessageKey> = {
  stop: "outbox.held.stop",
  glossary_term: "outbox.held.term",
  correction: "outbox.held.correction",
};

const LOST: Record<string, UiMessageKey> = {
  // The one message in this file that has to survive the user looking away,
  // which is why useWebSocket also puts it in the error banner, and why that
  // banner is sticky (MEETING_NOT_SEALED_CODE below).
  //
  // It makes no claim about WHY, on purpose. It is shown from three places —
  // a held stop lapsing, a stop that names no session and so cannot be held
  // at all, and a lapsed entry noticed at the moment of reconnect — and any
  // causal clause ("the engine never reconnected", "the engine is
  // unreachable") is false in at least one of them. A small lie inside the
  // one notice that exists to stop telling them would be a poor trade for a
  // slightly warmer sentence.
  //
  // The recovery clause is not reassurance, it is true, and deliberately
  // scoped to the two things that really are on disk: the sidecar fsyncs PCM
  // and appends transcript lines as the meeting runs, and
  // `recover_durable_sessions` rebuilds `audio.wav` and finalises the session
  // directory at next startup. It does NOT promise the summary, the minutes,
  // or the trailing utterance, none of which are re-derived unless a final
  // job was journaled — so it does not say "the meeting".
  stop: "outbox.lost.stop",
  glossary_term: "outbox.lost.term",
  note_event: "outbox.lost.note",
  correction: "outbox.lost.correction",
  chat_cancel: "outbox.lost.chatCancel",
};

/**
 * Marks the error banner that says a meeting was not sealed.
 *
 * It exists so the banner can be STICKY. Everything else in `sidecarError` is
 * a live-engine condition and is rightly cleared the moment the sidecar
 * reports ready — but this one is a fact about a meeting that has already
 * ended, and the engine coming back is not news that changes it. Without the
 * sentinel, an engine that recovered at minute three would wipe the only
 * lasting evidence that the meeting at minute one was never sealed, on
 * exactly the "user walked away" path the banner was added for.
 */
export const MEETING_NOT_SEALED_CODE = "meeting_not_sealed";

/**
 * The other sticky one: a held stop that arrived to find its engine restarted.
 *
 * This is the COMMON outcome of a successful retry, not an exotic one. The
 * usual reason the socket went down is that the sidecar died, and
 * `_sealed_sessions` is per-process — so the replayed stop finds
 * `self.session_id is None`, misses the re-ack branch, and is refused with
 * `stale_stop_rejected`. That refusal is correct, but "Stale stop request was
 * rejected" is registry-speak for a user who was promised a seal, and it
 * omits the part that matters: the sidecar's own startup pass
 * (`recover_durable_sessions`) already rebuilt that session from disk.
 */
export const MEETING_RECOVERED_CODE = "meeting_recovered_after_restart";

/** Marks the softer banner for a stop that is still going to be delivered. */
export const MEETING_SEAL_PENDING_CODE = "meeting_seal_pending";

/**
 * The banner text for a stop refused because the engine had restarted.
 *
 * Hedged on purpose. Recovery preserves the fsynced PCM and the incrementally
 * appended transcript, but it marks the session `complete_degraded` (or
 * `failed` if there were capture faults), and it does not re-derive the
 * trailing utterance, the summary or the minutes unless a final job had been
 * journaled. "Recovered — check it" is what we can actually stand behind;
 * "your meeting is fine" is not.
 */
export const MEETING_RECOVERED_TEXT =
  "Recovered after restart — open it from the list";

/**
 * True for banners that describe the fate of a meeting that has already ended.
 *
 * These outrank a live-engine complaint (a dead mic is replaceable; a
 * customer programme meeting's record is not) and they survive `status:
 * ready`, because an engine coming back says nothing about a meeting that
 * ended before it did.
 */
export function isFinishedMeetingBanner(code: unknown): boolean {
  return code === MEETING_NOT_SEALED_CODE || code === MEETING_RECOVERED_CODE;
}

/** What to tell the user about a command being held for the next connection. */
export function heldNotice(
  data: Record<string, unknown>,
  language: UiLanguage = "en",
): string {
  return renderKeyedUiMessage(language, heldNoticeMessage(data));
}

export function heldNoticeMessage(data: Record<string, unknown>): KeyedUiMessage {
  return keyedUiMessage(HELD[commandType(data)] ?? "outbox.held.fallback");
}

/** What to tell the user about a command that will never be delivered. */
export function lostNotice(
  data: Record<string, unknown>,
  language: UiLanguage = "en",
): string {
  return renderKeyedUiMessage(language, lostNoticeMessage(data));
}

export function lostNoticeMessage(data: Record<string, unknown>): KeyedUiMessage {
  return keyedUiMessage(LOST[commandType(data)] ?? "outbox.lost.fallback");
}
