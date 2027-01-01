import { applySummaryRecoveryReply } from "../lib/summaryRecovery";
import { useEffect, useRef, useCallback } from "react";
import { unstable_batchedUpdates } from "react-dom";
import { useAppStore } from "../stores/appStore";
import { emitUiSpanStage } from "../lib/spanTrace";
import {
  admit,
  heldNotice,
  isFinishedMeetingBanner,
  isReplayable,
  lostNotice,
  nextExpiryAt,
  partitionForFlush,
  MEETING_NOT_SEALED_CODE,
  MEETING_SEAL_PENDING_CODE,
  type OutboxEntry,
  type SendOutcome,
} from "../lib/commandOutbox";
import type { SidecarMessage } from "../types";
import {
  encodeWebSocketControl,
  isSidecarMessageType,
  MAX_WIRE_JSON_BYTES,
} from "../types/generatedProtocol";
import { invokeMalbit } from "../lib/tauriInvoke";
import { isTauri } from "../lib/tauriWindow";
import { nextActionRequestId } from "../lib/actionRequestId";
import { isRecoveryTranscription, type RecoveryTranscription } from "../lib/services";

export type { SendOutcome };

const DEFAULT_PORT = 8765;
const RECONNECT_INTERVAL = 3000;
const CONNECT_TIMEOUT_MS = 10_000;
const RECOVERY_SAVE_TIMEOUT_MS = 8000;
const RECOVERY_SAVE_COMMAND = "save_recovery_transcript";
const MAX_BUFFERED_PARTIAL_FRAMES = 64;
const parsedFrameBytes = new WeakMap<SidecarMessage, number>();

/**
 * How long the same notice stays "already said".
 *
 * Some callers repeat on a timer rather than on a user action: `NotesPanel`
 * polls `flushNoteNow` every 200ms, so an editor left dirty while the engine
 * is down would raise five identical toasts a second. Long enough to swallow
 * any such stream, short enough that a genuinely new failure minutes later
 * still speaks up.
 */

/**
 * Parse one sidecar frame and record that it REACHED the HUD process.
 *
 * CM.005: `ui_message_received` is the eighth stage of the capture->render
 * span. It has to be emitted here, at the socket, rather than deeper in the
 * store: the question the span answers is whether the message crossed the
 * process boundary at all, and a message the store later ignores (wrong
 * session, empty text) must not be able to masquerade as delivered-and-shown.
 *
 * Exported so the emitter is exercisable without standing up React + a live
 * WebSocket; `ws.onmessage` below is its only production caller.
 */
export function parseSidecarMessage(data: string): SidecarMessage {
  if (
    typeof data !== "string"
    || data.length > MAX_WIRE_JSON_BYTES
    || new TextEncoder().encode(data).byteLength > MAX_WIRE_JSON_BYTES
  ) {
    throw new RangeError("sidecar message exceeds wire byte bound");
  }
  const parsed: unknown = JSON.parse(data);
  if (
    typeof parsed !== "object"
    || parsed === null
    || Array.isArray(parsed)
    || !isSidecarMessageType((parsed as { type?: unknown }).type)
  ) {
    throw new TypeError("unregistered sidecar message type");
  }
  const msg = parsed as SidecarMessage;
  parsedFrameBytes.set(msg, data.length * 2);
  emitUiSpanStage("ui_message_received", msg.trace_ids);
  return msg;
}

interface SidecarConfig {
  port: number;
  token: string;
  speechNotIncluded?: boolean;
}

async function getSidecarConfig(nativeApp: boolean): Promise<SidecarConfig | null> {
  try {
    const config = await invokeMalbit<SidecarConfig>("get_sidecar_config");
    if (nativeApp && (!config || !Number.isInteger(config.port)
        || config.port < 1 || config.port > 65535
        || typeof config.token !== "string" || !config.token.trim())) {
      console.debug("[WS] Native sidecar configuration invalid");
      return null;
    }
    return config;
  } catch {
    if (nativeApp) {
      console.debug("[WS] Native sidecar configuration unavailable");
      return null;
    }
    // Browser preview uses the default port without credentials.
    return { port: DEFAULT_PORT, token: "" };
  }
}

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const recoverySocket = useRef<WebSocket | null>(null);
  const pendingRecoverySave = useRef<{
    requestId: string;
    sessionId: string;
    draft: RecoveryTranscription;
    finish: (saved: RecoveryTranscription | null) => void;
  } | null>(null);
  const reconnectTimer = useRef<ReturnType<typeof setTimeout>>();
  const connectTimer = useRef<ReturnType<typeof setTimeout>>();
  const closedByUs = useRef(false);
  // One request/ACK chain per session. The server sends one exact durable row
  // at a time and advances only after the renderer proves that row is in its
  // store, so reconnect never needs a lossy JavaScript copy of a SQLite cursor.
  const terminalRequests = useRef<Set<string>>(new Set());
  // Correlates the one authoritative term-inbox snapshot currently owed.
  // Reconnect and a successful decision replace an older in-flight request;
  // late replies for that older socket/request are ignored.
  const termSnapshotRequest = useRef<string | null>(null);
  // Commands issued while the socket was down, waiting for the next open. See
  // lib/commandOutbox.ts for what is allowed in here and why so little is.
  const outbox = useRef<OutboxEntry[]>([]);
  const expiryTimer = useRef<ReturnType<typeof setTimeout>>();
  // 2026-08-06 audit (L-4), landed 2026-08-07: per-field selectors, not a bare
  // `useAppStore()`. This hook is called from `HUD`, so a selector-less read
  // subscribed HUD ITSELF to every store write — 15-30 a second while someone
  // is speaking — and re-rendered the whole unmemoized tree with it, which no
  // amount of care in the children could undo. It was the last selector-less
  // subscription in the app and the only one left after L-4's own pass,
  // because that unit was told this file belonged to another.
  //
  // Deliberately two primitive selectors rather than one object selector:
  // zustand compares the selector's RESULT by identity, so a selector building
  // a fresh `{...}` each call is exactly as noisy as no selector at all
  // (L-4 measured that too). Both fields here are stable store actions, so
  // each selector returns the same reference forever and this hook subscribes
  // to nothing in practice. The `useAppStore.getState()` reads elsewhere in
  // this file never subscribed and are left alone.
  const setConnectionStatus = useAppStore((s) => s.setConnectionStatus);
  const handleSidecarMessage = useAppStore((s) => s.handleSidecarMessage);
  const partialFrames = useRef<SidecarMessage[]>([]);
  const partialFrameBytes = useRef(0);
  const partialAnimationFrame = useRef<number | null>(null);
  const discardPartialFrames = useCallback(() => {
    if (partialAnimationFrame.current !== null) {
      cancelAnimationFrame(partialAnimationFrame.current);
      partialAnimationFrame.current = null;
    }
    partialFrames.current = [];
    partialFrameBytes.current = 0;
  }, []);
  const flushPartialFrames = useCallback(() => {
    const frames = partialFrames.current;
    discardPartialFrames();
    unstable_batchedUpdates(() => {
      for (const frame of frames) {
        try {
          handleSidecarMessage(frame);
        } catch (error) {
          console.error("[WS] Failed to apply streaming partial:", error);
        }
      }
    });
  }, [discardPartialFrames, handleSidecarMessage]);

  /**
   * A held or lost command. Only `stop` is ever surfaced ("Recording stopped"
   * when the meeting was not sealed); everything else stays silent.
   *
   * The two stop banners are deliberately different codes rather than one.
   * `MEETING_SEAL_PENDING_CODE` is a live-engine condition and is cleared by
   * `status: ready` like every other banner — the seal is happening, there is
   * nothing left to say. `MEETING_NOT_SEALED_CODE` is a fact about a meeting
   * that has already ended, and the engine coming back is not news that
   * changes it; `transcriptSlice` keeps that one through `ready` so an engine
   * that recovers at minute three cannot wipe the only lasting evidence that
   * the meeting at minute one was never sealed.
   */
  const announce = useCallback((
    data: Record<string, unknown>, notice: string, code: string | null,
  ) => {
    if (code !== null) {
      useAppStore.setState({ sidecarError: notice, sidecarErrorCode: code });
    }
  }, []);

  /** This command is going out on the next connection. */
  const announceHeld = useCallback((data: Record<string, unknown>) => {
    announce(data, heldNotice(data, useAppStore.getState().settings.uiLanguage),
      data.type === "stop" ? MEETING_SEAL_PENDING_CODE : null);
  }, [announce]);

  /** This command is not going out at all. */
  const announceLost = useCallback((data: Record<string, unknown>) => {
    const notice = lostNotice(data, useAppStore.getState().settings.uiLanguage);
    if (data.type === "correction") {
      useAppStore.getState().applyCorrectionReply({
        type: "error",
        code: "correction_rejected",
        request_id: data.request_id,
        session_id: data.session_id,
        utt_id: data.utt_id,
        error: notice,
      });
    }
    announce(data, notice,
      data.type === "stop" ? MEETING_NOT_SEALED_CODE : null);
  }, [announce]);

  /**
   * Re-arm the expiry sweep for whatever is still held.
   *
   * This has to run on a timer rather than only on reconnect: the case that
   * matters most is the one where the sidecar never comes back at all, and an
   * unkept promise nobody is told about is the original bug wearing a longer
   * timeout. Written as a named function expression so the sweep can re-arm
   * itself for the next-oldest entry without a useCallback cycle.
   */
  const armExpiry = useCallback(function arm(): void {
    clearTimeout(expiryTimer.current);
    const due = nextExpiryAt(outbox.current);
    if (due === null) return;
    expiryTimer.current = setTimeout(() => {
      const { deliver, expired } = partitionForFlush(outbox.current, Date.now());
      outbox.current = deliver;
      for (const entry of expired) announceLost(entry.data);
      arm();
    }, Math.max(0, due - Date.now()));
  }, [announceLost]);

  const requestTerminalDelivery = useCallback((sessionId: string | null | undefined) => {
    if (typeof sessionId !== "string" || !sessionId.trim()) return;
    const ws = wsRef.current;
    if (ws?.readyState !== WebSocket.OPEN || terminalRequests.current.has(sessionId)) return;
    terminalRequests.current.add(sessionId);
    try {
      ws.send(encodeWebSocketControl({
        type: "terminal_delivery_pending",
        session_id: sessionId,
      }));
    } catch {
      terminalRequests.current.delete(sessionId);
    }
  }, []);

  const requestTermCandidateSnapshot = useCallback((ws: WebSocket) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    const requestId = nextActionRequestId("term-snapshot");
    termSnapshotRequest.current = requestId;
    try {
      ws.send(encodeWebSocketControl({
        type: "list_term_candidates",
        request_id: requestId,
      }));
    } catch {
      if (termSnapshotRequest.current === requestId) {
        termSnapshotRequest.current = null;
      }
    }
  }, []);

  const connect = useCallback(async () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    clearTimeout(reconnectTimer.current);
    setConnectionStatus("connecting");
    const nativeApp = isTauri();
    const [config] = await Promise.all([
      getSidecarConfig(nativeApp),
      useAppStore.getState().loadRuntimeSettings(),
    ]);
    if (closedByUs.current) return;
    if (!config) {
      setConnectionStatus("error");
      reconnectTimer.current = setTimeout(connect, RECONNECT_INTERVAL);
      return;
    }
    useAppStore.setState({ speechNotIncluded: config.speechNotIncluded === true });
    discardPartialFrames();
    recoverySocket.current = null;
    pendingRecoverySave.current?.finish(null);
    if (nativeApp) console.debug("[WS] Opening sidecar transport");
    const ws = new WebSocket(`ws://127.0.0.1:${config.port}`);
    ws.binaryType = "arraybuffer";
    let transportOpened = false;

    const disconnected = () => {
      if (wsRef.current !== ws) return;
      clearTimeout(connectTimer.current);
      discardPartialFrames();
      useAppStore.getState().resetCaptureBatching();
      wsRef.current = null;
      recoverySocket.current = null;
      pendingRecoverySave.current?.finish(null);
      terminalRequests.current.clear();
      termSnapshotRequest.current = null;
      if (closedByUs.current) return;
      setConnectionStatus("disconnected");
      reconnectTimer.current = setTimeout(connect, RECONNECT_INTERVAL);
    };

    ws.onopen = () => {
      if (wsRef.current !== ws || closedByUs.current) return;
      clearTimeout(connectTimer.current);
      transportOpened = true;
      useAppStore.getState().resetCaptureBatching();
      if (config.token) {
        ws.send(encodeWebSocketControl({ type: "auth", token: config.token }));
      }
      setConnectionStatus("connected");
      console.debug("[WS] Sidecar transport opened");

      // A TCP open is not yet capture readiness: the authenticated sidecar may
      // first report `recovering`. Replay settings immediately because they do
      // not create a session; a recording Start is replayed below only once
      // the server publishes capture_ready=true. The store's independent
      // captureReady bit keeps the Record controls fenced during that window.
      const { settings } = useAppStore.getState();
      ws.send(encodeWebSocketControl({
        type: "set_primary_lang", lang: settings.primaryLang,
      }));
      // Document language rides the same replay: the sidecar holds it in its
      // environment, so a respawn would otherwise silently revert every
      // generated document to English while the HUD still showed EN+KO.
      ws.send(encodeWebSocketControl({
        type: "set_doc_langs", langs: settings.docLangs,
      }));
      // Same reason: a respawned sidecar boots with the shipped defaults, so
      // without this replay a "Just translate" user would silently start
      // generating documents again after any engine restart.
      ws.send(encodeWebSocketControl({
        type: "set_artifacts", artifacts: settings.artifacts,
      }));
      requestTermCandidateSnapshot(ws);

      // 2026-08-07: and only now the outbox — commands the user issued while
      // this socket was down.
      //
      // Deliberately AFTER the replay above, not before. The replayed settings
      // are the environment the sidecar needs in order to finish the trailing
      // utterance of the very session a held `stop` is about to seal; sending
      // the seal first would finalise that meeting under the shipped defaults
      // instead of the user's languages. The obvious hazard of this ordering —
      // a replayed `start` for a NEW meeting jumping ahead of a held `stop`
      // for the old one, which would get the old one refused as stale — cannot
      // arise: both Record entry points require an open connection, and this
      // callback flushes the held outbox synchronously before React can render
      // the just-published `connected` state and accept another click. Model
      // readiness is deliberately not part of this capture-ordering proof.
      // There is no way to be recording a second meeting by the time we get
      // here.
      const { deliver, expired } = partitionForFlush(outbox.current, Date.now());
      outbox.current = [];
      clearTimeout(expiryTimer.current);
      for (const entry of expired) announceLost(entry.data);
      // Each entry is retired only once its frame is actually on the wire. A
      // socket that dies partway through this loop would otherwise take the
      // rest of the outbox with it without a word — the exact failure this
      // module exists to remove, reintroduced at the last possible moment, and
      // invisible because a throw out of `onopen` is swallowed by the event
      // dispatcher. Whatever is left goes back on the queue with its original
      // `queuedAt`, so it keeps the deadline the user was promised rather than
      // getting a fresh two minutes on every reconnect attempt.
      for (let i = 0; i < deliver.length; i++) {
        try {
          ws.send(encodeWebSocketControl(deliver[i].data));
        } catch {
          outbox.current = deliver.slice(i);
          armExpiry();
          break;
        }
      }
      const current = useAppStore.getState();
      for (const sessionId of new Set([
        current.activeSessionId,
        current.viewedSessionId,
        current.wrapUp?.sessionId ?? null,
      ])) {
        requestTerminalDelivery(sessionId);
      }
    };

    ws.onmessage = (event) => {
      if (wsRef.current !== ws || closedByUs.current) return;
      try {
        const msg: SidecarMessage = parseSidecarMessage(event.data);
        // The sidecar sends its initial status only after validating auth.
        if (msg.type === "status" && nativeApp && config.token) recoverySocket.current = ws;
        const pending = pendingRecoverySave.current;
        const isRecoveryReply = msg.cmd === RECOVERY_SAVE_COMMAND
          || (pending && msg.request_id === pending.requestId
              && (msg.type === "ack" || msg.type === "error"));
        if (isRecoveryReply) {
          if (pending && msg.request_id === pending.requestId) {
            const { draft } = pending;
            const receipt = msg as unknown;
            pending.finish(msg.type === "ack" && msg.cmd === RECOVERY_SAVE_COMMAND
              && msg.session_id === pending.sessionId && isRecoveryTranscription(receipt)
              && receipt.rangeKey === draft.rangeKey && receipt.audioSha256 === draft.audioSha256
              && receipt.text === draft.text && receipt.review === draft.review
              ? draft : null);
          }
          return;
        }
        if (msg.type === "translation_partial" || msg.type === "hypothesis") {
          const state = useAppStore.getState();
          const sessionId = typeof msg.session_id === "string" && msg.session_id.trim()
            ? msg.session_id
            : state.activeSessionId ?? (msg.type === "translation_partial" ? state.viewedSessionId : null);
          if (sessionId) {
            // Keep ordered snapshots for caption validation and source-text
            // stabilization. Bind legacy frames on arrival.
            partialFrames.current.push({ ...msg, session_id: sessionId });
            partialFrameBytes.current += parsedFrameBytes.get(msg)!;
            // Background/minimized renderers may suspend rAF indefinitely.
            // Flush in order before their provisional buffer can grow further.
            if (partialFrames.current.length >= MAX_BUFFERED_PARTIAL_FRAMES
                || partialFrameBytes.current >= MAX_WIRE_JSON_BYTES) {
              flushPartialFrames();
              return;
            }
            if (partialAnimationFrame.current === null) {
              partialAnimationFrame.current = requestAnimationFrame(() => {
                if (wsRef.current === ws && !closedByUs.current) flushPartialFrames();
              });
            }
            return;
          }
        }
        // Meter samples publish outside the store and do not change transcript
        // ordering. Finals, session changes and control replies remain barriers.
        if (msg.type !== "audio_level") flushPartialFrames();
        const frame = msg as unknown as Record<string, unknown>;
        if (frame.type === "capture_batching" || (frame.type === "error"
            && (frame.cmd === "get_capture_batching" || frame.cmd === "set_capture_batching"))) {
          if (wsRef.current === ws) useAppStore.getState().applyCaptureBatchingReply(frame);
          return;
        }
        if (wsRef.current === ws) applySummaryRecoveryReply(frame);
        if (frame.type === "minutes_request_status" || (frame.type === "error"
            && frame.cmd === "minutes_request_status" && frame.code === "minutes_request_status_rejected")) {
          if (wsRef.current === ws) useAppStore.getState().applyMinutesRequestStatus(frame);
          return;
        }
        const before = useAppStore.getState();
        const candidateId = typeof frame.candidate_id === "string"
          ? frame.candidate_id
          : null;
        const exactTermDecisionAck = msg.type === "ack"
          && frame.cmd === "confirm_candidate_term"
          && candidateId !== null
          && typeof frame.request_id === "string"
          && before.pendingTermCandidateRequests[candidateId] === frame.request_id
          && before.pendingTermCandidateActions[candidateId] === frame.action;
        handleSidecarMessage(msg);

        if (
          msg.type === "term_candidates_snapshot"
          && typeof frame.request_id === "string"
          && frame.request_id === termSnapshotRequest.current
        ) {
          useAppStore.getState().applyTermCandidateSnapshot(frame);
          termSnapshotRequest.current = null;
        } else if (
          msg.type === "error"
          && frame.code === "term_candidates_unavailable"
          && typeof frame.request_id === "string"
          && frame.request_id === termSnapshotRequest.current
        ) {
          termSnapshotRequest.current = null;
        }
        if (exactTermDecisionAck) requestTermCandidateSnapshot(ws);

        if (msg.type === "terminal_translation" && typeof msg.session_id === "string") {
          terminalRequests.current.delete(msg.session_id);
          const row = useAppStore.getState().chunks.find((chunk) =>
            chunk.sessionId === msg.session_id
            && chunk.uid === msg.id
            && chunk.original === msg.text
            && chunk.translation === msg.translation
            && chunk.language === msg.language
            && chunk.direction === msg.direction
            && chunk.channel === msg.channel
            && chunk.speaker === msg.speaker
            && chunk.pending === false
            && chunk.terminalDelivery?.uid === msg.delivery_uid
            && chunk.terminalDelivery?.jobId === msg.job_id
            && chunk.terminalDelivery?.resultBundleSha256 === msg.result_bundle_sha256
            && chunk.terminalDelivery?.manifestSha256 === msg.manifest_sha256
            && chunk.terminalDelivery?.payloadSha256 === msg.payload_sha256
          );
          if (row && ws.readyState === WebSocket.OPEN) {
            terminalRequests.current.add(msg.session_id);
            try {
              ws.send(encodeWebSocketControl({
                type: "terminal_delivery_ack",
                session_id: msg.session_id,
                delivery_uid: msg.delivery_uid,
                result_bundle_sha256: msg.result_bundle_sha256,
                manifest_sha256: msg.manifest_sha256,
                payload_sha256: msg.payload_sha256,
              }));
            } catch {
              terminalRequests.current.delete(msg.session_id);
            }
          }
        } else if (
          msg.type === "terminal_delivery_idle"
          && typeof msg.session_id === "string"
        ) {
          terminalRequests.current.delete(msg.session_id);
        } else if (
          msg.type === "error"
          && msg.code === "final_result_persistence_failed"
        ) {
          if (typeof msg.session_id === "string") {
            terminalRequests.current.delete(msg.session_id);
          } else {
            terminalRequests.current.clear();
          }
        }

        // A freshly restarted sidecar can capture before models are warm, but
        // never before interrupted-session recovery finishes. Reissue Start at
        // that exact gate (`loading` + capture_ready) or at full readiness.
        if (msg.type === "status" && (
          msg.status === "ready"
          || (msg.status === "loading" && msg.capture_ready === true)
        )) {
          const { isRecording, settings, activeSessionId } = useAppStore.getState();
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(
              encodeWebSocketControl({
                type: "set_primary_lang", lang: settings.primaryLang,
              })
            );
            ws.send(
              encodeWebSocketControl({
                type: "set_doc_langs", langs: settings.docLangs,
              })
            );
            ws.send(
              encodeWebSocketControl({
                type: "set_artifacts", artifacts: settings.artifacts,
              })
            );
            if (isRecording) {
              ws.send(encodeWebSocketControl({
                type: "start",
                mode: settings.mode,
                session_id: activeSessionId,
              }));
            }
          }
        }
        if (typeof msg.session_id === "string") {
          const state = useAppStore.getState();
          const isVisible = msg.session_id === state.activeSessionId
            || msg.session_id === state.viewedSessionId
            || msg.session_id === state.wrapUp?.sessionId;
          if (isVisible && (
            msg.type === "status"
            || msg.type === "session_state"
            || msg.type === "post_job_update"
            || msg.type === "post_job_complete"
          )) {
            requestTerminalDelivery(msg.session_id);
          }
        }
      } catch {
        console.error("[WS] Failed to parse message");
      }
    };

    ws.onclose = disconnected;

    ws.onerror = () => {
      if (wsRef.current !== ws || closedByUs.current) return;
      if (nativeApp) {
        console.debug(transportOpened
          ? "[WS] Sidecar transport failed after opening"
          : "[WS] Sidecar transport failed before opening");
      }
      setConnectionStatus("error");
      // Retire ownership before close: some WebViews never deliver onclose.
      disconnected();
      try { ws.close(); } catch { /* Reconnect is already scheduled. */ }
    };

    wsRef.current = ws;
    connectTimer.current = setTimeout(() => {
      if (wsRef.current !== ws || closedByUs.current) return;
      // This bounds opening only; model readiness remains a separate gate.
      disconnected();
      try { ws.close(); } catch { /* Reconnect is already scheduled. */ }
    }, CONNECT_TIMEOUT_MS);
    // armExpiry is a stable useCallback([]), so naming it here keeps `connect`
    // — and therefore the mount effect below — from being re-created.
  }, [
    setConnectionStatus,
    handleSidecarMessage,
    armExpiry,
    announceLost,
    requestTerminalDelivery,
    requestTermCandidateSnapshot,
    discardPartialFrames,
    flushPartialFrames,
  ]);

  /**
   * Send a command, or account for it.
   *
   * 2026-08-07: this used to `if (OPEN) send(...)` and otherwise do nothing at
   * all. The frame disappeared, the caller was told nothing, and the caller
   * that mattered most was `HUD.performStopRecording` — which had already torn
   * down capture and taken the UI out of "Recording" by the time it got here.
   * A meeting the user was told had ended, and had just been promised was
   * sealed, was neither. Silence is no longer one of the outcomes: a command
   * is sent, held for the next connection, or reported as lost.
   *
   * The return value is advisory — callers that only want the frame delivered
   * can keep ignoring it — but it is here so a caller that needs to keep its
   * own state honest (an editor that must stay dirty, say) can ask.
   */
  const sendMessage = useCallback((data: Record<string, unknown>): SendOutcome => {
    let encoded: string;
    try {
      encoded = encodeWebSocketControl(data);
    } catch {
      announceLost(data);
      return "dropped";
    }
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) {
      if (data.type === "minutes_request_status") {
        if (typeof data.session_id !== "string" || typeof data.request_id !== "string"
            || !useAppStore.getState().beginMinutesRequestStatus(data.session_id, data.request_id)) return "dropped";
        try { ws.send(encoded); return "sent"; }
        catch {
          useAppStore.getState().applyMinutesRequestStatus({ type: "error", cmd: "minutes_request_status",
            code: "minutes_request_status_rejected", session_id: data.session_id, request_id: data.request_id });
          return "dropped";
        }
      }
      try { ws.send(encoded); }
      catch {
        // A failed send obeys the same replay policy as a closed socket:
        // optional creation is dropped, while session-owned seals/fixes stay held.
        if (!isReplayable(data)) { announceLost(data); return "dropped"; }
        const { outbox: next, evicted } = admit(outbox.current, { data, queuedAt: Date.now() });
        outbox.current = next;
        announceHeld(data);
        for (const entry of evicted) announceLost(entry.data);
        armExpiry();
        return "held";
      }
      // 2026-08-07: starting a meeting is what retires a finished-meeting
      // banner. Those are kept through `status: ready` on purpose, so
      // something has to end them, and this is the honest moment: the user is
      // demonstrably back at the HUD and has moved on. It is done HERE rather
      // than on the sidecar's `session_state: starting` because that message
      // is filtered out in precisely the case that sets the banner — adopting
      // a new session id requires `activeSessionId` to be null, and after an
      // undelivered stop it is still the dead session's.
      if (data.type === "start"
          && isFinishedMeetingBanner(useAppStore.getState().sidecarErrorCode)) {
        useAppStore.setState({ sidecarError: null, sidecarErrorCode: null });
      }
      return "sent";
    }
    if (!isReplayable(data)) {
      announceLost(data);
      return "dropped";
    }
    const { outbox: next, evicted } = admit(outbox.current, {
      data, queuedAt: Date.now(),
    });
    outbox.current = next;
    // Hold first, then the losses — deliberately in that order. The toast is
    // a single slot, so whichever speaks last is what stays on screen, and
    // "something you asked for earlier is not happening" outranks "the thing
    // you just did is queued".
    announceHeld(data);
    for (const entry of evicted) announceLost(entry.data);
    armExpiry();
    return "held";
  }, [armExpiry, announceHeld, announceLost]);

  const saveRecoveryTranscriptionOnSocket = useCallback((
    sessionId: string,
    recoveryTranscript: RecoveryTranscription,
  ): Promise<RecoveryTranscription | null> => {
    if (!isRecoveryTranscription(recoveryTranscript)) return Promise.resolve(null);
    const { rangeKey, audioSha256, text, review } = recoveryTranscript;
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || ws !== recoverySocket.current
        || pendingRecoverySave.current) return Promise.resolve(null);
    const requestId = nextActionRequestId("recovery-transcript");
    const draft = { rangeKey, audioSha256, text, ...(review === undefined ? {} : { review }) };
    return new Promise((resolve) => {
      const finish = (saved: RecoveryTranscription | null) => {
        if (pendingRecoverySave.current?.requestId !== requestId) return;
        clearTimeout(timer);
        pendingRecoverySave.current = null;
        resolve(saved);
      };
      const timer = setTimeout(() => finish(null), RECOVERY_SAVE_TIMEOUT_MS);
      pendingRecoverySave.current = { requestId, sessionId, draft, finish };
      try {
        ws.send(encodeWebSocketControl({
          type: RECOVERY_SAVE_COMMAND, request_id: requestId, session_id: sessionId, ...draft,
        }));
      } catch {
        finish(null);
      }
    });
  }, []);

  const sendAudio = useCallback((pcm: ArrayBuffer) => {
    // Capture readiness is the open authenticated transport, not STT/MT model
    // warmth. The sidecar owns a durable pre-model capture lane specifically
    // so these first frames are retained and processed after warm-up.
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(pcm);
    }
  }, []);

  useEffect(() => {
    closedByUs.current = false;
    connect();
    return () => {
      closedByUs.current = true;
      clearTimeout(reconnectTimer.current);
      clearTimeout(connectTimer.current);
      // No notice on the way out: unmount is the window closing, and a toast
      // rendered into a tree that is being torn down is not "telling the
      // user" anything. Clearing the timer is what matters — a sweep that
      // fires after unmount would announce a lost command into a HUD that is
      // gone, or into the next one to mount.
      clearTimeout(expiryTimer.current);
      discardPartialFrames();
      recoverySocket.current = null;
      pendingRecoverySave.current?.finish(null);
      const socket = wsRef.current;
      wsRef.current = null;
      socket?.close();
    };
  }, [connect, discardPartialFrames]);

  useEffect(() => useAppStore.subscribe((state, previous) => {
    if (state.activeSessionId !== previous.activeSessionId) {
      requestTerminalDelivery(state.activeSessionId);
    }
    if (state.viewedSessionId !== previous.viewedSessionId) {
      requestTerminalDelivery(state.viewedSessionId);
    }
    if (state.wrapUp?.sessionId !== previous.wrapUp?.sessionId) {
      requestTerminalDelivery(state.wrapUp?.sessionId);
    }
  }), [requestTerminalDelivery]);

  return { sendMessage, sendAudio, connect, saveRecoveryTranscriptionOnSocket };
}
