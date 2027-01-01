import { useEffect, useMemo, useRef, useState } from "react";
import { PanelTransition } from "./PanelTransition";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import {
  listSessions,
  listAllSessions,
  countSessions,
  storageStatus,
  readSessionFile,
  saveRecoveryTranscription,
  openSessionDir,
  SESSION_LIMIT_MAX,
  SESSION_PAGE_LIMIT,
  type SessionInfo,
  type RecoveryTranscription,
} from "../lib/services";
import { useMeetingDocumentOpen } from "../hooks/useMeetingDocumentOpen";
import { copyToClipboard } from "../lib/clipboard";
import {
  sessionTitle, sessionMetadata, sessionDisplayName, saveSessionDisplayName,
  formatBytes, sessionBadges, filterSessions,
  SESSION_PAGE_SIZE, type SessionAge, type SessionFilter,
} from "../lib/sessions";
import { SessionReview } from "./SessionReview";
import { playSessionClip } from "./SessionCorrection";
import { StructuredSummary, parseStructuredSummary, plainSummaryText } from "./StructuredSummary";
import { OptionalDeliverables } from "./OptionalDeliverables";
import { OverflowMenu, type OverflowItem } from "./OverflowMenu";
import { storageEpoch } from "../lib/storageEpoch";
import { summaryChoiceBlockedReason } from "../lib/summaryChoice";
import { missingTranslationSources, matchesCitationTranslation, savedTranscriptEntry } from "../lib/transcript";
import type { EomJobCard } from "../stores/slices/eomSlice";
import { uiText } from "../lib/uiLanguage";
import { artifactClassLabel } from "../lib/artifactClassLabel";
import type { SendOutcome } from "../lib/commandOutbox";
import type { MeetingSummaryJson, MeetingSummarySourceLine, UiLanguage } from "../types";
import { useDialog } from "../hooks/useDialog";
import { cancelStorageCommand, prepareStorageCommand } from "../lib/storageProtocol";

type SpeechRange = {
  key: string;
  start: number;
  label: string;
  channel?: "mic" | "system";
  playbackPath: string | null;
  contextPlaybackPath?: string;
  manual?: Omit<RecoveryTranscription, "rangeKey"> & { sidecarSave: boolean };
};

const GAP_PAGE_SIZE = 10;
const MANUAL_TRANSCRIPTION_BYTE_LIMIT = 4096;

type ViewKind = "transcript.txt" | "summary.txt" | "review";
function findSummarySourceLine(content: string, source: MeetingSummarySourceLine): number | null {
  const lines = content.split("\n");
  const matches: number[] = [];
  let row = 0;
  for (const [index, line] of lines.entries()) {
    const match = savedTranscriptEntry.exec(line);
    if (!match) continue;
    row += 1;
    const original = match[1];
    const translation = lines[index + 1]?.match(/^\s*->\s*(.*)$/)?.[1] ?? "";
    if (original.trim() === source.original.trim() && matchesCitationTranslation(translation, source.translation)) {
      matches.push(row);
    }
  }
  return matches.length === 1 ? matches[0] : null;
}

const UI_LOAD_TIMEOUT_MS = 8000;

async function withinUiDeadline<T>(task: Promise<T>): Promise<{ value: T } | null> {
  let timer = 0;
  try {
    return await Promise.race([
      task.then((value) => ({ value })),
      new Promise<null>((resolve) => {
        timer = window.setTimeout(() => resolve(null), UI_LOAD_TIMEOUT_MS);
      }),
    ]);
  } finally {
    window.clearTimeout(timer);
  }
}

/**
 * Findable list of recorded sessions (newest first) with an in-app viewer for
 * each session's transcript / summary — so the recordings/ archive isn't just
 * raw timestamp folders in Finder. Backed by the list_sessions /
 * read_session_file Tauri commands; degrades to an "unavailable here" message
 * in a plain browser (services return null).
 */
interface SessionBrowserProps {
  sendCommand: (data: Record<string, unknown>) => SendOutcome | void;
  saveRecoveryTranscriptionOnSocket?: (
    name: string, draft: RecoveryTranscription,
  ) => Promise<RecoveryTranscription | null>;
}

/**
 * MX.003b delete, the honest version (2026-08-08 audit, F-16).
 *
 * The confirmation shows the sidecar's OWN enumeration — the dry run of the
 * same function that does the deleting — and nothing is confirmable until that
 * enumeration has arrived. What it replaces was a sentence this file made up
 * ("its audio, transcript, notes and every document it produced"), approved
 * before the backend had said anything, followed by a fire-and-forget delete
 * whose result — including a refusal — the panel never learned.
 *
 * Deliberately spare: bounded counts, bytes, and allowlisted artifact classes.
 * Absolute paths and backend diagnostics never cross the WebSocket boundary.
 */
function PurgeDialog({
  onConfirm, onDismiss, canDelete, language,
}: {
  onConfirm: () => void;
  onDismiss: () => void;
  canDelete: boolean;
  language: UiLanguage;
}) {
  const purge = useAppStore((s) => s.purge);
  const dialogRef = useDialog(purge?.phase === "confirm", onDismiss);
  if (!purge) return null;
  const { phase, report, reason } = purge;
  const t = (english: string, korean: string) => uiText(language, english, korean);

  if (phase === "previewing" || phase === "deleting") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mb-2 rounded-md border border-white/12 bg-white/[0.04] p-2 text-[11px] text-white/70"
      >
        {phase === "previewing" ? t("Checking what would be deleted…", "삭제할 항목 확인 중…") : t("Deleting…", "삭제 중…")}
      </div>
    );
  }

  if (phase === "refused") {
    return (
      <div
        role="alert"
        className="mb-2 rounded-md border border-accent-alert/40 bg-accent-alert/10 p-2 text-[11px] leading-snug text-white/85"
      >
        <p className="mb-1.5">{reason ?? t("Couldn’t delete", "삭제하지 못함")}</p>
        <button type="button" onClick={onDismiss} className="glass-button px-2 py-0.5 text-[11px]">
          {t("OK", "확인")}
        </button>
      </div>
    );
  }

  if (phase === "done") {
    const failed = report?.ok !== true;
    return (
      <div
        role="status"
        aria-live="polite"
        className={`mb-2 rounded-md border p-2 text-[11px] leading-snug text-white/85 ${
          failed
            ? "border-accent-alert/40 bg-accent-alert/10"
            : "border-white/12 bg-white/[0.04]"
        }`}
      >
        <p className="mb-1.5">
          {failed
            ? t("Some files remain", "일부 파일이 남아 있음")
            : t("Meeting deleted.", "회의를 삭제했습니다.")}
        </p>
        <button type="button" onClick={onDismiss} className="glass-button px-2 py-0.5 text-[11px]">
          {t("OK", "확인")}
        </button>
      </div>
    );
  }

  // phase === "confirm": the enumeration is in.
  const nothing = report === null || report.artifactPathCount === 0;
  return (
    <div
      ref={dialogRef}
      role="dialog"
      aria-modal="true"
      aria-label={t("Delete this meeting", "이 회의 삭제")}
      aria-describedby={nothing ? undefined : "purge-meeting-consequence"}
      className="mb-2 rounded-md border border-accent-alert/40 bg-accent-alert/10 p-2 text-[11px] leading-snug text-white/85"
    >
      {nothing ? (
        <p className="mb-1.5">{t("Nothing to delete", "삭제할 항목 없음")}</p>
      ) : (
        <>
          <p id="purge-meeting-consequence" className="mb-1.5">
            {language === "ko"
              ? `이 기기에서 저장 항목 ${report.artifactPathCount}개${report.totalBytes > 0 ? ` (${formatBytes(report.totalBytes)})` : ""}를 삭제할까요? 이 작업은 되돌릴 수 없습니다.`
              : <>Delete {report.artifactPathCount} stored item{report.artifactPathCount !== 1 ? "s" : ""}{report.totalBytes > 0 && ` (${formatBytes(report.totalBytes)})`} from this device? This cannot be undone.</>}
          </p>
          <p className="mb-1.5 text-white/60">
            {report.artifactClassCounts.map((entry) => `${artifactClassLabel(
              language, entry.artifactClass,
            )} × ${entry.count}`).join(" · ")}
          </p>
        </>
      )}
      <div className="flex gap-2">
        {!nothing && (
          <button
            type="button"
            data-malbit-e2e="purge-confirm"
            onClick={onConfirm}
            disabled={!canDelete}
            title={!canDelete
              ? t("Reconnect to delete", "삭제하려면 다시 연결")
              : undefined}
            className="glass-button px-2 py-0.5 text-[11px] text-accent-alert disabled:cursor-not-allowed disabled:opacity-40"
          >
            {t("Delete permanently", "영구 삭제")}
          </button>
        )}
        <button type="button" onClick={onDismiss} data-malbit-e2e="purge-cancel" data-dialog-initial-focus className="glass-button px-2 py-0.5 text-[11px]">
          {nothing ? t("Close", "닫기") : t("Keep", "유지")}
        </button>
      </div>
    </div>
  );
}

export function SessionBrowser({ sendCommand, saveRecoveryTranscriptionOnSocket }: SessionBrowserProps) {
  // 2026-08-06 audit (L-4): selector form, not a bare `useAppStore()` — see
  // the note in stores/appStore.ts for why that matters here.
  const {
    showSessions, setShowSessions, openExclusivePanel,
    sessionBrowserQuery, setSessionBrowserQuery,
    isRecording, capturePending, connectionStatus,
    pendingSessionFocus, setPendingSessionFocus,
    pendingTranscriptHighlight, setPendingTranscriptHighlight,
    pendingTranscriptLineIds, setPendingTranscriptLineIds,
    pendingReviewUtteranceId, setPendingReviewUtteranceId,
    setViewedSessionId,
    purge, purgePreviewRequested, purgeConfirmed, purgeDismissed,
    language,
  } = useAppStore(
    useShallow((s) => ({
      showSessions: s.showSessions, setShowSessions: s.setShowSessions,
      sessionBrowserQuery: s.sessionBrowserQuery, setSessionBrowserQuery: s.setSessionBrowserQuery,
      openExclusivePanel: s.openExclusivePanel,
      isRecording: s.isRecording, capturePending: s.capturePending,
      connectionStatus: s.connectionStatus,
      pendingSessionFocus: s.pendingSessionFocus, setPendingSessionFocus: s.setPendingSessionFocus,
      pendingTranscriptHighlight: s.pendingTranscriptHighlight,
      setPendingTranscriptHighlight: s.setPendingTranscriptHighlight,
      pendingTranscriptLineIds: s.pendingTranscriptLineIds,
      setPendingTranscriptLineIds: s.setPendingTranscriptLineIds,
      pendingReviewUtteranceId: s.pendingReviewUtteranceId,
      setPendingReviewUtteranceId: s.setPendingReviewUtteranceId,
      setViewedSessionId: s.setViewedSessionId,
      purge: s.purge, purgePreviewRequested: s.purgePreviewRequested,
      purgeConfirmed: s.purgeConfirmed, purgeDismissed: s.purgeDismissed,
      language: s.settings.uiLanguage,
    }))
  );
  const [sessions, setSessions] = useState<SessionInfo[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [refreshCompleted, setRefreshCompleted] = useState(0);
  const [refreshSucceeded, setRefreshSucceeded] = useState(0);
  const [refreshResult, setRefreshResult] = useState<"idle" | "pending" | "success" | "timeout" | "unavailable" | "error">("idle");
  const refreshing = loading && refreshResult === "pending";
  const [unavailable, setUnavailable] = useState(false);
  const [selected, setSelected] = useState<SessionInfo | null>(null);
  const [speechRanges, setSpeechRanges] = useState<{
    name: string; epoch: number;
    reviewSnapshot?: string;
    uncertain: SpeechRange[]; unsupported: SpeechRange[]; liveCount: number;
  } | null>(null);
  const [speechRangeUnavailable, setSpeechRangeUnavailable] = useState(false);
  const [reviewMetadataUnavailable, setReviewMetadataUnavailable] = useState(false);
  const speechPlayback = useRef<AbortController | null>(null);
  const [speechPlaying, setSpeechPlaying] = useState<string | null>(null);
  const [failedSpeechClip, setFailedSpeechClip] = useState<string | null>(null);
  const [manualEditor, setManualEditor] = useState<RecoveryTranscription & {
    original: NonNullable<SpeechRange["manual"]>;
    label: string; channel: SpeechRange["channel"];
    pending: boolean; failed: boolean;
  } | null>(null);
  const [gapPage, setGapPage] = useState(0);
  const [showSavedGaps, setShowSavedGaps] = useState(false);
  const manualView = useRef(0);
  const [manualRefresh, setManualRefresh] = useState(0);
  const [receiptSnapshot, setReceiptSnapshot] = useState<{ row: SessionInfo; epoch: number } | null>(null);
  const [viewKind, setViewKind] = useState<ViewKind>("transcript.txt");
  const [content, setContent] = useState("");
  const [contentState, setContentState] = useState<"idle" | "loading" | "ready" | "unavailable">("idle");
  const retryTranscript = useRef<string | null>(null);
  const [transcriptQuery, setTranscriptQuery] = useState("");
  const [summarySource, setSummarySource] = useState<MeetingSummarySourceLine | null>(null);
  const [transcriptOffset, setTranscriptOffset] = useState(0);
  // F-21: find one meeting among hundreds.
  const { text: query, filter, age } = sessionBrowserQuery;
  const setQuery = (text: string) => setSessionBrowserQuery({ text });
  const setFilter = (filter: SessionFilter) => setSessionBrowserQuery({ filter });
  const setAge = (age: SessionAge) => setSessionBrowserQuery({ age });
  const [visible, setVisible] = useState(SESSION_PAGE_SIZE);
  const [nameEdit, setNameEdit] = useState<{ sessionName: string; draft: string } | null>(null);
  const [reviewFocus, setReviewFocus] = useState<string | null>(null);
  const terminalDeliveryFingerprint = useAppStore((s) => {
    if (!selected) return "";
    return s.chunks
      .filter((chunk) =>
        chunk.sessionId === selected.name && chunk.terminalDelivery !== undefined
      )
      .map((chunk) =>
        `${chunk.uid ?? ""}:${chunk.terminalDelivery?.payloadSha256 ?? ""}`
      )
      .join("|");
  });
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const captureLocked = isRecording || capturePending;
  const purgeAvailable = connectionStatus === "connected";

  // 2026-08-08 audit (F-19): request tokens.
  //
  // Both of these are async reads whose results land whenever the disk gets
  // round to them. Selecting session A then B fast enough — one click, one
  // keyboard repeat — could let A's slower read call setContent last, so B's
  // header sat above A's transcript with nothing on screen admitting it.
  // SessionReview already had this guard; it just was not applied here.
  const openToken = useRef(0);
  const refreshToken = useRef(0);
  const refreshInFlight = useRef(false);
  const pageInFlight = useRef<number | null>(null);
  const citationMark = useRef<HTMLElement | null>(null);
  const searchMark = useRef<HTMLElement | null>(null);
  const citationLookup = useRef<string | null>(null);
  const lastTerminalRefresh = useRef("");

  // A component teardown is also a visibility boundary. Without this cleanup
  // an error boundary/navigation unmount could leave a historical session
  // marked as reviewed and admit its later websocket traffic into another UI.
  useEffect(() => () => {
    openToken.current += 1;
    refreshToken.current += 1;
    setViewedSessionId(null);
  }, [setViewedSessionId]);

  // The archive is an idle-only workflow. Hide it in the same render that a
  // capture starts, retire in-flight disk reads, and clear any destructive
  // confirmation before closing the store panel.
  useEffect(() => {
    if (!showSessions || !captureLocked) return;
    openToken.current += 1;
    refreshToken.current += 1;
    if (purge) purgeDismissed();
    setShowSessions(false);
  }, [showSessions, captureLocked, purge, purgeDismissed, setShowSessions]);

  // 2026-08-08: `list_sessions` is bounded (200 rows by default, 1000 ceiling)
  // and `count_sessions` is the authoritative total. Rendering the first page
  // as if it were the archive is exactly the "list that silently claims to be
  // complete when it isn't" that must not ship — so the total is tracked
  // separately, and a search loads the rest before it filters (below).
  const [total, setTotal] = useState<number | null>(null);
  const [pressure, setPressure] = useState<"ok" | "low" | "critical" | "unknown">("unknown");

  const refresh = async () => {
    const token = ++refreshToken.current;
    refreshInFlight.current = true;
    const hadSessions = sessions !== null;
    setLoading(true);
    setRefreshResult("pending");
    let result: { value: [SessionInfo[] | null, number | null] } | null = null;
    let rejected = false;
    try {
      result = await withinUiDeadline(
        Promise.all([listSessions(SESSION_PAGE_LIMIT, 0), countSessions()]),
      );
    } catch {
      rejected = true;
    }
    if (token !== refreshToken.current) return;
    refreshInFlight.current = false;
    setLoading(false);
    if (!result) {
      setRefreshCompleted((value) => value + 1);
      setRefreshResult(rejected ? "error" : "timeout");
      if (!hadSessions) setUnavailable(true);
      return;
    }
    const [rows, count] = result.value;
    if (rows === null) {
      setRefreshCompleted((value) => value + 1);
      setRefreshResult("unavailable");
      if (!hadSessions) setUnavailable(true);
      return;
    }
    setUnavailable(false);
    setSessions(rows);
    setSelected((current) => current ? (rows.find((row) => row.name === current.name) ?? current) : null);
    setTotal(count ?? rows.length);
    setRefreshCompleted((value) => value + 1);
    setRefreshSucceeded((value) => value + 1);
    setRefreshResult("success");
    // Disk headroom is fetched here because this is the panel where a user can
    // do something about it. `unknown` is not a warning — it means the volume
    // could not be measured — so it renders nothing.
    void storageStatus().then((s) => {
      if (token === refreshToken.current && s) setPressure(s.pressure);
    });
  };

  /** Append the next bounded page. */
  const loadMore = async () => {
    const token = refreshToken.current;
    const loaded = sessions?.length ?? 0;
    if (refreshInFlight.current || pageInFlight.current === token || loaded >= SESSION_LIMIT_MAX) return;
    pageInFlight.current = token;
    setLoading(true);
    const result = await withinUiDeadline(listSessions(SESSION_PAGE_LIMIT, loaded)).catch(() => null);
    if (token !== refreshToken.current) return;
    pageInFlight.current = null;
    setLoading(false);
    if (!result || result.value === null) return;
    const rows = result.value;
    if (rows.length) setSessions((current) => [...(current ?? []), ...rows]);
  };

  // Load the list whenever the panel becomes visible; reset any open session.
  useEffect(() => {
    if (!showSessions || captureLocked) {
      openToken.current += 1;
      refreshToken.current += 1;
      refreshInFlight.current = false;
      setLoading(false);
      setSelected(null);
      setNameEdit(null);
      setViewedSessionId(null);
      return;
    }
    void refresh();
  }, [showSessions, captureLocked, setViewedSessionId]);

  // The list keeps itself current: when the window regains focus or becomes
  // visible again, and when the user comes back from a meeting to the list.
  const refreshRef = useRef(refresh);
  refreshRef.current = refresh;
  useEffect(() => {
    if (!showSessions || captureLocked || selected) return;
    const again = () => {
      if (document.visibilityState === "hidden" || refreshInFlight.current) return;
      void refreshRef.current();
    };
    window.addEventListener("focus", again);
    document.addEventListener("visibilitychange", again);
    return () => {
      window.removeEventListener("focus", again);
      document.removeEventListener("visibilitychange", again);
    };
  }, [showSessions, captureLocked, selected === null]);
  // Refreshing the list is the last step of a delete: leaving a row for a
  // folder that is gone is the same lie in the other direction.
  const purgeSucceeded = purge?.phase === "done" && purge.report?.ok === true;
  const receiptStorageEpoch = storageEpoch();
  const reviewSession = viewKind === "transcript.txt"
    && (selected?.transcript_needs_review || selected?.has_audio)
    ? selected.name : null;
  const speechRangeSession = contentState === "ready" ? reviewSession : null;
  useEffect(() => {
    setManualEditor(null);
    setGapPage(0);
    setShowSavedGaps(false);
    setSpeechRangeUnavailable(false);
    setReviewMetadataUnavailable(false);
  }, [showSessions, captureLocked, reviewSession]);
  useEffect(() => {
    // Native drafts may outlive a socket. Pending writes and socket leases cannot.
    setManualEditor((current) => current?.pending || current?.original.sidecarSave ? null : current);
    return () => { manualView.current += 1; };
  }, [showSessions, captureLocked, speechRangeSession, receiptStorageEpoch]);
  const reviewSnapshot = JSON.stringify([selected?.manifest_revision, selected?.recovery_revision,
    selected?.drops_revision, selected?.transcript_needs_review, manualRefresh]);
  useEffect(() => {
    if (!showSessions || !speechRangeSession) {
      setSpeechRanges(null);
      return;
    }
    let cancelled = false;
    let retryTimer: number | undefined;
    const retry = () => {
      if (cancelled || receiptStorageEpoch !== storageEpoch()) return;
      setSpeechRangeUnavailable(true);
      retryTimer = window.setTimeout(() => {
        if (!cancelled && receiptStorageEpoch === storageEpoch()) {
          setManualRefresh((version) => version + 1);
        }
      }, 5000);
    };
    setSpeechRanges((current) =>
      current?.name === speechRangeSession && current.epoch === receiptStorageEpoch ? current : null);
    setFailedSpeechClip(null);
    void Promise.all([
      withinUiDeadline(readSessionFile(speechRangeSession, "asr_drops.jsonl")).catch(() => null),
      selected?.transcript_needs_review
        ? withinUiDeadline(readSessionFile(speechRangeSession, "recovery_ranges.jsonl")).catch(() => null)
        : null,
    ]).then(([result, recovery]) => {
      if (cancelled || receiptStorageEpoch !== storageEpoch()) return;
      // A refused required read is unknown, not an empty recovery view.
      // Keep known ranges and drafts; retry this same unchanged revision.
      const unavailable = Boolean((selected?.transcript_needs_review && recovery?.value == null)
        || (selected?.drops_revision && result?.value == null));
      if (unavailable) retry();
      else setSpeechRangeUnavailable(false);
      const ranges: NonNullable<typeof speechRanges> = {
        name: speechRangeSession, epoch: receiptStorageEpoch, uncertain: [], unsupported: [], liveCount: 0,
      };
      const clock = (seconds: number) =>
        `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
      const seen = new Set<string>();
      const recoveryLines = (recovery?.value ?? "").split("\n").filter(line => line.trim());
      for (const line of recoveryLines) {
        let row;
        try { row = JSON.parse(line); } catch { continue; }
        if (!row || !["mic", "system"].includes(row.channel)
            || !Number.isSafeInteger(row.start) || !Number.isSafeInteger(row.end)
            || row.start < 0 || row.end <= row.start) continue;
        const key = `${row.channel}-${row.start}-${row.end}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const start = row.start / 16000;
        const end = row.end / 16000;
        const playable = row.end - row.start <= 30 * 16000;
        ranges.uncertain.push({
          key, start, channel: row.channel,
          label: `${clock(Math.floor(start))}–${clock(Math.ceil(end))}`,
          playbackPath: playable ? `recovery-audio/${key}.wav` : null,
          contextPlaybackPath: playable ? `recovery-context/${key}.wav` : undefined,
          manual: playable && typeof row.audioSha256 === "string" && /^[a-f0-9]{64}$/.test(row.audioSha256)
            ? {
              audioSha256: row.audioSha256,
              text: row.review === undefined && typeof row.transcript === "string" ? row.transcript.trim() : "",
              review: row.transcript === undefined && (row.review === "no_speech" || row.review === "unintelligible")
                ? row.review : undefined,
              sidecarSave: row.sidecarSave === true,
            } : undefined,
        });
      }
      // A skipped or duplicate record cannot prove that every gap was reviewed.
      let reviewDataComplete = !unavailable && recoveryLines.length === ranges.uncertain.length;
      const live = new Set<string>();
      for (const [index, line] of (result?.value ?? "").split("\n").entries()) {
        if (!line.trim()) continue;
        let row;
        try {
          row = JSON.parse(line);
        } catch {
          reviewDataComplete = false;
          continue;
        }
        if (!row || typeof row !== "object" || Array.isArray(row)
            || typeof row.drop_reason !== "string") {
          reviewDataComplete = false;
          continue;
        }
        const start = row?.audio_start_s;
        const end = row?.audio_end_s;
        const kind = row?.drop_reason === "speech_language_uncertain"
          || row?.drop_reason === "speech_measurement_uncertain"
          || row?.drop_reason === "prompt_echo"
          || row?.drop_reason === "hallucination" ? "uncertain"
          : row?.drop_reason === "third_language_probability"
            && row.third_language_gate?.quarantined === true
            && row.third_language_gate.outcome === "third_language_quarantined" ? "unsupported" : null;
        if (!kind) continue;
        if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) {
          reviewDataComplete = false;
          continue;
        }
        const key = `${row.channel}-${Math.round(start * 16000)}-${Math.round(end * 16000)}`;
        // Keep the verified recovery playback path when both logs name the same clip.
        if (kind === "uncertain") live.add(key);
        if (seen.has(key)) continue;
        seen.add(key);
        const range = {
          key, start,
          label: `${clock(Math.floor(start))}–${clock(Math.ceil(end))}`,
          channel: row.channel === "mic" || row.channel === "system" ? row.channel as "mic" | "system" : undefined,
          playbackPath: (row.channel === "mic" || row.channel === "system") && end - start <= 30
            ? `review-audio/${index}.wav` : null,
        };
        ranges[kind].push(range);
      }
      if (reviewDataComplete) ranges.reviewSnapshot = reviewSnapshot;
      ranges.liveCount = ranges.uncertain.filter(row => live.has(row.key)).length;
      ranges.uncertain.sort((a, b) =>
        Number(live.has(b.key)) - Number(live.has(a.key)) || a.start - b.start);
      // Rebind only to the same audio, review decision and storage route.
      if (!unavailable) setManualEditor((current) => {
        if (!current || current.pending) return current;
        const fresh = ranges.uncertain.find((range) => range.key === current.rangeKey)?.manual;
        const { original } = current;
        return fresh && fresh.audioSha256 === original.audioSha256 && fresh.text === original.text
          && fresh.review === original.review && fresh.sidecarSave === original.sidecarSave ? current : null;
      });
      setSpeechRanges((current) => unavailable && current?.name === speechRangeSession
        && current.epoch === receiptStorageEpoch ? current : ranges);
    }).catch(retry);
    return () => { cancelled = true; window.clearTimeout(retryTimer); };
  }, [showSessions, speechRangeSession, receiptStorageEpoch, selected?.transcript_needs_review,
    selected?.manifest_revision, selected?.recovery_revision, selected?.drops_revision, manualRefresh, reviewSnapshot]);
  const visibleSpeechRanges = speechRanges?.name === speechRangeSession
    && speechRanges.epoch === receiptStorageEpoch ? speechRanges : null;
  const editingRange = visibleSpeechRanges?.uncertain.find((range) =>
    range.key === manualEditor?.rangeKey && range.manual?.audioSha256 === manualEditor?.audioSha256);
  const manualDirty = Boolean(manualEditor && (
    manualEditor.text !== manualEditor.original.text || manualEditor.review !== manualEditor.original.review
  ));
  const keepGapDraft = manualDirty || Boolean(manualEditor?.pending);
  const speechLane = (channel: SpeechRange["channel"]) => channel === "mic"
    ? t("Microphone", "마이크")
    : channel === "system" ? t("System audio", "시스템 오디오") : "";
  const allGaps = visibleSpeechRanges?.uncertain ?? [];
  const reviewLabel = (review: NonNullable<RecoveryTranscription["review"]>) => review === "no_speech"
    ? t("No speech", "음성 없음") : t("Unintelligible speech", "알아들을 수 없는 말");
  const savedGaps = allGaps.filter(({ manual }) => manual?.text || manual?.review);
  const unsavedGaps = allGaps.filter(({ manual }) => manual && !manual.text && !manual.review);
  const followUpGaps = allGaps.filter(({ manual }) => manual?.review === "unintelligible");
  const humanReviewComplete = visibleSpeechRanges?.reviewSnapshot === reviewSnapshot
    && !speechRangeUnavailable && !reviewMetadataUnavailable && !keepGapDraft && allGaps.length > 0
    && savedGaps.length === allGaps.length && followUpGaps.length === 0;
  const editGap = (range: SpeechRange) => {
    if (!range.manual) return;
    const { audioSha256, text, review } = range.manual;
    setManualEditor({
      original: range.manual, rangeKey: range.key, label: range.label, channel: range.channel,
      audioSha256, text, review, pending: false, failed: false,
    });
  };
  const visibleGaps = showSavedGaps ? savedGaps : allGaps;
  const gapCount = visibleGaps.length;
  const lastGapPage = Math.max(0, Math.ceil(gapCount / GAP_PAGE_SIZE) - 1);
  const page = Math.min(gapPage, lastGapPage);
  const firstGap = page * GAP_PAGE_SIZE;
  const changeGapPage = (target: number) => {
    setManualEditor(null);
    setGapPage(target);
  };
  const manualText = manualEditor?.text.trim() ?? "";
  const manualTooLong = manualText.length > 0
    && new TextEncoder().encode(manualText).length > MANUAL_TRANSCRIPTION_BYTE_LIMIT;
  const saveManualTranscription = async () => {
    if (!manualEditor || manualEditor.pending || !editingRange || !visibleSpeechRanges
        || (!manualText && !manualEditor.review) || manualTooLong) return;
    const { name, epoch } = visibleSpeechRanges;
    const view = manualView.current;
    const ownsView = () => {
      const current = useAppStore.getState();
      return manualView.current === view && epoch === storageEpoch() && current.showSessions
        && current.viewedSessionId === name && !current.isRecording && !current.capturePending;
    };
    if (!ownsView()) return;
    const saving = { ...manualEditor, pending: true, failed: false };
    setManualEditor(saving);
    const save = editingRange.manual?.sidecarSave
      ? saveRecoveryTranscriptionOnSocket : saveRecoveryTranscription;
    const saved = save ? await save(name, {
      rangeKey: saving.rangeKey, audioSha256: saving.audioSha256, text: manualText,
      ...(saving.review && { review: saving.review }),
    }).catch(() => null) : null;
    if (!ownsView()) return;
    if (!saved) {
      setManualEditor((current) => current === saving ? { ...saving, pending: false, failed: true } : current);
      return;
    }
    setSpeechRanges((current) => current?.name === name && current.epoch === epoch ? {
      ...current,
      uncertain: current.uncertain.map((range) =>
        range.key === saved.rangeKey && range.manual && range.manual.audioSha256 === saved.audioSha256
          ? { ...range, manual: { ...range.manual, text: saved.text, review: saved.review } } : range),
    } : current);
    setManualEditor((current) => current === saving ? null : current);
    setManualRefresh((version) => version + 1);
  };
  useEffect(() => () => speechPlayback.current?.abort(), [
    showSessions, captureLocked, speechRangeSession, receiptStorageEpoch,
  ]);

  const listenToSpeech = async (path: string) => {
    if (!visibleSpeechRanges || captureLocked || !showSessions
      || visibleSpeechRanges.epoch !== storageEpoch()) return;
    if (speechPlayback.current) {
      speechPlayback.current.abort();
      return;
    }
    const controller = new AbortController();
    speechPlayback.current = controller;
    setFailedSpeechClip(null);
    setSpeechPlaying(path);
    const played = await playSessionClip(visibleSpeechRanges.name, path, { signal: controller.signal });
    if (speechPlayback.current === controller) {
      speechPlayback.current = null;
      setSpeechPlaying(null);
      if (!played && !controller.signal.aborted) setFailedSpeechClip(path);
    }
  };
  const speechListenAction = (path: string | null, withContext = false) => {
    if (!selected?.has_audio || !path || captureLocked) return null;
    const playing = speechPlaying === path;
    const listenLabel = withContext ? t("Listen with context", "앞뒤 음성과 함께 듣기") : t("Listen", "듣기");
    const stopLabel = withContext ? t("Stop context audio", "앞뒤 음성 재생 중지") : t("Stop audio", "음성 재생 중지");
    return (
      <>
        <button
          type="button"
          className="ml-2 underline underline-offset-2"
          disabled={speechPlaying !== null && !playing}
          aria-label={playing ? stopLabel : withContext ? listenLabel : t("Listen to saved speech", "저장된 음성 듣기")}
          title={withContext ? t(
            "Includes up to 1 second before and after on the same audio track.",
            "같은 오디오 트랙에서 구간 앞뒤로 최대 1초씩 함께 재생합니다.",
          ) : undefined}
          onClick={() => void listenToSpeech(path)}
        >
          {playing ? t("Stop", "중지") : listenLabel}
        </button>
        {failedSpeechClip === path && (
          <span className="ml-2" role="status">{t("Couldn’t play this clip.", "이 구간을 재생할 수 없습니다.")}</span>
        )}
      </>
    );
  };
  const [savedSummary, setSavedSummary] = useState<{
    name: string;
    text: string;
    epoch: number;
    json: MeetingSummaryJson;
  } | null>(null);
  const summaryName = showSessions && !captureLocked && viewKind === "summary.txt"
    && contentState === "ready" && content.trim() && selected?.has_summary ? selected.name : null;
  useEffect(() => {
    setSavedSummary(null);
    if (!summaryName) return;
    let cancelled = false;
    void withinUiDeadline(readSessionFile(summaryName, "summary.json")).then((result) => {
      if (cancelled || receiptStorageEpoch !== storageEpoch() || !result?.value) return;
      const json = parseStructuredSummary(result.value);
      if (json) setSavedSummary({ name: summaryName, text: content, epoch: receiptStorageEpoch, json });
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [summaryName, content, receiptStorageEpoch, selected?.summary_json_revision, selected?.manifest_revision]);
  const structured = savedSummary?.name === summaryName && savedSummary.text === content
    && savedSummary.epoch === receiptStorageEpoch ? savedSummary.json : null;
  // Saved-meeting choices use bounded native manifest snapshots, never the
  // latest meeting's global eomJobs. Reconnect/relaunch must retain requests.
  useEffect(() => {
    if (!showSessions || !selected || captureLocked) return;
    let cancelled = false;
    let reading = false;
    const name = selected.name;
    let previous = selected;
    let metadataUnavailable = false;
    const index = Math.max(0, sessions?.findIndex((row) => row.name === name) ?? 0);
    const offset = Math.floor(index / SESSION_PAGE_LIMIT) * SESSION_PAGE_LIMIT;
    const update = async () => {
      if (reading || cancelled) return;
      reading = true;
      try {
        const epoch = storageEpoch();
        const result = await withinUiDeadline(listSessions(SESSION_PAGE_LIMIT, offset)).catch(() => null);
        if (cancelled || epoch !== storageEpoch()) return;
        const row = result?.value?.find((item) => item.name === name);
        if (!row) {
          metadataUnavailable = true;
          setReviewMetadataUnavailable(true);
        } else {
          // An unchanged revision after an outage still needs fresh readback.
          if (metadataUnavailable) setManualRefresh((version) => version + 1);
          metadataUnavailable = false;
          setReviewMetadataUnavailable(false);
          setReceiptSnapshot({ row, epoch });
          setSelected((current) => current?.name === name ? row : current);
          // Keep the list row current too, so going back never shows stale badges.
          setSessions((current) => current?.map((item) => item.name === name ? row : item) ?? current);
          // Recovery can replace an existing draft without changing has_summary.
          // Relaunched windows may also miss the terminal transcript event.
          const needsRead = viewKind === "summary.txt"
            ? row.has_summary && (!previous.has_summary || previous.summary_revision !== row.summary_revision)
            : row.has_transcript && (retryTranscript.current === name
              || !previous.has_transcript || previous.transcript_revision !== row.transcript_revision);
          if (needsRead && viewKind !== "review") {
            // A refused read stays retryable by the next serialized poll.
            const token = ++openToken.current;
            const contentResult = await withinUiDeadline(
              readSessionFile(name, viewKind)
            ).catch(() => null);
            if (cancelled || epoch !== storageEpoch() || token !== openToken.current) return;
            if (!contentResult || contentResult.value === null) {
              setContentState("unavailable");
              return;
            }
            if (viewKind === "transcript.txt") retryTranscript.current = null;
            setContent(contentResult.value);
            setContentState("ready");
          }
          previous = row;
        }
      } finally {
        reading = false;
      }
    };
    // Transcript reads on entry; summary and review need current revisions.
    if (viewKind === "summary.txt" || viewKind === "review") void update();
    const timer = window.setInterval(() => void update(), 5000);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [showSessions, selected?.name, viewKind, captureLocked, receiptStorageEpoch]);
  useEffect(() => {
    if (!purgeSucceeded) return;
    setSelected(null);
    setNameEdit(null);
    setViewedSessionId(null);
    void refresh();
  }, [purgeSucceeded, setViewedSessionId]);

  // A new query is a new list; keep the window from starting halfway down it.
  useEffect(() => setVisible(SESSION_PAGE_SIZE), [query, filter, age]);

  // Searching a truncated page would quietly answer "no meetings match that"
  // about meetings it never looked at. So the moment a filter is active and
  // the archive is not fully loaded, pull the rest first — bounded by the
  // Rust side's own 1000-row ceiling.
  const loadedCount = sessions?.length ?? 0;
  const filtering = query.trim() !== "" || filter !== "all" || age !== "any";
  const incompleteSearch = filtering && total !== null && loadedCount < total;
  useEffect(() => {
    if (!filtering || total === null) return;
    if (loadedCount >= total || loadedCount >= SESSION_LIMIT_MAX) return;
    void loadMore();
    // `loadedCount` in the deps makes this walk page by page until it has the
    // whole archive (or the ceiling), one request per render pass.
  }, [filtering, total, loadedCount, refreshSucceeded]);

  const openSession = async (s: SessionInfo, kind: ViewKind, keepCitation = false, source?: MeetingSummarySourceLine) => {
    const token = ++openToken.current;
    retryTranscript.current = null;
    setSummarySource(source ?? null);
    if (!keepCitation) {
      setPendingSessionFocus(null);
      setPendingTranscriptHighlight(null);
      setPendingTranscriptLineIds(null);
      setPendingReviewUtteranceId(null);
      setReviewFocus(null);
    }
    setSelected(s);
    setNameEdit((current) => current?.sessionName === s.name ? current : null);
    // This is the real historical-session visibility boundary used by live
    // websocket replay. Set it before the disk read so a recovered terminal
    // result can be requested immediately, while the authoritative transcript
    // file is still the source rendered by this panel.
    setViewedSessionId(s.name);
    setViewKind(kind);
    setContent("");
    setContentState(kind === "review" ? "idle" : "loading");
    if (kind === "summary.txt" && !s.has_summary) {
      setContentState("ready");
      return;
    }
    let result: { value: string | null } | null = null;
    try {
      result = kind === "review"
        ? { value: "" }
        : await withinUiDeadline(readSessionFile(s.name, kind));
    } catch {
      // Native file operations may reject as well as return null. Both mean
      // the requested artifact is unavailable; keep the detail view usable
      // and surface the same honest retry state instead of an unhandled task.
      result = null;
    }
    if (token !== openToken.current) return;
    if (!result || result.value === null) {
      if (kind === "transcript.txt") retryTranscript.current = s.name;
      setContentState("unavailable");
      return;
    }
    setContent(result.value);
    setContentState(kind === "review" ? "idle" : "ready");
  };

  // The authoritative result transaction updates transcript.txt before the
  // terminal replay row is queued. If that row arrives while this historical
  // transcript is already open, re-read the file without blanking the current
  // content; otherwise the store contains the recovered line but the pane the
  // user is looking at remains stale until they leave and reopen it.
  useEffect(() => {
    if (
      !showSessions
      || !selected
      || viewKind !== "transcript.txt"
      || !terminalDeliveryFingerprint
    ) {
      return;
    }
    const refreshKey = `${selected.name}:${terminalDeliveryFingerprint}`;
    if (lastTerminalRefresh.current === refreshKey) return;
    lastTerminalRefresh.current = refreshKey;
    const token = ++openToken.current;
    void (async () => {
      const result = await withinUiDeadline(
        readSessionFile(selected.name, "transcript.txt")
      ).catch(() => null);
      if (token !== openToken.current) return;
      if (!result || result.value === null) {
        retryTranscript.current = selected.name;
        setContentState((current) => current === "loading" ? "unavailable" : current);
        return;
      }
      retryTranscript.current = null;
      setContent(result.value);
      setContentState("ready");
    })();
  }, [
    language,
    selected,
    showSessions,
    terminalDeliveryFingerprint,
    viewKind,
  ]);

  const beginRename = (session: SessionInfo) => {
    setNameEdit({ sessionName: session.name, draft: sessionDisplayName(session.name) ?? "" });
  };

  const finishRename = () => {
    if (!nameEdit || nameEdit.sessionName !== selected?.name) return;
    if (!saveSessionDisplayName(nameEdit.sessionName, nameEdit.draft)) return;
    setNameEdit(null);
  };

  const matching = useMemo(
    () => filterSessions(sessions ?? [], { text: query, filter, age }),
    [sessions, query, filter, age]
  );
  const shown = matching.slice(0, visible);

  // F4 §7.4: the wrap-up's "Open transcript" slow-path button lands here --
  // jump straight to that session's transcript instead of the bare list.
  // Consumed once (cleared immediately) so a later manual visit to this
  // panel never re-triggers it.
  useEffect(() => {
    if (!showSessions || !sessions || !pendingSessionFocus || keepGapDraft) return;
    if (citationLookup.current === pendingSessionFocus) return;
    const requested = pendingSessionFocus;
    citationLookup.current = requested;
    let cancelled = false;
    const resolveCitation = async () => {
      let archive = [...sessions];
      let row = archive.find((candidate) => candidate.name === requested);
      if (!row) {
        // Use the exact complete enumeration used by AI. A citation may point
        // beyond the meeting browser's 1,000-row interactive window, and the
        // link must not use a smaller archive than the query that created it.
        const result = await withinUiDeadline(listAllSessions());
        if (result && result.value !== null) {
          archive = result.value;
          row = archive.find((candidate) => candidate.name === requested);
        }
      }
      if (cancelled || useAppStore.getState().pendingSessionFocus !== requested) return;
      if (archive.length !== sessions.length) setSessions(archive);
      const source = useAppStore.getState().pendingSummarySource ?? undefined;
      setPendingSessionFocus(null);
      const reviewedUtterance = pendingReviewUtteranceId;
      setPendingReviewUtteranceId(null);
      if (row) {
        setReviewFocus(reviewedUtterance);
        await openSession(row, reviewedUtterance ? "review" : "transcript.txt", true, source);
      } else {
        setPendingTranscriptHighlight(null);
        setPendingTranscriptLineIds(null);
      }
      citationLookup.current = null;
    };
    void resolveCitation();
    return () => {
      cancelled = true;
      if (citationLookup.current === requested) citationLookup.current = null;
    };
  }, [showSessions, sessions, pendingSessionFocus, setPendingSessionFocus, keepGapDraft,
      pendingReviewUtteranceId, setPendingReviewUtteranceId,
      setPendingTranscriptHighlight, setPendingTranscriptLineIds]);

  const summarySourceLine = useMemo(
    () => viewKind === "transcript.txt" && contentState === "ready" && summarySource
      ? findSummarySourceLine(content, summarySource)
      : null,
    [content, contentState, summarySource, viewKind],
  );

  useEffect(() => {
    if (contentState !== "ready"
        || (!pendingTranscriptHighlight && !pendingTranscriptLineIds?.length && summarySourceLine === null)) return;
    if (summarySourceLine !== null) citationMark.current?.focus({ preventScroll: true });
    citationMark.current?.scrollIntoView?.({ block: "center" });
  }, [contentState, pendingTranscriptHighlight, pendingTranscriptLineIds, summarySourceLine]);

  useEffect(() => {
    setTranscriptQuery("");
    setTranscriptOffset(0);
  }, [selected?.name, viewKind]);

  const missingSources = useMemo(() =>
    viewKind === "transcript.txt" && contentState === "ready"
      ? missingTranslationSources(content) : [],
  [viewKind, contentState, content]);

  const unavailableTranslations = missingSources.length;
  const [missingIndex, setMissingIndex] = useState<number | null>(null);
  useEffect(() => setMissingIndex(null), [content, selected?.name, viewKind]);
  const queryText = transcriptQuery.trim();
  const searchMatch = useMemo(() => {
    if (missingIndex !== null) return missingSources[missingIndex] ?? null;
    if (viewKind !== "transcript.txt" || contentState !== "ready" || !queryText) return null;
    const matcher = new RegExp(queryText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu");
    matcher.lastIndex = transcriptOffset;
    const match = matcher.exec(content);
    if (match) return match;
    matcher.lastIndex = 0;
    return matcher.exec(content);
  }, [viewKind, contentState, queryText, transcriptOffset, content, missingIndex, missingSources]);

  useEffect(() => {
    if (searchMatch) searchMark.current?.scrollIntoView?.({ block: "center" });
  }, [searchMatch]);

  const transcriptContent = () => {
    if (viewKind !== "transcript.txt") return content;
    if (searchMatch) {
      const end = searchMatch.index + searchMatch[0].length;
      return <>
        {content.slice(0, searchMatch.index)}
        <mark ref={searchMark} className="rounded bg-accent-warn/30 px-0.5 text-white">{searchMatch[0]}</mark>
        {content.slice(end)}
      </>;
    }
    if (summarySourceLine !== null || pendingTranscriptLineIds?.length) {
      const selected = new Set(summarySourceLine === null ? pendingTranscriptLineIds : [summarySourceLine]);
      let entry = 0;
      let previousWasSelectedEntry = false;
      let firstMarked = false;
      return content.split("\n").map((line, index, lines) => {
        const isEntry = savedTranscriptEntry.test(line);
        if (isEntry) {
          entry += 1;
          previousWasSelectedEntry = selected.has(entry);
        }
        const marked = (isEntry && previousWasSelectedEntry)
          || (!isEntry && previousWasSelectedEntry && line.trimStart().startsWith("->"));
        if (!isEntry && !line.trimStart().startsWith("->")) {
          previousWasSelectedEntry = false;
        }
        const suffix = index < lines.length - 1 ? "\n" : "";
        if (!marked) return <span key={index}>{line}{suffix}</span>;
        const ref = firstMarked ? undefined : citationMark;
        firstMarked = true;
        return <mark key={index} ref={ref} tabIndex={ref && summarySourceLine !== null ? -1 : undefined} className="rounded bg-accent-warn/30 px-0.5 text-white">
          {line}{suffix}
        </mark>;
      });
    }
    if (!pendingTranscriptHighlight) return content;
    const at = content.toLocaleLowerCase().indexOf(pendingTranscriptHighlight.toLocaleLowerCase());
    if (at < 0) return content;
    const end = at + pendingTranscriptHighlight.length;
    return <>
      {content.slice(0, at)}
      <mark ref={citationMark} className="rounded bg-accent-warn/30 px-0.5 text-white">
        {content.slice(at, end)}
      </mark>
      {content.slice(end)}
    </>;
  };

  const reveal = async (name: string) => {
    try {
      await openSessionDir(name);
    } catch {
      // Nothing to reveal.
    }
  };

  const { openDocument, openNotice } = useMeetingDocumentOpen(
    showSessions && !captureLocked ? selected?.name ?? null : null, language, "archive",
  );

  const commandWasAccepted = (outcome: SendOutcome | void): boolean =>
    outcome === "sent";

  const requestPurgePreview = (sessionId: string) => {
    if (!purgeAvailable) return;
    const prepared = prepareStorageCommand({
      type: "purge_session_preview",
      session_id: sessionId,
    }, () => {
      const current = useAppStore.getState();
      if (current.purge?.sessionId === sessionId && current.purge.phase === "previewing") {
        current.purgeRefused(t("Timed out — try again", "시간 초과 — 다시 시도"));
      }
    });
    if (!prepared) return;
    const outcome = sendCommand(prepared.message);
    // Destructive commands are never replayable. If the socket disappeared
    // between render and click, unwind the optimistic spinner immediately so
    // Delete remains retryable after reconnect.
    if (!commandWasAccepted(outcome)) {
      cancelStorageCommand(prepared.requestId);
      return;
    }
    purgePreviewRequested(sessionId);
  };

  const confirmPurge = (sessionId: string) => {
    if (!purgeAvailable) return;
    const current = useAppStore.getState().purge;
    if (
      !current || current.phase !== "confirm" || current.sessionId !== sessionId
      || !current.previewId
    ) return;
    const prepared = prepareStorageCommand({
      type: "purge_session",
      session_id: sessionId,
      preview_id: current.previewId,
    }, () => {
      const latest = useAppStore.getState();
      if (latest.purge?.sessionId === sessionId && latest.purge.phase === "deleting") {
        latest.purgeRefused(t("Delete timed out", "삭제 시간 초과"));
      }
    });
    if (!prepared) return;
    const outcome = sendCommand(prepared.message);
    // Keep the backend-authored inventory visible unless this exact delete
    // frame reached the socket. Never claim "Deleting…" for a dropped frame.
    if (commandWasAccepted(outcome)) purgeConfirmed();
    else cancelStorageCommand(prepared.requestId);
  };

  const createBlockedReason = !selected ? null
    : isRecording || capturePending
      ? t("Stop recording first", "먼저 녹음을 중지하세요")
      : connectionStatus !== "connected"
        ? t("Reconnect to create", "만들려면 다시 연결")
        : ["open_requires_terminal_authority", "open_requires_lane_admission_authority"].includes(selected.capture_recovery_status ?? "")
          ? t("Interrupted — recover audio first", "중단됨 — 먼저 음성을 복구하세요")
        : !selected.lifecycle_state
          ? t("Not saved yet", "아직 저장되지 않음")
        : !["complete", "complete_degraded"].includes(selected.lifecycle_state)
          ? t("Still saving — try again", "저장 중 — 잠시 후 다시 시도하세요")
          : !selected.has_transcript
            ? t("Transcript needed first", "대화록이 먼저 필요합니다")
            : summaryChoiceBlockedReason(selected.post_jobs?.summary, language);

  // Everything that is not a primary view or Delete lives in one "…" menu.
  const copyCurrent = async () => {
    if (!selected) return;
    await copyToClipboard(content);
  };
  const copyAvailable = contentState === "ready" && (
    (viewKind === "transcript.txt" && Boolean(content))
    || (viewKind === "summary.txt" && Boolean(content.trim()))
  );
  const moreItems: OverflowItem[] = !selected ? [] : [
    { key: "folder", label: t("Show in folder", "파일 위치 열기"), onSelect: () => void reveal(selected.name), e2e: "meeting-show-folder" },
    ...(copyAvailable ? [{
      key: "copy",
      label: viewKind === "summary.txt" ? t("Copy summary", "요약 복사") : t("Copy transcript", "대화록 복사"),
      onSelect: () => void copyCurrent(),
      e2e: "meeting-copy",
    }] : []),
    { key: "rename", label: t("Rename", "이름 바꾸기"), onSelect: () => beginRename(selected), e2e: "meeting-rename" },
    {
      key: "ask",
      label: t("Ask this meeting", "이 회의에 질문"),
      onSelect: () => {
        const state = useAppStore.getState();
        if (state.isRecording || state.capturePending) return;
        state.setChatScope({
          allMeetings: false, sessionIds: [selected.name], projectId: null,
          sourceIds: [], label: sessionTitle(selected, language),
        });
        openExclusivePanel("chat");
      },
      e2e: "meeting-ask",
    },
  ];

  // X-7: condition inside PanelTransition, so the exit animation actually
  // runs instead of the component unmounting out from under it.

  // Capture is a harder boundary than an ordinary panel close: do not leave
  // the exiting animation's still-focusable controls mounted for even one
  // transition frame after the Record action has begun.
  if (captureLocked) return null;

  return (
    <PanelTransition motion="rise">
      {showSessions && !captureLocked && (
        <div
          data-malbit-e2e-panel="meetings"
          data-malbit-e2e-refresh-completed={refreshCompleted}
          data-malbit-e2e-refresh-succeeded={refreshSucceeded}
          data-malbit-e2e-refresh-result={refreshResult}
          data-malbit-e2e-session-count={sessions?.length ?? -1}
      className="no-drag hud-scroll relative flex min-h-0 flex-col overflow-y-auto border-t border-white/10 bg-black px-5 py-3"
      style={{ maxHeight: selected ? "100%" : "60vh" }}
    >
      {/* Header */}
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-medium text-white/80">
          {selected ? (
            <button
              type="button"
              data-malbit-e2e="meeting-back"
              disabled={keepGapDraft}
              onClick={() => {
                setSelected(null);
                setNameEdit(null);
                setViewedSessionId(null);
                setPendingTranscriptHighlight(null);
                setPendingTranscriptLineIds(null);
              }}
              className="glass-button flex items-center gap-1 px-2 py-1 text-xs"
              aria-label={t("Back to meeting list", "회의 목록으로 돌아가기")}
            >
              {t("Meetings", "회의")}
            </button>
          ) : (
            <span>{t("Meetings", "회의")}</span>
          )}
        </div>
        {!selected && (
          /* The list refreshes itself (on open, on focus, after a change), so
             there is no visible Refresh button. This invisible trigger keeps
             the end-to-end hook alive for the packaged harness. */
          <button
            type="button"
            tabIndex={-1}
            aria-hidden="true"
            data-malbit-e2e="refresh-meetings"
            data-malbit-e2e-refresh-state={refreshing ? "loading" : "idle"}
            disabled={loading}
            onClick={() => { if (!refreshInFlight.current) void refresh(); }}
            className="sr-only"
          />
        )}
      </div>

      {/* Detail view */}
      {selected ? (
        <div className="flex min-h-0 flex-col">
          <div className="mb-1 flex flex-wrap items-center gap-1.5">
            {nameEdit?.sessionName === selected.name ? (
              <form className="flex min-w-56 items-center gap-1" onSubmit={(event) => { event.preventDefault(); finishRename(); }}>
                <input data-malbit-e2e="meeting-rename-input" autoFocus value={nameEdit.draft} onChange={(event) => setNameEdit({ ...nameEdit, draft: event.target.value })} placeholder={t("Meeting name", "회의 이름")} aria-label={t("Meeting name", "회의 이름")} className="min-w-0 flex-1 rounded bg-white/8 px-2 py-1 text-xs text-white/90 focus:outline-none focus:ring-1 focus:ring-white/30" />
                <button data-malbit-e2e="meeting-rename-save" type="submit" className="glass-button px-2 py-1 text-[11px]">{t("Save", "저장")}</button>
                <button type="button" onClick={() => setNameEdit(null)} className="px-2 py-1 text-[11px] text-white/65">{t("Cancel", "취소")}</button>
              </form>
            ) : (
              <span data-malbit-e2e="meeting-title" className="min-w-0 break-words text-xs font-medium text-white/85">
                {sessionTitle(selected, language)}
              </span>
            )}
            <button
              type="button"
              data-malbit-e2e="meeting-delete"
              onClick={() => requestPurgePreview(selected.name)}
              disabled={!purgeAvailable
                || (purge !== null && purge.sessionId === selected.name)}
              title={!purgeAvailable
                ? t("Reconnect to delete", "삭제하려면 다시 연결")
                : undefined}
              className="glass-button ml-auto flex items-center gap-1 px-2 py-0.5 text-[11px] text-accent-alert/80 hover:text-accent-alert disabled:opacity-40"
            >
              {t("Delete", "삭제")}
            </button>
            <OverflowMenu
              label={t("More meeting actions", "회의 작업 더 보기")}
              placement="down"
              items={moreItems}
            />
          </div>
          {/* Size and what was saved live here, not on every list row. */}
          <p className="mb-2 break-words text-[11px] text-white/45">
            {[formatBytes(selected.size_bytes), ...sessionBadges(selected, language)].join(" · ")}
          </p>
          <nav aria-label={t("Meeting views", "회의 보기")} className="mb-2 flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-malbit-e2e="meeting-summary"
              disabled={keepGapDraft}
              onClick={() => void openSession(selected, "summary.txt")}
              className="glass-button px-2 py-0.5 text-[11px] aria-pressed:bg-white/15"
              aria-pressed={viewKind === "summary.txt"}
            >
              {t("Summary", "요약")}
            </button>
            <button
              type="button"
              data-malbit-e2e="meeting-transcript"
              disabled={keepGapDraft}
              onClick={() => {
                if (viewKind !== "review") void openSession(selected, selected.has_transcript ? "transcript.txt" : "review");
              }}
              className="glass-button px-2 py-0.5 text-[11px] aria-pressed:bg-white/15"
              aria-pressed={viewKind !== "summary.txt"}
            >
              {t("Transcript", "대화록")}
            </button>
            {selected.has_minutes && (
              <button
                type="button"
                data-malbit-e2e="meeting-minutes-visible"
                onClick={() => void openDocument("minutes.docx")}
                className="glass-button flex items-center gap-1 px-2 py-0.5 text-[11px]"
              >
                {t("Meeting minutes", "회의록")}
              </button>
            )}
            {selected.has_open_items && (
              <button
                type="button"
                onClick={() => void openDocument("open_items.xlsx")}
                className="glass-button flex items-center gap-1 px-2 py-0.5 text-[11px]"
              >
                {t("Action items", "할 일")}
              </button>
            )}
          </nav>
          {openNotice && (
            <p role={openNotice.role} className="mb-2 text-xs text-white/75">{openNotice.text}</p>
          )}
          {selected.post_jobs?.minutes === "complete" && !selected.has_minutes
            && openNotice?.file !== "minutes.docx" && (
            <p role="status" className="mb-2 text-xs text-white/65">
              {t("Meeting minutes are unavailable to open for this meeting.", "이 회의의 회의록을 열 수 없습니다.")}
            </p>
          )}
          {purge !== null && purge.sessionId === selected.name && (
            <PurgeDialog
              onConfirm={() => confirmPurge(selected.name)}
              onDismiss={purgeDismissed}
              canDelete={purgeAvailable}
              language={language}
            />
          )}
          <OptionalDeliverables
            key={selected.name}
            sessionId={selected.name}
            requests={selected.post_job_requests}
            requestsEpoch={receiptSnapshot?.row === selected ? receiptSnapshot.epoch : null}
            jobs={Object.entries(selected.post_jobs ?? {}).map(([kind, status]) => ({ kind, status, detail: null, blockedReason: null, artifact: null } as EomJobCard))}
            blockedReason={createBlockedReason}
            summarySession={selected}
            summaryBlocked={isRecording || capturePending || connectionStatus !== "connected"}
            openable={{ minutes: selected.has_minutes, open_items: selected.has_open_items }}
            onOpen={(kind) => void openDocument(kind === "minutes" ? "minutes.docx" : "open_items.xlsx")}
            sendCommand={sendCommand}
          />
          {unavailableTranslations > 0 && (
            <div className="mb-2 flex items-center gap-2 text-[11px]">
              <p role="status" data-malbit-e2e="transcript-translation-warning" className="text-accent-alert/90">
                {t(
                  `${unavailableTranslations} saved ${unavailableTranslations === 1 ? "turn has" : "turns have"} no translation. An ellipsis marks each one.`,
                  `번역이 없는 저장 발언 ${unavailableTranslations}개가 있습니다. 각 발언 아래에 줄임표가 표시됩니다.`,
                )}
              </p>
              <button type="button" className="glass-button shrink-0 px-2 py-1" onClick={() => {
                setTranscriptQuery("");
                setMissingIndex((index) => ((index ?? -1) + 1) % unavailableTranslations);
              }}>
                {t("Next missing translation", "다음 미번역 발언")}
              </button>
            </div>
          )}
          {selected.transcript_needs_review && (
            <p data-malbit-e2e="transcript-review-warning" className="mb-2 text-[11px] text-accent-alert/90">
              {selected.has_audio
                ? t("Transcript incomplete. Audio saved.", "대화록이 완전하지 않습니다. 녹음은 저장되었습니다.")
                : t("Transcript incomplete.", "대화록이 완전하지 않습니다.")}
              {selected.has_audio && speechRangeUnavailable && (
                <span role="status" className="block">
                  {t("Saved audio gaps are unavailable. Retrying…", "저장된 음성 구간을 불러올 수 없습니다. 다시 시도 중…")}
                </span>
              )}
              {selected.has_audio && reviewMetadataUnavailable && (
                <span role="status" className="block">
                  {t("Saved review status is unavailable. Retrying…", "저장된 검토 상태를 불러올 수 없습니다. 다시 시도 중…")}
                </span>
              )}
              {selected.has_audio && unsavedGaps.length > 0 && (
                <span className="flex items-center gap-2">
                  <span>{t(
                    `${unsavedGaps.length} ${unsavedGaps.length === 1 ? "gap" : "gaps"} awaiting review.`,
                    `검토할 음성 구간이 ${unsavedGaps.length}개 있습니다.`,
                  )}</span>
                  <button type="button" className="underline disabled:opacity-40"
                    disabled={keepGapDraft || speechPlaying !== null}
                    onClick={() => {
                      const current = unsavedGaps.findIndex((range) => range.key === manualEditor?.rangeKey);
                      const range = unsavedGaps[(current + 1) % unsavedGaps.length];
                      if (!range.manual) return;
                      setShowSavedGaps(false);
                      setGapPage(Math.floor(allGaps.indexOf(range) / GAP_PAGE_SIZE));
                      editGap(range);
                    }}>
                    {t("Next unreviewed gap", "다음 미검토 구간")}
                  </button>
                </span>
              )}
              {selected.has_audio && humanReviewComplete && (
                <span role="status" className="block">
                  {t(
                    `Human review complete for ${allGaps.length} audio ${allGaps.length === 1 ? "gap" : "gaps"}. Original transcript and documents remain unchanged.`,
                    `음성 구간 ${allGaps.length}개의 사용자 검토를 완료했습니다. 원본 대화록과 문서는 변경되지 않았습니다.`,
                  )}
                </span>
              )}
              {selected.has_audio && !speechRangeUnavailable && followUpGaps.length > 0 && (
                <span className="flex items-center gap-2">
                  <span role="status">{t(
                    `${followUpGaps.length} reviewed ${followUpGaps.length === 1 ? "gap still needs" : "gaps still need"} follow-up: unintelligible speech.`,
                    `검토한 구간 ${followUpGaps.length}개에 알아들을 수 없는 말이 있어 추가 확인이 필요합니다.`,
                  )}</span>
                  <button type="button" className="underline disabled:opacity-40"
                    disabled={keepGapDraft || speechPlaying !== null}
                    onClick={() => {
                      const current = followUpGaps.findIndex((range) => range.key === manualEditor?.rangeKey);
                      const range = followUpGaps[(current + 1) % followUpGaps.length];
                      setShowSavedGaps(false);
                      setGapPage(Math.floor(allGaps.indexOf(range) / GAP_PAGE_SIZE));
                      editGap(range);
                    }}>
                    {t("Next gap needing follow-up", "추가 확인이 필요한 다음 구간")}
                  </button>
                </span>
              )}
              {(savedGaps.length > 0 || showSavedGaps) && (
                <button
                  type="button"
                  aria-pressed={showSavedGaps}
                  disabled={keepGapDraft || speechPlaying !== null}
                  className="ml-2 underline underline-offset-2 aria-pressed:font-semibold disabled:opacity-40"
                  onClick={() => {
                    changeGapPage(0);
                    setShowSavedGaps((savedOnly) => !savedOnly);
                  }}
                >
                  {t(`Saved reviews (${savedGaps.length})`, `저장된 검토 (${savedGaps.length})`)}
                </button>
              )}
              {showSavedGaps && gapCount === 0 && (
                <span className="block">{t("No saved reviews.", "저장된 검토가 없습니다.")}</span>
              )}
              {lastGapPage > 0 && (
                <span className="flex items-center gap-2">
                  <button type="button" className="underline disabled:opacity-40"
                    disabled={page === 0 || keepGapDraft}
                    onClick={() => changeGapPage(page - 1)}>
                    {t("Previous gaps", "이전 구간")}
                  </button>
                  <span aria-live="polite">
                    {firstGap + 1}–{Math.min(firstGap + GAP_PAGE_SIZE, gapCount)} / {gapCount}
                  </span>
                  <button type="button" className="underline disabled:opacity-40"
                    disabled={page === lastGapPage || keepGapDraft}
                    onClick={() => changeGapPage(page + 1)}>
                    {t("Next gaps", "다음 구간")}
                  </button>
                </span>
              )}
              {visibleSpeechRanges && gapCount > 0 && (
                <span key={`${showSavedGaps}:${page}`} className="block max-h-24 overflow-y-auto">
                  {!showSavedGaps && visibleSpeechRanges.liveCount > 0 && visibleSpeechRanges.liveCount < allGaps.length && (
                    <span className="block">
                      {t(`Live caption gaps first (${visibleSpeechRanges.liveCount} of ${visibleSpeechRanges.uncertain.length})`,
                        `실시간 자막 누락 먼저 표시 (전체 ${visibleSpeechRanges.uncertain.length}개 중 ${visibleSpeechRanges.liveCount}개)`)}
                    </span>
                  )}
                  {visibleGaps.slice(firstGap, firstGap + GAP_PAGE_SIZE).map((range) => (
                    <span key={range.key} className="block">
                      {t(`Uncertain speech ${range.label}`, `불확실한 음성 ${range.label}`)}
                      {range.channel && <span className="ml-2 text-white/60">{speechLane(range.channel)}</span>}
                      {speechListenAction(range.playbackPath)}
                      {speechListenAction(range.contextPlaybackPath ?? null, true)}
                      {range.manual && selected.has_audio && (
                        <>
                          <button
                            type="button"
                            disabled={keepGapDraft}
                            className="ml-2 underline underline-offset-2 disabled:opacity-40"
                            onClick={() => editGap(range)}
                          >
                            {range.manual.review ? t("Edit review", "검토 수정")
                              : range.manual.text ? t("Edit manual transcription", "수동 기록 편집")
                              : t("Review gap", "누락 구간 검토")}
                          </button>
                          {range.manual.review && (
                            <span className="block text-white/75">{reviewLabel(range.manual.review)}</span>
                          )}
                          {range.manual.text && (
                            <span className="block whitespace-pre-wrap break-words text-white/75">
                              {t("Manual transcription", "수동 기록")} · <span>{range.manual.text}</span>
                            </span>
                          )}
                        </>
                      )}
                    </span>
                  ))}
                </span>
              )}
            </p>
          )}
          {manualEditor && reviewSession && selected.has_audio && (
            <div className="mb-2 rounded-md border border-white/12 p-2 text-[11px]">
              <label className="mb-1 block text-white/75">
                {t("What did you hear?", "무엇이 들렸나요?")}
                <select
                  className="ml-2 rounded bg-black/30 disabled:opacity-60"
                  value={manualEditor.review ?? ""}
                  disabled={manualEditor.pending || manualEditor.text.length > 0}
                  onChange={(event) => {
                    const value = event.target.value;
                    setManualEditor({ ...manualEditor, failed: false,
                      review: value === "no_speech" || value === "unintelligible" ? value : undefined });
                  }}
                >
                  <option value="">{t("Speech I can transcribe", "기록할 수 있는 말")}</option>
                  <option value="no_speech">{reviewLabel("no_speech")}</option>
                  <option value="unintelligible">{reviewLabel("unintelligible")}</option>
                </select>
              </label>
              <label className="block text-white/75">
                {!manualEditor.review && t("Manual transcription", "수동 기록")}
                <span className="ml-2 text-white/50">{manualEditor.label}</span>
                <span className="ml-2 text-white/50">{speechLane(manualEditor.channel)}</span>
                {!manualEditor.review && <textarea
                  autoFocus
                  aria-label={t("Manual transcription", "수동 기록")}
                  rows={3}
                  maxLength={MANUAL_TRANSCRIPTION_BYTE_LIMIT}
                  value={manualEditor.text}
                  disabled={manualEditor.pending}
                  onChange={(event) => setManualEditor({
                    ...manualEditor, text: event.target.value, failed: false,
                  })}
                  className="mt-1 block w-full resize-y rounded border border-white/15 bg-black/30 px-2 py-1.5 text-white/90"
                />}
              </label>
              <p className="mt-1 text-white/60">
                {t("Saved with this audio gap, separately from the transcript and summary.", "대화록 및 요약과 별도로 이 음성 구간에 저장됩니다.")}
              </p>
              {keepGapDraft && (
                <p role="status" className="mt-1 text-white/75">
                  {manualEditor.review
                    ? t("Finish or cancel this review before switching views.", "화면을 전환하려면 검토를 완료하거나 취소하세요.")
                    : manualEditor.pending
                    ? t("Wait for the transcription to finish saving.", "기록이 저장될 때까지 기다려 주세요.")
                    : t("Save or cancel this transcription before switching views.", "화면을 전환하려면 기록을 저장하거나 취소하세요.")}
                </p>
              )}
              {manualTooLong && <p role="status">{t("This transcription is too long.", "기록이 너무 깁니다.")}</p>}
              {manualEditor.failed && <p role="status">{manualEditor.review
                ? t("Couldn’t save this review.", "검토를 저장할 수 없습니다.")
                : t("Couldn’t save this transcription.", "기록을 저장할 수 없습니다.")}</p>}
              <button
                type="button"
                disabled={!editingRange || manualEditor.pending || (!manualText && !manualEditor.review) || manualTooLong}
                className="glass-button mt-2 px-2 py-1 disabled:opacity-40"
                onClick={() => void saveManualTranscription()}
              >
                {manualEditor.pending ? t("Saving…", "저장 중…")
                  : manualEditor.review ? t("Save review", "검토 저장") : t("Save transcription", "기록 저장")}
              </button>
              <button
                type="button"
                disabled={manualEditor.pending}
                onClick={() => setManualEditor(null)}
                className="ml-2 px-2 py-1 text-white/65 disabled:opacity-40"
              >
                {t("Cancel", "취소")}
              </button>
            </div>
          )}
          {!!visibleSpeechRanges?.unsupported.length && (
            <details className="mb-2 text-[11px] text-white/65">
              <summary className="cursor-pointer select-none text-white/60">
                {t("Speech Malbit did not translate", "번역하지 않은 음성")}
              </summary>
              <ul className="mt-1">
                {visibleSpeechRanges.unsupported.map((range) => (
                  <li key={range.key}>
                    {t(`Untranslated speech ${range.label}`, `번역되지 않은 음성 ${range.label}`)}
                    {range.channel && <span className="ml-2 text-white/60">{speechLane(range.channel)}</span>}
                    {speechListenAction(range.playbackPath)}
                  </li>
                ))}
              </ul>
            </details>
          )}
          {viewKind === "transcript.txt" && (
            <button type="button" data-malbit-e2e="meeting-review"
              disabled={keepGapDraft}
              className="glass-button mb-2 self-start px-2 py-0.5 text-[11px]"
              onClick={() => void openSession(selected, "review")}>
              {t("Audio & corrections", "오디오 및 수정")}
            </button>
          )}
          {viewKind === "review" && selected.has_transcript && (
            <button type="button" className="glass-button mb-2 self-start px-2 py-0.5 text-[11px]"
              onClick={() => void openSession(selected, "transcript.txt")}>
              {t("Read transcript", "대화록 읽기")}
            </button>
          )}
          {viewKind === "transcript.txt" && contentState === "ready" && content && (
            <div className="mb-2 flex items-center gap-2 text-[11px]">
              <input
                type="search"
                aria-label={t("Find in transcript", "대화록에서 찾기")}
                placeholder={t("Find in transcript", "대화록에서 찾기")}
                className="min-w-0 flex-1 rounded-md border border-white/10 bg-black/20 px-2 py-1 text-white"
                value={transcriptQuery}
                onChange={(event) => {
                  setMissingIndex(null);
                  setTranscriptQuery(event.target.value);
                  setTranscriptOffset(0);
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && searchMatch) {
                    event.preventDefault();
                    setTranscriptOffset(searchMatch.index + searchMatch[0].length);
                  }
                  if (event.key === "Escape" && transcriptQuery) {
                    event.stopPropagation();
                    setTranscriptQuery("");
                    setTranscriptOffset(0);
                  }
                }}
              />
              {queryText && (searchMatch ? (
                <button type="button" className="glass-button px-2 py-1"
                  onClick={() => setTranscriptOffset(searchMatch.index + searchMatch[0].length)}>
                  {t("Next match", "다음 검색 결과")}
                </button>
              ) : <span role="status" className="text-white/60">{t("No matches", "검색 결과 없음")}</span>)}
            </div>
          )}
          {summarySource && summarySourceLine !== null && (
            <button type="button" className="glass-button self-start px-2 py-1 text-[11px]"
              onClick={() => void openSession(selected, "review", false, summarySource)}>
              {t("Review source line", "근거 문장 검토")}
            </button>
          )}
          {viewKind === "transcript.txt" && contentState === "ready" && summarySource && summarySourceLine === null && (
            <p role="status" className="text-[11px] text-white/70">
              {t("Source not found", "출처를 찾을 수 없음")}
            </p>
          )}
          <div data-may-scroll className="hud-scroll min-h-[4rem] overflow-y-auto">
            {viewKind === "review" ? (
              <SessionReview
                key={selected.name}
                sessionName={selected.name}
                reviewRevision={JSON.stringify([selected.manifest_revision, selected.transcript_revision])}
                allowSavedRangeAudio={selected.has_audio
                  && (selected.lifecycle_state === "complete" || selected.lifecycle_state === "complete_degraded")}
                focusUtteranceId={reviewFocus}
                focusSource={summarySource}
                sendCommand={sendCommand}
                language={language}
              />
            ) : structured ? (
              <div data-malbit-e2e="meeting-content" data-malbit-e2e-kind={viewKind} data-malbit-e2e-state={contentState}>
                <StructuredSummary key={selected.name} json={structured} language={language}
                  onOpenSource={(line) => void openSession(selected, "transcript.txt", false, line)} />
              </div>
            ) : (
              <pre
                data-malbit-e2e="meeting-content"
                data-malbit-e2e-kind={viewKind}
                data-malbit-e2e-state={contentState}
                className="whitespace-pre-wrap break-words rounded-md bg-black/20 p-2.5 text-[11px] leading-relaxed text-white/85"
              >
                {contentState === "loading"
                  ? t("Loading…", "불러오는 중…")
                  : contentState === "unavailable"
                    ? t("File unavailable", "파일을 사용할 수 없음")
                  : (content ? (viewKind === "summary.txt" ? plainSummaryText(content) : transcriptContent()) : (viewKind === "summary.txt"
                      ? t("No summary", "요약 없음")
                      : t("No transcript", "대화록 없음")))}
              </pre>
            )}
          </div>
        </div>
      ) : loading && sessions === null ? (
        <p role="status" className="py-3 text-xs text-white/50">{t("Loading meetings…", "회의 불러오는 중…")}</p>
      ) : unavailable ? (
        <p className="py-3 text-xs text-white/50">{t("Meetings unavailable", "회의를 불러올 수 없음")}</p>
      ) : sessions && sessions.length === 0 ? (
        <p className="py-3 text-xs text-white/50">{t("No meetings yet.", "아직 회의가 없습니다.")}</p>
      ) : (
        <>
          {/* 2026-08-08: the ONE storage sentence, and only when the disk is
              genuinely tight and the user is standing in the panel where they
              can act on it. "unknown" means the volume could not be measured
              and renders nothing — a persistent storage readout would be
              exactly the kind of internal-state exposition the minimalism
              pass exists to remove. */}
          {(pressure === "low" || pressure === "critical") && (
            <p
              role="status"
              className={`mb-2 text-[11px] leading-snug ${
                pressure === "critical" ? "text-accent-alert/85" : "text-accent-warn/80"
              }`}
            >
              {pressure === "critical"
                ? t("Almost out of space", "저장 공간이 거의 없음")
                : t("Low on space", "저장 공간 부족")}
            </p>
          )}

          {/* F-21: search + two filters, mounted only once there are enough
              meetings for finding one to be a problem. Below that threshold
              the list IS the interface and three extra controls would be
              noise. The threshold reads the TRUE total, not the loaded page. */}
          {(total ?? sessions?.length ?? 0) > 8 && (
            <div className="mb-2 flex flex-wrap items-center gap-1.5">
              <div className="flex min-w-[8rem] flex-1 items-center rounded-md border border-white/8 bg-white/[0.03] px-2 py-1">
                <input
                  data-malbit-e2e="meeting-search"
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") {
                      e.stopPropagation();
                      setQuery("");
                    }
                  }}
                  placeholder={t("Find a meeting…", "회의 찾기…")}
                  aria-label={t("Find a meeting", "회의 찾기")}
                  spellCheck={false}
                  // Placeholder held to the same 9-11px contrast floor as
                  // informative micro-text (audit UI-03) rather than
                  // allowlisted — the allowlist is keyed by line number and
                  // goes stale the moment anything above it moves.
                  className="min-w-0 flex-1 bg-transparent text-[11px] text-white/80 placeholder:text-white/40 focus:outline-none"
                />
              </div>
            </div>
          )}

          {matching.length === 0 ? (
            <p role="status" className="py-3 text-xs text-white/50">
              {incompleteSearch
                ? loading
                  ? t("Searching meetings…", "회의 검색 중…")
                  : t("No matches", "검색 결과 없음")
                : t("No meetings match that.", "일치하는 회의가 없습니다.")}
            </p>
          ) : (
            <ul data-may-scroll className="hud-scroll flex min-h-[6rem] flex-col gap-1 overflow-y-auto">
              {shown.map((s) => (
                <li key={s.name}>
                  <button
                    type="button"
                    data-malbit-e2e-session={s.name}
                    onClick={() =>
                      void openSession(s, s.has_transcript ? "transcript.txt" : "summary.txt")
                    }
                    // Size and what was saved appear on hover and in the detail view.
                    title={[formatBytes(s.size_bytes), ...sessionBadges(s, language)].join(" · ")}
                    className="no-drag w-full rounded-md px-2 py-1.5 text-left transition-colors hover:bg-white/8"
                  >
                    <div className="break-words text-xs font-medium text-white/85">
                      {sessionTitle(s, language)}
                    </div>
                    <div className="break-words text-[11px] text-white/65">{sessionMetadata(s, language)}</div>
                    {s.preview && (
                      <div className="break-words text-[11px] text-white/55">{s.preview}</div>
                    )}
                  </button>
                </li>
              ))}
            </ul>
          )}

          {/* One button, two jobs: widen the rendered window, and — when the
              window has caught up with what the bounded backend call returned
              — fetch the next page. The user never has to know which. */}
          {(matching.length > shown.length
            || (total !== null && loadedCount < Math.min(total, SESSION_LIMIT_MAX))) && (
            <button
              type="button"
              disabled={loading}
              onClick={() => {
                if (matching.length > shown.length) setVisible((n) => n + SESSION_PAGE_SIZE);
                else void loadMore();
              }}
              className="glass-button mt-2 w-full px-2 py-1 text-[11px] disabled:opacity-40"
            >
              {loading && !refreshing ? t("Loading…", "불러오는 중…") : t("Show older meetings", "이전 회의 보기")}
            </button>
          )}
        </>
      )}
    </div>
      )}
    </PanelTransition>
  );
}
