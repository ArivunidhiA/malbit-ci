import { useEffect, useMemo, useRef, useState } from "react";
import { PanelTransition } from "./PanelTransition";
import { Copy, Loader2, ScrollText, XCircle, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import { useDialog } from "../hooks/useDialog";
import type { EomJobCard, PostJobKind } from "../stores/slices/eomSlice";
import type { MeetingSummaryJson, MeetingSummarySourceLine, UiLanguage } from "../types";
import { parseSessionName } from "../lib/sessions";
import { readSessionFile, listSessions } from "../lib/services";
import { copyToClipboard } from "../lib/clipboard";
import { uiLocale, uiText } from "../lib/uiLanguage";
import { StructuredSummary, parseStructuredSummary, plainSummaryText, summaryCoverageNotice } from "./StructuredSummary";
import { RollingSummaryList, hasRollingPoints } from "./RollingSummaryList";
import type { SendOutcome } from "../lib/commandOutbox";
import { nextActionRequestId } from "../lib/actionRequestId";
import { OptionalDeliverables } from "./OptionalDeliverables";
import { storageEpoch } from "../lib/storageEpoch";
import { summaryChoiceBlockedReason } from "../lib/summaryChoice";
import { savedTranscriptEntry } from "../lib/transcript";

// END_OF_MEETING_UX §4.4 — the post-Stop takeover. Visual recipe and copy
// are normative (§3.1/3.2/4.5/4.6); internal naming is not. Takes
// `sendCommand` as a prop (like NotesPanel/SettingsPanel) rather than
// reaching into a WS transport singleton — the only WS message this overlay
// ever sends is `post_job_retry` (§8.1), on the failed-row Retry button.

interface WrapUpOverlayProps {
  sendCommand: (data: Record<string, unknown>) => SendOutcome | void;
  reminderRef?: (element: HTMLDivElement | null) => void;
}


const POLL_INTERVAL_MS = 5000;
const SUMMARY_READ_RETRY_MS = 500;

/** §4.5 priority order, minus "finalize" (rendered as the Transcript
 * synthetic row) and "notes_export" (folded into the Notes synthetic row's
 * "· exported to Documents" suffix, never its own row). */
const GENERIC_JOB_ORDER: readonly PostJobKind[] = [
  "diarization", "summary", "minutes", "open_items", "meeting_memory",
];

/** Internal bookkeeping a meeting user can neither act on nor needs to see. */
const HIDDEN_KINDS: readonly PostJobKind[] = ["meeting_memory"];

/** Rendered as the two document buttons under the summary, never as rows. */
const DOCUMENT_KINDS: readonly PostJobKind[] = ["minutes", "open_items"];

const CARD_LABEL: Record<PostJobKind, string> = {
  finalize: "Transcript",
  notes_export: "Notes",
  diarization: "Speakers",
  summary: "Summary",
  minutes: "Meeting minutes",
  open_items: "Action items",
  // MALBIT_ARCHIVE_REGEN (20 Aug 2026, item 216): not in GENERIC_JOB_ORDER
  // below, so this card never actually renders yet -- present only to keep
  // PostJobKind's Record types exhaustive now that the kind exists on the
  // wire. Give it a real row here if/when the archive job gets a seal-time
  // trigger and a reason to be user-visible.
  archive: "Archive",
  // MALBIT_VAD_RECOVERY (20 Aug 2026, item 42, plan 16 WP-VM4): same
  // reasoning as "archive" immediately above -- not in GENERIC_JOB_ORDER, so
  // this card never renders yet, present only to keep PostJobKind's Record
  // types exhaustive.
  vad_recovery: "Recovered audio",
  meeting_memory: "Meeting memory",
};

function cardLabel(kind: PostJobKind, language: UiLanguage): string {
  if (language !== "ko") return CARD_LABEL[kind];
  return {
    finalize: "대화록", notes_export: "메모", diarization: "발표자",
    summary: "요약", minutes: "회의록", open_items: "할 일",
    archive: "보관", vad_recovery: "복구된 오디오",
    meeting_memory: "회의 기억 데이터",
  }[kind];
}

function JobRow({
  job, sessionId, sendCommand,
}: {
  job: EomJobCard;
  sessionId: string;
  sendCommand: WrapUpOverlayProps["sendCommand"];
}) {
  const retryReplies = useAppStore((s) => s.postJobRetryReplies);
  const language = useAppStore((s) => s.settings.uiLanguage);
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const retryInFlight = useRef<string | null>(null);
  const [retryPending, setRetryPending] = useState<string | null>(null);
  const [retryError, setRetryError] = useState<string | null>(null);

  useEffect(() => {
    if (!retryPending) return;
    const reply = retryReplies.find((item) => (
      item.requestId === retryPending
      && item.sessionId === sessionId
      && item.kind === job.kind
    ));
    if (!reply || retryInFlight.current !== retryPending) return;
    retryInFlight.current = null;
    setRetryPending(null);
    if (!reply.ok) {
      setRetryError(reply.error ?? uiText(
        language,
        "Retry was refused — try again",
        "다시 시도가 거부되었습니다. 다시 시도하세요",
      ));
    }
  }, [job.kind, language, retryPending, retryReplies, sessionId]);

  useEffect(() => {
    if (!retryPending) return;
    const requestId = retryPending;
    const timer = window.setTimeout(() => {
      if (retryInFlight.current !== requestId) return;
      retryInFlight.current = null;
      setRetryPending(null);
      setRetryError(uiText(
        language,
        "Retry could not be confirmed — try again",
        "다시 시도를 확인하지 못했습니다. 다시 시도하세요",
      ));
    }, 10_000);
    return () => window.clearTimeout(timer);
  }, [language, retryPending]);
  // §4.5: diarization success is silent plumbing — only its failure is
  // worth a row. Minutes and action items are the two document buttons below
  // the summary, not rows.
  if (job.kind === "diarization" && job.status === "complete") return null;

  // 2026-08-08 (owner report): queue state is backend business — a user
  // cannot act on it. 2026-12-13 (owner report): the same goes for "waiting to
  // retry automatically". What survives is a finished artifact or a failure
  // they can retry; work in progress shows as a loading state elsewhere (the
  // summary skeleton, the document buttons' spinners), never as a row.
  if (job.status !== "failed") return null;

  const label = cardLabel(job.kind, language);
  const icon = <XCircle size={14} className="shrink-0 text-accent-alert" />;
  const text = (
    <span className="text-accent-alert/90">
      {job.kind === "summary" && job.detail?.includes("transcript is empty")
        ? t("No transcript to summarize.", "요약할 대화록이 없습니다.")
        : language === "ko" ? `${label} 실패` : `${label} failed`}
    </span>
  );
  const right: React.ReactNode = (
      <div className="shrink-0">
        <button
          type="button"
          onClick={() => {
            if (retryInFlight.current !== null) return;
            const requestId = nextActionRequestId("post-job-retry");
            retryInFlight.current = requestId;
            let outcome: SendOutcome | void;
            try {
              outcome = sendCommand({
                type: "post_job_retry",
                request_id: requestId,
                session_id: sessionId,
                kind: job.kind,
              });
            } catch {
              outcome = undefined;
            }
            if (outcome !== "sent") {
              retryInFlight.current = null;
              setRetryError(t("Retry was not sent — try again", "다시 시도가 전송되지 않았습니다. 다시 시도하세요"));
              return;
            }
            setRetryError(null);
            setRetryPending(requestId);
          }}
          disabled={retryPending !== null}
          className="glass-button px-2 py-0.5 text-[11px] disabled:opacity-50"
        >
          {retryPending ? t("Retrying…", "다시 시도 중…") : t("Retry", "다시 시도")}
        </button>
        {retryError && (
          <p role="alert" className="mt-1 max-w-40 text-[10px] text-accent-alert">
            {retryError}
          </p>
        )}
      </div>
    );

  return (
    <div data-status={job.kind} data-state="failed"
      className="flex items-center gap-1.5 text-xs leading-snug">
      {icon}
      <div className="min-w-0">{text}</div>
      {right}
    </div>
  );
}

/** Screen-reader-only: the icon is the visible status, so it still needs a word. */
function stateWord(language: UiLanguage, state: "failed"): string {
  return language === "ko" ? "실패" : "failed";
}

/** Only a failed seal is shown here; a healthy transcript is the Transcript button. */
function TranscriptFailedRow() {
  const language = useAppStore((s) => s.settings.uiLanguage);
  return (
    <div data-status="transcript" data-state="failed" className="flex items-center gap-1.5 text-xs leading-snug">
      <XCircle size={14} className="shrink-0 text-accent-alert" />
      <span className="text-accent-alert/90">{language === "ko" ? "대화록" : "Transcript"}</span>
      <span className="sr-only">{stateWord(language, "failed")}</span>
    </div>
  );
}

function SummarySkeleton() {
  return (
    <div className="space-y-2">
      <div className="h-3 w-[90%] animate-pulse rounded bg-white/5" />
      <div className="h-3 w-[75%] animate-pulse rounded bg-white/5" />
      <div className="h-3 w-[85%] animate-pulse rounded bg-white/5" />
    </div>
  );
}

const SLOW_PATH_MS = 3 * 60 * 1000;

const highlightCue = /\b(?:do not ship|use revision|has not passed|not (?:yet |been )?confirmed|not yet been confirmed|\d+(?:\.\d+)?\s*(?:nm|kpa|mm|cm))\b/i;

function bilingualPreview(transcript: string) {
  const lines = transcript.split("\n");
  const recent: MeetingSummarySourceLine[] = [];
  const highlights: MeetingSummarySourceLine[] = [];
  let lineId = 0;
  for (const [index, line] of lines.entries()) {
    const match = savedTranscriptEntry.exec(line);
    if (!match) continue;
    const id = lineId++;
    const original = match[1].trim();
    const translation = lines[index + 1]?.match(/^\s*->\s*(.*)$/)?.[1]?.trim();
    if (original && translation) {
      const source = { line_id: id, original, translation };
      recent.push(source);
      if (recent.length > 2) recent.shift();
      if ((highlightCue.test(original) || highlightCue.test(translation))
        && !highlights.some((line) => line.original === original && line.translation === translation)) {
        highlights.push(source);
        if (highlights.length > 3) highlights.shift();
      }
    }
  }
  return highlights.length > 0
    ? { lines: highlights, highlighted: true }
    : { lines: recent, highlighted: false };
}

const RECAP_KEYS = ["key_points", "decisions", "action_items", "open_questions"] as const;

/** The whole recap as plain text for the clipboard: a title line, then one
 * bullet list (action items as `owner: text (due …)`), or the raw summary text
 * when the sidecar only sent v1 text. Empty string = nothing worth copying yet. */
function recapPlainText({ json, text, language, heading, recordNotice }: {
  json: MeetingSummaryJson | null; text: string | null; language: UiLanguage;
  heading: string; recordNotice: string | null;
}): string {
  const lines: string[] = [];
  for (const key of RECAP_KEYS) {
    const items = Array.isArray(json?.[key]) ? json![key] : [];
    for (const item of items) {
      const owner = key === "action_items" && item.owner ? `${item.owner}: ` : "";
      const due = key === "action_items" && item.due
        ? (language === "ko" ? ` (기한 ${item.due})` : ` (due ${item.due})`) : "";
      lines.push(`- ${owner}${item.text}${due}`);
    }
  }
  // Fall back to the v1 text only when there is no structured summary; an
  // all-empty structured one has nothing worth copying.
  if (lines.length === 0 && json === null && text !== null && plainSummaryText(text) !== "") lines.push(plainSummaryText(text));
  if (lines.length === 0) return "";
  const notice = summaryCoverageNotice(json, language);
  if (notice) lines.unshift(notice);
  if (recordNotice) lines.unshift(recordNotice);
  return `${heading}\n\n${lines.join("\n")}\n`;
}

function SummarySection({ sessionId, openedAt, captureActive, canPreviewTranscript, recordNotice, onOpenSource }: {
  sessionId: string; openedAt: number; captureActive: boolean; canPreviewTranscript: boolean;
  recordNotice: string | null;
  onOpenSource: (line: MeetingSummarySourceLine) => void;
}) {
  // 2026-08-06 audit (L-4): selector form — see the note in
  // stores/appStore.ts. This section only mounts once the wrap-up is showing,
  // so unlike the outer overlay it was never re-rendering behind a meeting;
  // the selector is here because the summary arrives as post-job updates that
  // land in the same store the transcript is still being written to.
  const {
    eomJobs, eomSummaryText, eomSummaryJson, setEomSummaryText, language, rollingSummary,
  } = useAppStore(
    useShallow((s) => ({
      eomJobs: s.eomJobs, eomSummaryText: s.eomSummaryText, eomSummaryJson: s.eomSummaryJson,
      setEomSummaryText: s.setEomSummaryText, rollingSummary: s.rollingSummary,
      language: s.settings.uiLanguage,
    }))
  );
  const summaryJob = eomJobs.summary;
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const summaryStatus = summaryJob?.status;
  const waiting = summaryStatus !== undefined
    && summaryStatus !== "complete" && summaryStatus !== "failed" && summaryStatus !== "disabled";
  const readingSummary = summaryStatus === "complete"
    && eomSummaryText === null && eomSummaryJson === null;
  const pausedForRecording = waiting && captureActive;
  const liveNotes = rollingSummary?.sessionId === sessionId && hasRollingPoints(rollingSummary)
    ? rollingSummary : null;
  const [now, setNow] = useState(() => Date.now());
  const epoch = storageEpoch();
  const previewSession = (waiting || readingSummary) && !captureActive && canPreviewTranscript && !liveNotes ? sessionId : null;
  const [preview, setPreview] = useState<{
    sessionId: string; openedAt: number; epoch: number;
    lines: MeetingSummarySourceLine[]; highlighted: boolean;
  } | null>(null);

  useEffect(() => {
    if (!previewSession) return;
    let cancelled = false;
    void readSessionFile(previewSession, "transcript.txt").then((text) => {
      if (cancelled || !text || epoch !== storageEpoch()) return;
      const wrapUp = useAppStore.getState().wrapUp;
      if (wrapUp?.sessionId !== previewSession || wrapUp.openedAt !== openedAt) return;
      setPreview({ sessionId: previewSession, openedAt, epoch, ...bilingualPreview(text) });
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [previewSession, openedAt, epoch]);

  const previewLines = preview && preview.sessionId === previewSession
    && preview.openedAt === openedAt && preview.epoch === epoch ? preview.lines : [];

  // §7.4 slow-path hint needs a live clock -- nothing else re-renders this
  // component while a long summary job just sits there queued/running.
  useEffect(() => {
    if (!waiting) return;
    const id = window.setInterval(() => setNow(Date.now()), 15000);
    return () => window.clearInterval(id);
  }, [waiting]);

  // §4.4: fetch summary.txt the moment the job reports complete, unless
  // post_job_complete already pushed the text directly (F4 §3.3/§7.3) --
  // this stays as the fallback for the poll path, which only carries status.
  useEffect(() => {
    if (summaryStatus !== "complete" || eomSummaryText !== null) return;
    let cancelled = false;
    let retryTimer: number | undefined;
    const read = async (retry: boolean) => {
      const text = await readSessionFile(sessionId, "summary.txt");
      const state = useAppStore.getState();
      if (cancelled || epoch !== storageEpoch() || state.wrapUp?.sessionId !== sessionId
        || state.wrapUp.openedAt !== openedAt || state.eomSummaryText !== null) return;
      if (text === null && retry) {
        retryTimer = window.setTimeout(() => void read(false), SUMMARY_READ_RETRY_MS);
        return;
      }
      setEomSummaryText(text ?? "");
    };
    void read(true);
    return () => {
      cancelled = true;
      window.clearTimeout(retryTimer);
    };
  }, [summaryStatus, eomSummaryText, sessionId, openedAt, epoch, setEomSummaryText]);

  // While the summary job is still waiting (the drain, a retry) the notes Stop
  // published may already be on disk: pick them up, re-checking each tick.
  useEffect(() => {
    if ((summaryStatus !== "complete" && !waiting) || eomSummaryJson !== null) return;
    let cancelled = false;
    let retryTimer: number | undefined;
    const read = async (retry: boolean) => {
      const raw = await readSessionFile(sessionId, "summary.json");
      const state = useAppStore.getState();
      if (cancelled || epoch !== storageEpoch() || state.wrapUp?.sessionId !== sessionId
        || state.wrapUp.openedAt !== openedAt || state.eomSummaryJson !== null) return;
      if (raw === null && retry) {
        retryTimer = window.setTimeout(() => void read(false), SUMMARY_READ_RETRY_MS);
        return;
      }
      if (!raw) return;
      const json = parseStructuredSummary(raw);
      if (json) state.setEomSummaryJson(json);
    };
    void read(true);
    return () => {
      cancelled = true;
      window.clearTimeout(retryTimer);
    };
  }, [summaryStatus, waiting, waiting ? now : 0, eomSummaryJson, sessionId, openedAt, epoch]);

  // A summary body that has arrived is shown whatever the job says afterwards:
  // Stop publishes the notes first, and the full pass then re-queues, retries
  // or fails behind the transcript drain without taking them away.
  const hasBody = eomSummaryJson !== null || eomSummaryText !== null;
  // On failure the JobRow above owns the story (reason + Retry): a labeled
  // empty SUMMARY section under it would read as "something is missing".
  if (!hasBody && (!summaryJob || summaryStatus === "failed" || summaryStatus === "disabled")) return null;

  const slowPath = waiting && now - openedAt > SLOW_PATH_MS;
  const summaryLabel = t("Summary", "요약");
  // The finished summary wins as soon as it is loaded; until then the rolling
  // notes (if any) stay on screen instead of a skeleton.
  const showFinal = hasBody || (summaryStatus === "complete" && !liveNotes && previewLines.length === 0);

  return (
    <div className="mt-3 flex min-h-[5rem] flex-col border-t border-white/10 pt-3">
      <div className="mb-2 flex items-center justify-between">
        <p className="type-label text-[10px] text-white/60">
          {previewLines.length === 0 || liveNotes || showFinal ? summaryLabel : preview?.highlighted
            ? t("Meeting highlights", "회의 주요 발언")
            : t("Latest transcript", "최근 대화록")}
        </p>
      </div>
      <div data-may-scroll className="hud-scroll min-h-0 overflow-y-auto">
      {recordNotice && (eomSummaryJson !== null || eomSummaryText?.trim()) && (
        <p className="mb-1 text-xs text-white/70" role="status">{recordNotice}</p>
      )}
      {showFinal ? (
        eomSummaryJson !== null ? (
          <StructuredSummary key={captureActive ? "recording" : sessionId}
            json={eomSummaryJson} language={language}
            onOpenSource={captureActive ? undefined : onOpenSource} />
        ) : eomSummaryText !== null ? (
          plainSummaryText(eomSummaryText) === "" ? (
            <p className="text-xs text-white/40">
              {t("Summary empty", "요약이 비어 있음")}
            </p>
          ) : (
            <pre className="max-w-[68ch] select-text whitespace-pre-wrap break-words text-[0.9375rem] leading-relaxed text-white/90">
              {plainSummaryText(eomSummaryText)}
            </pre>
          )
        ) : (
          <SummarySkeleton />
        )
      ) : (
        <>
          {liveNotes ? (
            <RollingSummaryList view={liveNotes} language={language} />
          ) : previewLines.length > 0 ? (
            <div className="space-y-1">
              {previewLines.map((line) => (
                <button key={line.line_id} type="button"
                  title={t("Open in transcript", "대화록에서 열기")}
                  onClick={() => onOpenSource(line)}
                  className="block w-full min-w-0 rounded px-1.5 py-1 text-left text-xs hover:bg-white/5"
                >
                  <span className="block break-words text-white/85">{line.original}</span>
                  <span className="block break-words text-white/60">{line.translation}</span>
                </button>
              ))}
            </div>
          ) : !pausedForRecording && <SummarySkeleton />}
          {waiting && (
            <p className="mt-2 text-[11px] text-white/40" role="status">
              {pausedForRecording
                ? t("Paused while recording", "녹음 중에는 일시 중지")
                : slowPath
                  ? t("Still summarizing…", "요약 중…")
                  : t("Writing summary…", "요약 작성 중…")}
            </p>
          )}
        </>
      )}
      </div>
    </div>
  );
}


export function WrapUpOverlay({ sendCommand, reminderRef }: WrapUpOverlayProps) {
  // 2026-08-06 audit (L-4): this one IS mounted for the whole meeting — HUD
  // renders it unconditionally and `wrapUp` is what decides whether anything
  // appears — so a whole-store read here re-rendered the overlay on every
  // transcript chunk, all of it behind nothing at all.
  const {
    wrapUp, eomJobs, eomSummaryLiveStatus, eomSummaryLiveRevision, sessionLifecycle, dismissWrapUp,
    eomSummaryText, eomSummaryJson,
    isCollapsed, showOnboarding, handlePostJobUpdate,
    language, isRecording, capturePending, connectionStatus,
  } = useAppStore(
    useShallow((s) => ({
      wrapUp: s.wrapUp, eomJobs: s.eomJobs,
      eomSummaryLiveStatus: s.eomSummaryLiveStatus, eomSummaryLiveRevision: s.eomSummaryLiveRevision,
      eomSummaryText: s.eomSummaryText, eomSummaryJson: s.eomSummaryJson,
      sessionLifecycle: s.sessionLifecycle, dismissWrapUp: s.dismissWrapUp,
      isCollapsed: s.isCollapsed, showOnboarding: s.showOnboarding,
      handlePostJobUpdate: s.handlePostJobUpdate,
      language: s.settings.uiLanguage,
      isRecording: s.isRecording, capturePending: s.capturePending,
      connectionStatus: s.connectionStatus,
    }))
  );
  const pollTimer = useRef<number | null>(null);
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const sessionId = wrapUp?.sessionId ?? null;
  const openTranscript = (source?: MeetingSummarySourceLine) => {
    const state = useAppStore.getState();
    if (!sessionId || sessionId !== state.wrapUp?.sessionId) return;
    if (source && (state.isRecording || state.capturePending)) return;
    state.setPendingTranscriptHighlight(null);
    state.setPendingTranscriptLineIds(null);
    state.setPendingReviewUtteranceId(null);
    state.setPendingSessionFocus(sessionId, source);
    state.dismissWrapUp();
    state.openExclusivePanel("sessions");
  };
  const [optionalRequests, setOptionalRequests] = useState<{
    sessionId: string;
    requests: Partial<Record<"minutes" | "open_items" | "meeting_memory", string>>;
    lifecycleState: string | null;
    hasTranscript: boolean;
    recoveryBlocked: boolean;
    finalizedForReview: boolean;
    summaryStatus: unknown;
    summaryRevision: number;
    epoch: number;
  } | null>(null);
  const visible = Boolean(wrapUp && sessionId && !isCollapsed && !showOnboarding);
  // X-5: role/focus/trap/restore for this takeover.
  const dialogRef = useDialog(visible, dismissWrapUp);

  // Esc dismisses.
  useEffect(() => {
    if (!visible) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") dismissWrapUp();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [visible, dismissWrapUp]);

  // §4.4 poll fallback: missed events during a WS reconnect. The only poll
  // fallback for the wrap-up (F4 §7.4's separate 10s poll is superseded).
  // Covers every job whose completion listSessions can attest (summary,
  // minutes, open_items) — a completion missed during a WS gap must never
  // leave its row spinning until dismissal.
  useEffect(() => {
    if (!sessionId) return;
    setOptionalRequests(null);
    const epoch = storageEpoch();
    const POLLABLE = [
      { kind: "summary", flag: "has_summary", artifact: "summary.txt" },
      { kind: "minutes", flag: "has_minutes", artifact: "minutes.docx" },
      { kind: "open_items", flag: "has_open_items", artifact: "open_items.xlsx" },
    ] as const;
    const SNAPSHOT_ARTIFACT: Partial<Record<PostJobKind, string>> = {
      diarization: "diarization.txt",
      summary: "summary.txt",
      minutes: "minutes.docx",
      open_items: "open_items.xlsx",
      archive: "transcript_archive.txt",
      vad_recovery: "transcript_recovered.txt",
    };
    let snapshotLoaded = false;
    let openItemsReceiptVerified = false;
    let cancelled = false;
    let requestSequence = 0;
    const poll = () => {
      const jobs = useAppStore.getState().eomJobs;
      const summaryRevision = useAppStore.getState().eomSummaryLiveRevision;
      const missing = POLLABLE.filter((p) => (
        jobs[p.kind]?.status !== "complete"
        || (p.kind === "open_items" && !openItemsReceiptVerified)
      ));
      const unsettled = Object.values(jobs).some((job) => (
        job?.status === "queued" || job?.status === "blocked"
        || job?.status === "running" || job?.status === "deferred"
      ));
      if (snapshotLoaded && missing.length === 0 && !unsettled) return;
      const sequence = ++requestSequence;
      void listSessions().then((rows) => {
        if (cancelled || epoch !== storageEpoch() || sequence !== requestSequence || useAppStore.getState().wrapUp?.sessionId !== sessionId) return;
        const row = rows?.find((r) => r.name === sessionId);
        if (!row) { setOptionalRequests(null); return; }
        setOptionalRequests({ sessionId, requests: row.post_job_requests ?? {},
          lifecycleState: row.lifecycle_state ?? null, hasTranscript: row.has_transcript,
          recoveryBlocked: Boolean(row.capture_recovery_status),
          finalizedForReview: row.lifecycle_state === "complete_degraded"
            && row.transcript_needs_review === true && row.post_jobs?.finalize === "complete",
          summaryStatus: row.post_jobs?.summary, summaryRevision, epoch });
        const summaryUnchanged = useAppStore.getState().eomJobs.summary === jobs.summary;
        const minutesUnchanged = useAppStore.getState().eomJobs.minutes === jobs.minutes;
        const openItemsUnchanged = useAppStore.getState().eomJobs.open_items === jobs.open_items;
        snapshotLoaded = true;
        for (const [kind, status] of Object.entries(row.post_jobs ?? {})) {
          if (kind === "summary" && !summaryUnchanged) continue;
          if (kind === "minutes" && !minutesUnchanged) continue;
          if (kind === "open_items" && !openItemsUnchanged) continue;
          const openItemsComplete = kind === "open_items" && status === "complete";
          const verifiedOpenItems = !openItemsComplete || (
            (row.open_items_receipt === "complete" && row.has_open_items)
            || (row.open_items_receipt === "skipped_no_items" && !row.has_open_items)
          );
          if (openItemsComplete && verifiedOpenItems) openItemsReceiptVerified = true;
          const noOpenItems = openItemsComplete
            && row.open_items_receipt === "skipped_no_items";
          const noMinutes = kind === "minutes" && status === "complete" && !row.has_minutes;
          handlePostJobUpdate({
            session_id: sessionId,
            kind,
            status: verifiedOpenItems ? status : "failed",
            detail: verifiedOpenItems
              ? null
              : "The action-items receipt or workbook could not be verified.",
            blocked_reason: null,
            artifact: noOpenItems || noMinutes
              ? null
              : SNAPSHOT_ARTIFACT[kind as PostJobKind] ?? null,
          }, "snapshot");
        }
        // A nominal wire filename cannot earn document authority. Only this
        // verified native snapshot (or a produced terminal payload) can.
        if (openItemsUnchanged && row.post_jobs?.open_items === "complete" && (
          (row.open_items_receipt === "complete" && row.has_open_items)
          || (row.open_items_receipt === "skipped_no_items" && !row.has_open_items)
        )) {
          useAppStore.getState().handlePostJobComplete({
            session_id: sessionId, kind: "open_items", status: "complete",
            artifact_path: row.has_open_items ? "open_items.xlsx" : null,
          });
        }
        for (const p of missing) {
          if (p.kind === "summary" && !summaryUnchanged) continue;
          if (p.kind === "minutes" && !minutesUnchanged) continue;
          if (p.kind === "open_items" && !openItemsUnchanged) continue;
          // Durable failed/deferred state always outranks a physical file.
          // A file-only fallback remains solely for legacy/manual sessions
          // with no post-job verdict; Rust has already verified the receipt
          // before setting has_open_items.
          if (row.post_jobs?.[p.kind] == null && row[p.flag]) {
            handlePostJobUpdate({
              session_id: sessionId, kind: p.kind, status: "complete",
              detail: null, blocked_reason: null, artifact: p.artifact,
            }, "snapshot");
            if (p.kind === "open_items") {
              useAppStore.getState().handlePostJobComplete({
                session_id: sessionId, kind: p.kind, status: "complete",
                artifact_path: p.artifact,
              });
            }
          }
        }
        // Native availability is a fresh snapshot, not a nominal wire filename.
        // Do not let a delayed snapshot hydrate a different meeting's overlay.
        if (minutesUnchanged && (row.post_jobs?.minutes === "complete"
            || (row.post_jobs?.minutes == null && row.has_minutes))) {
          useAppStore.setState((state) => {
            const minutes = state.eomJobs.minutes;
            if (state.wrapUp?.sessionId !== sessionId || minutes?.status !== "complete") return state;
            return { eomJobs: { ...state.eomJobs, minutes: {
              ...minutes, artifact: row.has_minutes ? "minutes.docx" : null,
            } } };
          });
        }
      }, () => {
        if (!cancelled && epoch === storageEpoch() && sequence === requestSequence && useAppStore.getState().wrapUp?.sessionId === sessionId) {
          setOptionalRequests(null);
        }
      });
    };
    poll();
    pollTimer.current = window.setInterval(poll, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      if (pollTimer.current !== null) window.clearInterval(pollTimer.current);
    };
  }, [sessionId, handlePostJobUpdate, connectionStatus]);

  const startDate = useMemo(
    () => (sessionId ? parseSessionName(sessionId) : null),
    [sessionId],
  );
  const durationMin = wrapUp?.startedAt != null
    ? Math.max(0, Math.round((wrapUp.openedAt - wrapUp.startedAt) / 60000))
    : null;

  const jobCards = useMemo(
    () => GENERIC_JOB_ORDER
      .map((kind) => eomJobs[kind])
      .filter((job): job is EomJobCard => job !== undefined),
    [eomJobs],
  );

  // Lifecycle is a shared stream: post-job/recovery activity for an older
  // meeting can arrive while this wrap-up is open. Never let another
  // session's `failed` or `finalizing` state rewrite this meeting's verdict.
  const lifecycleMatches = sessionLifecycle.sessionId === sessionId;
  // A finalizer may already have reached complete_degraded while durable
  // ASR/MT work remains queued. `recordComplete === false` is authoritative;
  // keep saying "finishing" instead of converting that state into the false
  // claim "Transcript saved" merely because the lifecycle phase advanced.
  // `record_complete: true` with nothing pending is the saved record, even
  // while the lifecycle phase still reads "finalizing" (the summary job runs
  // on after it): that phase alone must not keep the header on "Saving…".
  const recordSettled = sessionLifecycle.recordComplete === true
    && (sessionLifecycle.pendingFinalJobs ?? 0) === 0
    && (sessionLifecycle.pendingMtJobs ?? 0) === 0;
  const finishing = lifecycleMatches && (
    (sessionLifecycle.state === "finalizing" && !recordSettled)
    || sessionLifecycle.recordComplete === false
  );
  const sealFailed = lifecycleMatches && sessionLifecycle.state === "failed";
  const transcriptIncomplete = lifecycleMatches
    && sessionLifecycle.transcriptIncomplete === true;
  const selectedSnapshot = optionalRequests?.sessionId === sessionId && optionalRequests.epoch === storageEpoch() ? optionalRequests : null;
  // A failed seal can still leave saved lines (the snapshot says so): offer
  // whatever exists instead of hiding it. `complete_degraded` is a saved
  // record with recovery gaps, unless the lifecycle says it is still filling.
  const transcriptAvailable = selectedSnapshot?.hasTranscript
    || (lifecycleMatches && (sessionLifecycle.recordComplete === true
      || (sessionLifecycle.state === "complete_degraded" && sessionLifecycle.recordComplete !== false)));
  const reviewMeeting = !sealFailed && transcriptIncomplete;
  // Unresolved speech can require review after both queues have drained.
  // A finished review queue never makes the underlying transcript complete.
  const reviewReady = reviewMeeting && sessionLifecycle.state === "complete_degraded"
    && sessionLifecycle.pendingFinalJobs === 0 && sessionLifecycle.pendingMtJobs === 0;
  // Sealed meetings can have usable saved lines alongside audio awaiting review.
  const canPreviewTranscript = (!!transcriptAvailable && !finishing && !transcriptIncomplete)
    || (lifecycleMatches && (
      sessionLifecycle.state === "sealed" || sessionLifecycle.state === "complete_degraded"
    ));
  const finalizeStatus = eomJobs.finalize?.status;
  const liveSavedEntries = lifecycleMatches && sessionLifecycle.phase === "finalize"
    && sessionLifecycle.total === 0 && Number.isSafeInteger(sessionLifecycle.completed)
    && sessionLifecycle.completed > 0 && sessionLifecycle.recordComplete === false
    ? sessionLifecycle.completed : null;
  const [savedProgress, setSavedProgress] = useState<{ sessionId: string; count: number } | null>(null);
  useEffect(() => {
    if (sessionId && liveSavedEntries !== null) {
      setSavedProgress((previous) => previous?.sessionId === sessionId && previous.count >= liveSavedEntries
        ? previous : { sessionId, count: liveSavedEntries });
    }
  }, [sessionId, liveSavedEntries]);
  const savedEntries = lifecycleMatches && sessionLifecycle.recordComplete === false
    && finalizeStatus !== undefined && finalizeStatus !== "complete" && finalizeStatus !== "disabled"
    ? liveSavedEntries ?? (savedProgress?.sessionId === sessionId ? savedProgress.count : null) : null;
  const recordNotice = savedEntries !== null
    ? finalizeStatus === "running"
      ? t(`${savedEntries} transcript entries saved. Recovery is still running.`,
          `대화록 ${savedEntries}개 항목이 저장되었습니다. 복구가 진행 중입니다.`)
      : t(`${savedEntries} transcript entries saved. Recovery is paused.`,
          `대화록 ${savedEntries}개 항목이 저장되었습니다. 복구가 일시 중지되었습니다.`)
    : !sealFailed && finishing && !reviewReady
    && (!reviewMeeting || sessionLifecycle.pendingFinalJobs || sessionLifecycle.pendingMtJobs)
    ? t("The transcript is still processing.", "대화록을 아직 처리 중입니다.")
    : reviewMeeting
      ? t("Some audio still needs review.", "확인이 필요한 녹음 구간이 있습니다.")
      : null;
  const recapHeading = [
    t("Meeting recap", "회의 요약"),
    startDate?.toLocaleDateString(uiLocale(language), { year: "numeric", month: "short", day: "numeric" }),
    durationMin !== null ? (language === "ko" ? `${durationMin}분` : `${durationMin} min`) : null,
  ].filter(Boolean).join(" · ");
  const recapText = recapPlainText({
    json: eomSummaryJson, text: eomSummaryText, language, heading: recapHeading, recordNotice,
  });
  const copyRecap = async () => {
    await copyToClipboard(recapText);
  };
  const optionalBlockedReason = isRecording || capturePending
    ? t("Stop recording first", "먼저 녹음을 중지하세요")
    : connectionStatus !== "connected"
      ? t("Reconnect first", "먼저 다시 연결하세요")
      : !selectedSnapshot
        ? t("Refresh this meeting first", "먼저 회의를 새로 고치세요")
      : selectedSnapshot.recoveryBlocked
        ? t("Interrupted — recover audio first", "중단됨 — 먼저 음성을 복구하세요")
      : sealFailed || (finishing && !(reviewReady && selectedSnapshot.finalizedForReview))
        ? t("Not saved completely", "완전히 저장되지 않음")
      : !selectedSnapshot.lifecycleState || !["complete", "complete_degraded"].includes(selectedSnapshot.lifecycleState)
        ? t("Still saving — try again", "저장 중 — 잠시 후 다시 시도하세요")
        : selectedSnapshot && !selectedSnapshot.hasTranscript
          ? t("Transcript needed first", "대화록이 먼저 필요합니다")
          : summaryChoiceBlockedReason(eomSummaryLiveRevision > selectedSnapshot.summaryRevision
            ? eomSummaryLiveStatus : selectedSnapshot.summaryStatus, language);

  // The wrap-up's compact icon row: copy summary, then (with Minutes and Open
  // items) the transcript. Labels are tooltips and screen-reader names.
  const rowIcon = "glass-button inline-flex h-8 w-8 items-center justify-center p-0 disabled:opacity-50";
  const transcriptLabel = reviewMeeting ? t("Review meeting", "회의 검토") : t("Open transcript", "대화록 열기");
  const rowActions = (
    <>
      <button type="button" className={rowIcon} disabled={recapText === ""}
        title={t("Copy recap", "요약 복사")} onClick={() => void copyRecap()}>
        <Copy size={15} aria-hidden="true" />
        <span className="sr-only">{t("Copy recap", "요약 복사")}</span>
      </button>
      {(transcriptAvailable || reviewMeeting) && (
        <button type="button" className={rowIcon} title={transcriptLabel}
          onClick={() => openTranscript()}>
          {finishing && !reviewReady ? <Loader2 size={15} aria-hidden="true" className="animate-spin" />
            : <ScrollText size={15} aria-hidden="true" />}
          <span className="sr-only">{transcriptLabel}</span>
        </button>
      )}
    </>
  );

  // The visibility condition lives INSIDE PanelTransition (the
  // OnboardingChecklist pattern): an early return would unmount
  // PanelTransition itself and the exit fade would never run.
  return (
    <>
    {/* 2026-12-14 (owner request): blur + dim the HUD behind the card. A static
        sibling OUTSIDE PanelTransition, so the card's fade never animates it. */}
    {visible && !!sessionId && wrapUp && (
      <div aria-hidden="true" className="wrapup-scrim" />
    )}
    <PanelTransition>
      {visible && !!sessionId && wrapUp && (
      <div
        // 2026-08-08 (owner report): the scrim lightened from bg-black/55.
        // Keep the HUD legible behind the popup with a light scrim.
        className="no-drag absolute inset-x-0 bottom-0 top-10 z-20 flex items-center justify-center bg-black/25 p-4"
      >
        <div
          ref={dialogRef}
          role="dialog"
          aria-modal="true"
          aria-labelledby="wrapup-heading"
          className="flex max-h-full w-full max-w-md flex-col rounded-2xl border border-white/10 bg-black p-4 shadow-2xl shadow-black/60"
        >
          <div className="flex shrink-0 items-center justify-between">
            <h2 id="wrapup-heading" className="type-heading text-[0.9375rem] text-accent-warm/90">
              {t("Meeting wrap-up", "회의 마무리")}
            </h2>
            <button
              type="button"
              onClick={dismissWrapUp}
              aria-label={t("Dismiss wrap-up", "회의 마무리 닫기")}
              className="icon-button text-white/30 transition-colors hover:text-white/70"
            >
              <X size={14} />
            </button>
          </div>

          {reminderRef && <div ref={reminderRef} className="shrink-0" />}

          {/* 2026-08-08 (owner report): the raw utterance count is gone.
              "Seeing a raw count makes me skeptical the software did a bad
              job" — and there is nothing to do with the number either way. A
              date and a duration are facts about the meeting he was in; "4
              utterances" is a fact about the pipeline. */}
          {sealFailed && (
            <p role="status" className="mt-2 shrink-0 text-xs font-medium text-accent-alert/90">
              {t("Could not save audio", "오디오를 저장하지 못했습니다")}
            </p>
          )}
          <section
            aria-label={t("Meeting results", "회의 결과")}
            tabIndex={0}
            className="hud-scroll mt-3 flex min-h-0 flex-col overflow-y-auto overscroll-contain"
          >
          {/* Only failures show here (with Retry); success is the button row below. */}
          {(sealFailed || transcriptIncomplete || jobCards.some((job) => job.status === "failed"
            && !DOCUMENT_KINDS.includes(job.kind) && !HIDDEN_KINDS.includes(job.kind))) && (
            <div data-malbit-e2e="wrapup-status" className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
              {(sealFailed || transcriptIncomplete) && <TranscriptFailedRow />}
              {jobCards
                .filter((job) => !DOCUMENT_KINDS.includes(job.kind) && !HIDDEN_KINDS.includes(job.kind))
                .map((job) => (
                  job.kind === "summary" && job.status === "failed" && job.detail === "empty_recording"
                    && lifecycleMatches && recordSettled && !sealFailed && !transcriptIncomplete
                    ? <span key={job.kind} className="text-xs">{t("No speech detected.", "감지된 음성이 없습니다.")}</span>
                    : <JobRow key={job.kind} job={job} sessionId={sessionId} sendCommand={sendCommand} />
                ))}
            </div>
          )}

          <SummarySection sessionId={sessionId} openedAt={wrapUp.openedAt}
            captureActive={isRecording || capturePending}
            canPreviewTranscript={canPreviewTranscript}
            recordNotice={recordNotice}
            onOpenSource={openTranscript} />
          {finishing && !reviewReady ? (
            <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-white/10 pt-3">{rowActions}</div>
          ) : (
            <OptionalDeliverables variant="wrapup" sessionId={sessionId} jobs={jobCards}
              requests={selectedSnapshot?.requests}
              requestsEpoch={selectedSnapshot?.epoch ?? null}
              blockedReason={optionalBlockedReason}
              sendCommand={sendCommand}
              trailing={rowActions} />
          )}
          </section>

          <div className="mt-3 flex shrink-0 items-center justify-end border-t border-white/10 pt-3">
            <button
              type="button"
              onClick={dismissWrapUp}
              className="rounded-lg border border-white bg-white px-3 py-1.5 text-xs font-medium text-black transition-colors hover:bg-white/90"
            >
              {t("Done", "완료")}
            </button>
          </div>
        </div>
      </div>
      )}
    </PanelTransition>
    </>
  );
}
