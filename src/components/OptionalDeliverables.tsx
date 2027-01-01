import { useEffect, useState } from "react";
import { FileText, ListChecks, Loader2 } from "lucide-react";
import { useAppStore } from "../stores/appStore";
import { useMeetingDocumentOpen } from "../hooks/useMeetingDocumentOpen";
import type { EomJobCard } from "../stores/slices/eomSlice";
import type { SendOutcome } from "../lib/commandOutbox";
import type { UiLanguage } from "../types";
import { uiMessage, uiText, type UiMessageKey } from "../lib/uiLanguage";
import { MinutesRenewalControl } from "./MinutesRenewalControl";
import { SummaryRecoveryControl } from "./SummaryRecoveryControl";
import type { SessionInfo } from "../lib/services";
import { storageEpoch } from "../lib/storageEpoch";

function cardLabel(kind: string, language: UiLanguage): string {
  const labels: Record<string, [string, string]> = { minutes: ["Meeting minutes", "회의록"], open_items: ["Action items", "할 일"], meeting_memory: ["Meeting memory", "회의 기억 데이터"] };
  return labels[kind][language === "ko" ? 1 : 0];
}

/** The wrap-up's two documents. Each is one button: a spinner while the file is
 * generated, "Open" once it exists. */
const DOCUMENTS = {
  minutes: {
    file: "minutes.docx", label: "wrapup.docs.minutes", open: "wrapup.docs.openMinutes",
  },
  open_items: {
    file: "open_items.xlsx", label: "wrapup.docs.actionItems", open: "wrapup.docs.openActionItems",
  },
} as const satisfies Record<string, { file: string; label: UiMessageKey; open: UiMessageKey }>;

export function OptionalDeliverables({ sessionId, jobs, requests, requestsEpoch, blockedReason, sendCommand, variant, summarySession, summaryBlocked, openable, onOpen, trailing }: {
  sessionId: string;
  jobs: EomJobCard[];
  requests?: Partial<Record<"minutes" | "open_items" | "meeting_memory", string>>;
  requestsEpoch?: number | null;
  blockedReason?: string | null;
  sendCommand: (data: Record<string, unknown>) => SendOutcome | void;
  /** "wrapup": the two document buttons (spinner / Open) instead of Create choices. */
  variant?: "wrapup";
  /** Saved-meeting menu only: offers a summary when that meeting has none. */
  summarySession?: SessionInfo;
  summaryBlocked?: boolean;
  /** Saved-meeting menu only: documents already on disk show "Open" instead. */
  openable?: Partial<Record<"minutes" | "open_items", boolean>>;
  onOpen?: (kind: "minutes" | "open_items") => void;
  /** Wrap-up only: more icon buttons that sit in the same compact row. */
  trailing?: React.ReactNode;
}) {
  const language = useAppStore((s) => s.settings.uiLanguage);
  const actions = useAppStore((s) => s.optionalDeliverableActions[sessionId]);
  // A prior negative minutes status stays a refusal through refresh and reconnect:
  // it must never be offered as an Open action.
  const minutesRefused = useAppStore((s) => s.minutesHandoverRefusals[sessionId] === true
    || s.minutesHandoverRefusalSaturated);
  const [error, setError] = useState<string | null>(null);
  const { openDocument, openNotice } = useMeetingDocumentOpen(variant === "wrapup" ? sessionId : null, language, "wrapup");
  const t = (en: string, ko: string) => uiText(language, en, ko);
  useEffect(() => { setError(null); }, [sessionId]);
  useEffect(() => {
    if (requestsEpoch === null || (requestsEpoch !== undefined && requestsEpoch !== storageEpoch())) return;
    const store = useAppStore.getState();
    for (const kind of ["minutes", "open_items", "meeting_memory"] as const) {
      const requestId = requests?.[kind];
      if (requestId) store.reconcileOptionalDeliverable(sessionId, kind, requestId);
    }
  }, [requests, requestsEpoch, sessionId]);
  useEffect(() => {
    const timers: number[] = [];
    for (const kind of ["minutes", "open_items", "meeting_memory"] as const) {
      const action = actions?.[kind];
      if (action?.phase !== "pending") continue;
      timers.push(window.setTimeout(() => {
        useAppStore.getState().markOptionalDeliverableUnconfirmed(sessionId, kind, action.requestId);
      }, Math.max(0, action.startedAt + 10_000 - Date.now())));
    }
    return () => { for (const timer of timers) window.clearTimeout(timer); };
  }, [actions, sessionId]);
  const requestError = error ?? (Object.values(actions ?? {}).some((action) => action.phase === "uncertain" || action.phase === "rejected")
    ? t("Not confirmed — try again", "확인되지 않음 — 다시 시도하세요") : null);
  if (variant === "wrapup") {
    const minutesJob = jobs.find((job) => job.kind === "minutes");
    const minutesUnavailable = minutesJob?.status === "complete" && minutesJob.artifact !== DOCUMENTS.minutes.file;
    const minutesUnavailableText = t("Meeting minutes are unavailable to open for this meeting.", "이 회의의 회의록을 열 수 없습니다.");
    const failedKinds = (["minutes", "open_items"] as const)
      .filter((kind) => jobs.find((job) => job.kind === kind)?.status === "failed");
    const ICONS = { minutes: FileText, open_items: ListChecks } as const;
    const iconButton = "glass-button inline-flex h-8 w-8 items-center justify-center p-0 disabled:opacity-50";
    return <section data-malbit-e2e="optional-meeting-documents" data-malbit-e2e-session={sessionId} className="mt-3 border-t border-white/10 pt-3" aria-label={t("Optional meeting documents", "선택 회의 문서")}>
      <div role="group" aria-label={uiMessage(language, "wrapup.docs.group")} className="flex flex-wrap items-center gap-1.5">
        {(["minutes", "open_items"] as const).map((kind) => {
          const job = jobs.find((item) => item.kind === kind);
          const status = job?.status;
          const action = actions?.[kind];
          const failedOwner = status === "failed" ? requests?.[kind] : undefined;
          const accepted = action?.phase === "accepted" && action.requestId !== failedOwner;
          const requested = action?.phase === "pending" || accepted || (status && !["disabled", "failed", "deferred"].includes(status)) || (status === "deferred" && Boolean(requests?.[kind]));
          const doc = DOCUMENTS[kind];
          const label = uiMessage(language, doc.label);
          const Icon = ICONS[kind];
          // Opening a finished file is not creation: never gated on the creation checks.
          const refused = kind === "minutes" && minutesRefused;
          const loading = Boolean(requested) && status !== "complete";
          if (status === "complete" && job?.artifact === doc.file && !refused) {
            const openLabel = uiMessage(language, doc.open);
            return <button key={kind} type="button" data-malbit-e2e-optional-kind={kind}
              onClick={() => void openDocument(doc.file)} title={openLabel} className={iconButton}>
              <Icon size={15} aria-hidden="true" className="shrink-0" />
              <span className="sr-only">{openLabel}</span>
            </button>;
          }
          // A completed Minutes job may have no verified handover even when a file was generated.
          if (status === "complete" && job?.artifact !== doc.file) {
            return <button key={kind} type="button" data-malbit-e2e-optional-kind={kind} disabled
              title={kind === "minutes" ? minutesUnavailableText : uiMessage(language, "wrapup.docs.empty")} className={iconButton}>
              <Icon size={15} aria-hidden="true" className="shrink-0" /><span className="sr-only">{label}</span></button>;
          }
          const button = <button data-malbit-e2e-optional-kind={kind} type="button" key={kind} disabled={Boolean(requested || blockedReason)} aria-busy={loading ? true : undefined} title={blockedReason ?? label} className={iconButton} onClick={() => {
            if (blockedReason) return;
            const store = useAppStore.getState();
            const requestId = store.beginOptionalDeliverable(sessionId, kind, failedOwner);
            if (!requestId) return;
            setError(null);
            try {
              const outcome = sendCommand({ type: "post_job_retry", intent: "create", session_id: sessionId, kind, request_id: requestId });
              if (outcome !== "sent") {
                store.markOptionalDeliverableUnconfirmed(sessionId, kind, requestId, true);
                setError(t("Not sent — reconnect", "전송 안 됨 — 다시 연결하세요"));
              }
            } catch {
              store.markOptionalDeliverableUnconfirmed(sessionId, kind, requestId);
            }
          }}>{loading ? <Loader2 size={15} aria-hidden="true" className="shrink-0 animate-spin" /> : <Icon size={15} aria-hidden="true" className="shrink-0" />}<span className="sr-only">{label}</span></button>;
          return kind === "minutes" && !loading ? <MinutesRenewalControl key={kind} sessionId={sessionId} jobStatus={status}
            hasRecordedRequest={Boolean(requests?.minutes)}
            hasPriorRequest={Boolean(requests?.minutes || job?.artifact || status === "complete")}
            blockedReason={blockedReason} sendCommand={sendCommand}>{button}</MinutesRenewalControl> : button;
        })}
        {trailing}
      </div>
      {openNotice && <p role={openNotice.role} className="mt-1 text-xs text-white/75">{openNotice.text}</p>}
      {minutesUnavailable && openNotice?.file !== "minutes.docx" && (
        <p role="status" className="mt-1 text-xs text-white/65">{minutesUnavailableText}</p>
      )}
      {failedKinds.length > 0 && <p role="status" className="mt-1 text-xs text-white/55">{uiMessage(language, "wrapup.docs.failed")}</p>}
      {blockedReason && <p role="status" className="mt-1 text-xs text-white/55">{blockedReason}</p>}
      {requestError && <p role="alert" className="mt-1 text-xs text-accent-alert">{requestError}</p>}
    </section>;
  }
  // One "Create…" menu per meeting. Closed it is a single quiet control; open it
  // lists what can still be made, each item showing progress while it runs.
  const anyRunning = (["minutes", "open_items", "meeting_memory"] as const).some((kind) => {
    const status = jobs.find((job) => job.kind === kind)?.status;
    return actions?.[kind]?.phase === "pending" || status === "queued" || status === "running";
  });
  return <section data-malbit-e2e="optional-meeting-documents" data-malbit-e2e-session={sessionId} className="mb-2" aria-label={t("Optional meeting documents", "선택 회의 문서")}>
    <details data-malbit-e2e="create-menu" className="group text-xs">
      <summary className="glass-button inline-flex cursor-pointer select-none list-none items-center gap-1.5 px-2 py-0.5 text-[11px]" aria-busy={anyRunning ? true : undefined}>
        {anyRunning && <Loader2 size={12} aria-hidden="true" className="shrink-0 animate-spin" />}
        <span>{t("Create…", "만들기…")}</span>
      </summary>
      <div className="mt-2 flex flex-wrap items-start gap-2">
        {summarySession && <SummaryRecoveryControl key={`recovery-${sessionId}`} session={summarySession}
          language={language} sendCommand={sendCommand} blocked={Boolean(summaryBlocked)} />}
        {(["minutes", "open_items", "meeting_memory"] as const).map((kind) => {
          const status = jobs.find((job) => job.kind === kind)?.status;
          const action = actions?.[kind];
          const failedOwner = status === "failed" ? requests?.[kind] : undefined;
          const accepted = action?.phase === "accepted" && action.requestId !== failedOwner;
          const requested = action?.phase === "pending" || accepted || (status && !["disabled", "failed", "deferred"].includes(status)) || (status === "deferred" && Boolean(requests?.[kind]));
          const loading = Boolean(requested) && status !== "complete";
          if (kind !== "meeting_memory" && openable?.[kind] && onOpen && !(kind === "minutes" && minutesRefused)) {
            return <button key={kind} type="button" data-malbit-e2e-optional-kind={kind} onClick={() => onOpen(kind)}
              className="glass-button flex items-center gap-1.5 px-2 py-1 text-xs">
              <FileText size={12} aria-hidden="true" className="shrink-0" />
              <span>{t("Open ", "열기: ")}{cardLabel(kind, language)}</span>
            </button>;
          }
          const button = <button data-malbit-e2e-optional-kind={kind} type="button" key={kind} disabled={Boolean(requested || blockedReason)} aria-busy={loading ? true : undefined} title={blockedReason ?? undefined} className="glass-button flex items-center gap-1.5 px-2 py-1 text-xs disabled:opacity-50" onClick={() => {
            if (blockedReason) return;
            const store = useAppStore.getState();
            const requestId = store.beginOptionalDeliverable(sessionId, kind, failedOwner);
            if (!requestId) return;
            setError(null);
            try {
              const outcome = sendCommand({ type: "post_job_retry", intent: "create", session_id: sessionId, kind, request_id: requestId });
              if (outcome !== "sent") {
                store.markOptionalDeliverableUnconfirmed(sessionId, kind, requestId, true);
                setError(t("Not sent — reconnect", "전송 안 됨 — 다시 연결하세요"));
              }
            } catch {
              store.markOptionalDeliverableUnconfirmed(sessionId, kind, requestId);
            }
          }}>{loading && <Loader2 size={12} aria-hidden="true" className="shrink-0 animate-spin" />}<span>{requested ? t("Requested: ", "요청됨: ") : t("Create ", "생성: ")}{cardLabel(kind, language)}</span></button>;
          return kind === "minutes" ? <MinutesRenewalControl key={kind} sessionId={sessionId} jobStatus={status}
            hasRecordedRequest={Boolean(requests?.minutes)}
            hasPriorRequest={Boolean(requests?.minutes || jobs.find((job) => job.kind === kind)?.artifact || status === "complete")}
            blockedReason={blockedReason} sendCommand={sendCommand}>{button}</MinutesRenewalControl> : button;
        })}
      </div>
    </details>
    {blockedReason && <p role="status" className="mt-1 break-words text-xs text-white/55">{blockedReason}</p>}
    {requestError && <p role="alert" className="mt-1 break-words text-xs text-accent-alert">{requestError}</p>}
  </section>;
}
