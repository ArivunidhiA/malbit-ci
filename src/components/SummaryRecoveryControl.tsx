import { useEffect, useSyncExternalStore } from "react";
import { Loader2 } from "lucide-react";
import type { SessionInfo } from "../lib/services";
import type { SendOutcome } from "../lib/commandOutbox";
import type { UiLanguage } from "../types";
import { uiText } from "../lib/uiLanguage";
import { nextActionRequestId } from "../lib/actionRequestId";
import { beginSummaryRecovery, markSummaryRecoveryUncertain, reconcileSummaryRecovery, summaryRecoveryAction, subscribeSummaryRecovery } from "../lib/summaryRecovery";

export function SummaryRecoveryControl({ session, language, blocked, sendCommand }: {
  session: SessionInfo; language: UiLanguage; blocked: boolean;
  sendCommand: (frame: Record<string, unknown>) => SendOutcome | void;
}) {
  const action = useSyncExternalStore(subscribeSummaryRecovery, () => summaryRecoveryAction(session.name));
  const t = (en: string, ko: string) => uiText(language, en, ko);
  useEffect(() => { reconcileSummaryRecovery(session.name, session.summary_recovery_request_id); }, [session.name, session.summary_recovery_request_id]);
  useEffect(() => {
    if (action?.phase !== "pending") return;
    const timer = window.setTimeout(() => markSummaryRecoveryUncertain(session.name, action.requestId), 10_000);
    return () => window.clearTimeout(timer);
  }, [session.name, action]);
  const status = session.post_jobs?.summary;
  if (typeof status === "string" && ["complete", "failed", "disabled", "deferred", "queued", "blocked", "running"].includes(status)) return null;
  const message = action?.unavailable
    ? t("Can't summarize this meeting", "이 회의는 요약할 수 없습니다")
    : action?.phase === "accepted" ? t("Summary requested.", "요약을 요청했습니다.")
    : action?.phase === "uncertain" ? t("Not confirmed — reconnect", "확인되지 않음 — 다시 연결하세요")
    : action?.phase === "rejected" ? t("The summary could not be created. Try again.", "요약을 만들 수 없습니다. 다시 시도하세요.") : null;
  const loading = action?.phase === "pending" || action?.phase === "accepted";
  return <span className="inline-flex flex-col items-start gap-1">
    <button type="button" data-malbit-e2e-optional-kind="summary" aria-busy={loading ? true : undefined}
      className="glass-button flex items-center gap-1.5 px-2 py-1 text-xs disabled:opacity-50"
      disabled={blocked || Boolean(action && action.phase !== "rejected") || !session.has_transcript || !["complete", "complete_degraded"].includes(session.lifecycle_state ?? "")}
      onClick={() => {
        if (blocked) return;
        const requestId = nextActionRequestId("summary-recovery");
        if (!beginSummaryRecovery(session.name, requestId)) return;
        try {
          const outcome = sendCommand({ type: "post_job_retry", intent: "recover_summary", kind: "summary", session_id: session.name, request_id: requestId });
          if (outcome !== "sent") markSummaryRecoveryUncertain(session.name, requestId);
        } catch { markSummaryRecoveryUncertain(session.name, requestId); }
      }}>{loading && <Loader2 size={12} aria-hidden="true" className="shrink-0 animate-spin" />}<span>{t("Create Summary", "생성: 요약")}</span></button>
    {message && <p role="status" className="break-words text-xs text-white/60">{message}</p>}
  </span>;
}
