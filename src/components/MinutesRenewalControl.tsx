import { useCallback, useEffect, useRef, type ReactNode } from "react";
import { useAppStore } from "../stores/appStore";
import { nextActionRequestId } from "../lib/actionRequestId";
import type { SendOutcome } from "../lib/commandOutbox";
import { uiText } from "../lib/uiLanguage";

/** Read prior Minutes status before offering an ordinary creation or retry. */
export function MinutesRenewalControl({ sessionId, hasPriorRequest, hasRecordedRequest, jobStatus, blockedReason, sendCommand, children }: {
  sessionId: string; hasPriorRequest: boolean; hasRecordedRequest?: boolean; jobStatus?: string; blockedReason?: string | null;
  sendCommand: (data: Record<string, unknown>) => SendOutcome | void; children: ReactNode;
}) {
  const status = useAppStore((s) => s.minutesRequestStatuses[sessionId]);
  const query = useAppStore((s) => s.minutesStatusRequests[sessionId]);
  const epoch = useAppStore((s) => s.minutesStatusEpoch);
  const connected = useAppStore((s) => s.connectionStatus === "connected");
  const language = useAppStore((s) => s.settings.uiLanguage);
  const handoverRefused = useAppStore((s) => s.minutesHandoverRefusals[sessionId] === true
    || (s.minutesHandoverRefusalSaturated && hasPriorRequest));
  const sender = useRef(sendCommand); sender.current = sendCommand;
  const t = (en: string, ko: string) => uiText(language, en, ko);
  const retireQuery = useCallback((requestId: string) => {
    useAppStore.getState().applyMinutesRequestStatus({ type: "error", cmd: "minutes_request_status",
      code: "minutes_request_status_rejected", session_id: sessionId, request_id: requestId });
  }, [sessionId]);
  const refresh = useCallback(() => {
    const state = useAppStore.getState();
    // Status is informational; creation authority must not prevent checking it.
    if (state.connectionStatus !== "connected" || state.minutesStatusRequests[sessionId]) return;
    const requestId = nextActionRequestId("minutes-status");
    if (!state.beginMinutesRequestStatus(sessionId, requestId)) return;
    try {
      if (sender.current({ type: "minutes_request_status", session_id: sessionId, request_id: requestId }) !== "sent") retireQuery(requestId);
    } catch { retireQuery(requestId); }
  }, [sessionId, retireQuery]);
  const previousJob = useRef(jobStatus);
  useEffect(() => {
    const changed = previousJob.current !== jobStatus; previousJob.current = jobStatus;
    if (hasPriorRequest
        && (changed || useAppStore.getState().minutesRequestStatuses[sessionId] === undefined)) refresh();
  }, [sessionId, epoch, jobStatus, hasPriorRequest, refresh]);
  useEffect(() => {
    if (!query) return;
    const timer = window.setTimeout(() => retireQuery(query.requestId), Math.max(0, query.requestedAt + 10_000 - Date.now()));
    return () => window.clearTimeout(timer);
  }, [query, retireQuery]);
  const prior = hasPriorRequest || handoverRefused;
  if (!prior || (status?.phase === "not_renewable" && !handoverRefused)) return <>{children}</>;
  const label = hasRecordedRequest ? t("Requested: Meeting minutes", "요청됨: 회의록")
    : t("Meeting minutes", "회의록");
  return <span className="inline-flex flex-col items-start gap-1">
    <button type="button" data-malbit-e2e-optional-kind="minutes" disabled title={blockedReason ?? undefined}
      className="glass-button px-2 py-1 text-xs disabled:opacity-50">{label}</button>
    <p role="status" className="text-xs text-white/60">{t("Minutes request status unavailable", "회의록 요청 상태를 확인할 수 없습니다")}</p>
    <button type="button" disabled={!connected || Boolean(query)} onClick={refresh}
      className="text-xs text-white/65 underline disabled:opacity-50">{t("Check minutes request", "회의록 요청 확인")}</button>
  </span>;
}
