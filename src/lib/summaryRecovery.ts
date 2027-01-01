type Frame = Record<string, unknown>;
export type RecoveryAction = { requestId: string; phase: "pending" | "accepted" | "uncertain" | "rejected"; unavailable?: boolean };
const actions = new Map<string, RecoveryAction>();
const listeners = new Set<() => void>();
const notify = () => { for (const listener of listeners) listener(); };
export const subscribeSummaryRecovery = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
export const summaryRecoveryAction = (sessionId: string) => actions.get(sessionId);
export function beginSummaryRecovery(sessionId: string, requestId: string): boolean {
  const prior = actions.get(sessionId);
  if (prior && (prior.phase !== "rejected" || prior.requestId === requestId)) return false;
  actions.set(sessionId, { requestId, phase: "pending" }); notify(); return true;
}
export function markSummaryRecoveryUncertain(sessionId: string, requestId: string) {
  const action = actions.get(sessionId);
  if (action?.requestId === requestId && action.phase === "pending") {
    actions.set(sessionId, { requestId, phase: "uncertain" }); notify();
  }
}
export function reconcileSummaryRecovery(sessionId: string, receipt: string | null | undefined) {
  const action = actions.get(sessionId);
  if (receipt && action?.requestId === receipt && action.phase !== "accepted") {
    actions.set(sessionId, { requestId: receipt, phase: "accepted" }); notify();
  }
}
export function applySummaryRecoveryReply(frame: Frame) {
  if (frame.cmd !== "post_job_retry" || frame.kind !== "summary" || typeof frame.session_id !== "string") return;
  const action = actions.get(frame.session_id);
  if (!action || frame.request_id !== action.requestId || !["pending", "uncertain"].includes(action.phase)) return;
  if (frame.type === "ack") actions.set(frame.session_id, { ...action, phase: "accepted" });
  else if (frame.type === "error" && frame.code === "post_job_retry_rejected") actions.set(frame.session_id,
    { ...action, phase: "rejected", unavailable: frame.error === "saved recording identity unavailable for summary recovery" });
  else return;
  notify();
}
