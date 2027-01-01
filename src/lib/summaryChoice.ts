import type { UiLanguage } from "../types";
import { uiText } from "./uiLanguage";

export function summaryChoiceBlockedReason(status: unknown, language: UiLanguage): string | null {
  if (typeof status === "string" && ["complete", "failed", "disabled"].includes(status)) return null;
  return typeof status === "string" && ["queued", "blocked", "running", "deferred"].includes(status)
    ? uiText(language, "Wait for the summary", "요약을 기다리세요")
    : uiText(language, "Summary unavailable — reconnect", "요약을 사용할 수 없음 — 다시 연결하세요");
}
