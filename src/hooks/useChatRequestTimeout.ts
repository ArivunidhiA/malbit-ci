import { useEffect } from "react";
import { useAppStore } from "../stores/appStore";
import { uiText } from "../lib/uiLanguage";
import type { SendOutcome } from "../lib/commandOutbox";

/** Request lifetime belongs to the HUD, including while Chat is unmounted. */
export function useChatRequestTimeout(sendCommand: (data: Record<string, unknown>) => SendOutcome) {
  const pending = useAppStore((s) => s.chatPending);
  const requestId = useAppStore((s) => s.chatRequestId);
  const startedAt = useAppStore((s) => s.chatRequestStartedAt);
  useEffect(() => {
    if (!pending || !requestId || startedAt === null) return;
    // Preserve the existing four-minute budget, including local queue time.
    const timer = window.setTimeout(() => {
      const state = useAppStore.getState();
      if (!state.chatPending || state.chatRequestId !== requestId || state.chatRequestStartedAt !== startedAt) return;
      const outcome = sendCommand({ type: "chat_cancel", request_id: requestId });
      state.chatFailed(outcome === "sent"
        ? uiText(state.settings.uiLanguage, "The answer took too long. Try again.", "답변 시간이 너무 오래 걸렸습니다. 다시 시도하세요.")
        : uiText(state.settings.uiLanguage,
          "Answer timed out — reconnect",
          "답변 시간 초과 — 다시 연결하세요"),
      false, requestId);
    }, Math.max(0, 240_000 - (performance.now() - startedAt)));
    return () => window.clearTimeout(timer);
  }, [pending, requestId, startedAt, sendCommand]);
}
