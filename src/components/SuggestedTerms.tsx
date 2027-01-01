import { useEffect, useState } from "react";
import { useAppStore } from "../stores/appStore";
import { uiText } from "../lib/uiLanguage";
import type { SendOutcome } from "../lib/commandOutbox";
import { nextActionRequestId } from "../lib/actionRequestId";

const WRITE_ACK_TIMEOUT_MS = 10_000;

type Receipt = { requestId: string; command: "dictionary_term" | "glossary_term" };

/**
 * Terms the user corrected during a meeting, offered here instead of as a popup
 * over the live transcript. Add saves both lessons exactly as the old prompt
 * did: stop mishearing it (dictionary_term) and stop translating it
 * (glossary_term). Skip just forgets it.
 */
export function SuggestedTerms({
  sendCommand,
}: {
  sendCommand: (data: Record<string, unknown>) => SendOutcome;
}) {
  const suggested = useAppStore((s) => s.suggestedTerms);
  const remove = useAppStore((s) => s.removeSuggestedTerm);
  const replies = useAppStore((s) => s.termWriteReplies);
  const connected = useAppStore((s) => s.connectionStatus === "connected");
  const language = useAppStore((s) => s.settings.uiLanguage);
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const [pending, setPending] = useState<{ id: number; receipts: Receipt[]; asName: boolean } | null>(null);
  const [unconfirmed, setUnconfirmed] = useState<number | null>(null);

  useEffect(() => {
    if (!pending) return;
    const matched = pending.receipts.map(({ requestId, command }) =>
      replies.find((reply) => reply.requestId === requestId && reply.command === command));
    if (matched.some((reply) => reply && !reply.ok)) {
      setPending(null);
    } else if (matched.every((reply) => reply?.ok)) {
      if (!pending.asName || matched.some((reply) => reply?.properNoun)) {
        setUnconfirmed(null);
        remove(pending.id);
      }
      setPending(null);
    }
  }, [pending, replies, remove]);

  useEffect(() => {
    if (!pending) return;
    const timer = window.setTimeout(() => setPending(null), WRITE_ACK_TIMEOUT_MS);
    return () => window.clearTimeout(timer);
  }, [pending]);

  if (suggested.length === 0) return null;

  const add = (item: { id: number; term: string; heard?: string }, asName = false) => {
    if (!connected || pending) return;
    setUnconfirmed(asName ? item.id : null);
    const receipts: Receipt[] = [];
    if (item.heard) {
      const requestId = nextActionRequestId("dictionary-term");
      if (sendCommand({
        type: "dictionary_term", request_id: requestId, heard: item.heard, correct: item.term,
        ...(asName ? { proper_noun: true } : {}),
      }) !== "sent") return;
      receipts.push({ requestId, command: "dictionary_term" });
    }
    const requestId = nextActionRequestId("glossary-term");
    if (sendCommand({ type: "glossary_term", request_id: requestId, term: item.term }) !== "sent") return;
    receipts.push({ requestId, command: "glossary_term" });
    setPending({ id: item.id, receipts, asName });
  };

  return (
    <section className="mt-3" aria-label={t("Suggested terms", "추천 용어")}>
      <h4 className="type-label text-[10px] text-white/50">{t("Suggested terms", "추천 용어")}</h4>
      {!connected && (
        <p role="status" className="mt-1 text-xs text-white/70">
          {t("Reconnect Malbit to save suggested terms.", "추천 용어를 저장하려면 Malbit을 다시 연결하세요.")}
        </p>
      )}
      <ul className="mt-1 space-y-1">
        {suggested.map((item) => (
          <li key={item.id} className="flex flex-wrap items-center gap-2 rounded bg-white/[0.03] px-2 py-1 text-xs">
            <span className="min-w-0 flex-1 break-words text-white/80">
              {item.term}
              {item.heard && <span className="ml-1 text-[10px] text-white/40">← {item.heard}</span>}
            </span>
            <button
              type="button"
              disabled={!connected || pending !== null}
              onClick={() => add(item)}
              title={!connected ? t("Reconnect Malbit to add this term", "이 용어를 추가하려면 Malbit을 다시 연결하세요") : undefined}
              aria-label={t(`Add ${item.term}`, `${item.term} 추가`)}
              className="glass-button px-2 py-0.5 text-[11px] disabled:cursor-not-allowed disabled:opacity-40"
            >
              {pending?.id === item.id && !pending.asName ? t("Saving…", "저장 중…") : t("Add", "추가")}
            </button>
            {item.heard && (
              <button
                type="button"
                disabled={!connected || pending !== null}
                onClick={() => add(item, true)}
                aria-label={t(`Save ${item.term} as a name`, `${item.term} 이름으로 저장`)}
                title={t("Automatically correct this spelling in captions, dictation and minutes", "자막, 받아쓰기 및 회의록에서 이 이름의 철자를 자동으로 수정합니다")}
                className="glass-button px-2 py-0.5 text-[11px] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {pending?.id === item.id && pending.asName ? t("Saving…", "저장 중…") : t("Save as name", "이름으로 저장")}
              </button>
            )}
            {unconfirmed === item.id && !pending && (
              <span role="alert">{t("Name correction was not confirmed", "이름 수정이 확인되지 않았습니다")}</span>
            )}
            <button
              type="button"
              disabled={pending?.id === item.id}
              onClick={() => remove(item.id)}
              aria-label={t(`Skip ${item.term}`, `${item.term} 건너뛰기`)}
              className="px-1 text-[11px] text-white/50 hover:text-white/80 disabled:opacity-40"
            >
              {t("Skip", "건너뛰기")}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
