import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { useAppStore } from "../stores/appStore";
import { buildCorrection, sideText, type CorrectionSide } from "../lib/liveCorrection";
import { nextActionRequestId } from "../lib/actionRequestId";
import { uiText } from "../lib/uiLanguage";
import type { TranscriptChunk, UiLanguage } from "../types";
import type { SendCommand } from "./TranscriptRow";

/**
 * 2026-08-06 audit (F-4): the correction flywheel's intake.
 *
 * The moat is the terminology engine, and until now improving it meant the
 * owner opening a JSON file in an editor and restarting the sidecar
 * mid-workday — a flywheel that never spins. This is the in-meeting end of it.
 *
 * Three decisions the HUD context forces, and why:
 *
 *  * The card renders BELOW its row, in normal flow — never a floating
 *    overlay. A popover over a scrolling caption covers the thing the room is
 *    reading; pushing the rows below it down does not. Auto-follow is
 *    suspended for as long as it is open (see the scroll effect), so the line
 *    being corrected cannot slide out from under the cursor mid-edit.
 *  * There is no Enter-to-submit and no keyboard shortcut that opens this.
 *    The trigger is a row button that stays invisible until the row is
 *    deliberately hovered or focused, and the commit button stays disabled
 *    until the edit provably changes something. A stray keypress during a
 *    meeting cannot write a permanent glossary entry.
 *  * 2026-08-08 (owner report): ONE button, not two.
 *
 *    "Just this line" vs "Always" asked the user to classify their own fix
 *    before it would be recorded — a taxonomy lesson in the middle of a
 *    meeting, and the owner's report is that this kind of thing is exactly
 *    what he cannot act on. The Wispr-Flow behaviour he described is the
 *    inverse: fix it, the fix lands, and THEN the app quietly asks whether to
 *    remember the term. So "Fix" records the correction unconditionally, and
 *    a term-shaped replacement raises `offerTerm` — a pill above the footer
 *    (TermPrompt), never a decision standing between the user and the fix.
 */
export function LiveCorrectionCard({
  chunk,
  sendCommand,
  onClose,
  uiLanguage = "en",
}: {
  chunk: TranscriptChunk;
  sendCommand: SendCommand;
  onClose: () => void;
  uiLanguage?: UiLanguage;
}) {
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  const [side, setSide] = useState<CorrectionSide>("heard");
  const [drafts, setDrafts] = useState(() => ({
    heard: { wrong: chunk.original, right: chunk.original },
    translated: { wrong: chunk.translation, right: chunk.translation },
  }));
  const { wrong, right } = drafts[side];
  const [selectedPhrase, setSelectedPhrase] = useState<{ side: CorrectionSide; text: string } | null>(null);
  const selectedSourcePhrase = selectedPhrase?.side === side && sideText(chunk, side).includes(selectedPhrase.text)
    ? selectedPhrase.text : null;
  const [focusRevision, setFocusRevision] = useState(0);
  const replacementInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    replacementInput.current?.focus();
    replacementInput.current?.select();
  }, [side, focusRevision]);
  const offerTerm = useAppStore((s) => s.offerTerm);
  const canSend = useAppStore((s) => s.connectionStatus === "connected");
  const correctionReplies = useAppStore((s) => s.correctionReplies);
  const [pending, setPending] = useState<{
    requestId: string;
    sessionId: string;
    utteranceId: string;
    outcome: "sent" | "held";
    right: string;
    wrong: string;
    side: CorrectionSide;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const correction = buildCorrection(chunk, side, wrong, right);

  const send = () => {
    if (!correction || !canSend || !chunk.sessionId || pending) return;
    const requestId = nextActionRequestId("correction");
    const outcome = sendCommand({
      type: "correction",
      request_id: requestId,
      session_id: chunk.sessionId,
      ...correction,
    });
    if (outcome !== "sent" && outcome !== "held") {
      setError(t("Correction was not sent — try again", "수정 내용이 전송되지 않았습니다. 다시 시도하세요"));
      return;
    }
    setError(null);
    setPending({
      requestId,
      sessionId: chunk.sessionId,
      utteranceId: correction.utt_id,
      outcome,
      right,
      wrong,
      side,
    });
  };

  useEffect(() => {
    if (!pending) return;
    const reply = correctionReplies.find((item) =>
      item.requestId === pending.requestId
      && item.sessionId === pending.sessionId
      && item.utteranceId === pending.utteranceId
    );
    if (!reply) return;
    if (!reply.ok) {
      setPending(null);
      setError(reply.error ?? t("Correction could not be saved — try again", "수정 내용을 저장하지 못했습니다. 다시 시도하세요"));
      return;
    }
    // Learning is offered only after the exact durable correction receipt.
    offerTerm(pending.right, pending.side === "heard" ? pending.wrong : undefined);
    onClose();
  }, [correctionReplies, offerTerm, onClose, pending, uiLanguage]);

  useEffect(() => {
    if (!pending || pending.outcome !== "sent") return;
    const requestId = pending.requestId;
    const timer = window.setTimeout(() => {
      setPending((current) => current?.requestId === requestId ? null : current);
      setError(uiText(
        uiLanguage,
        "Save could not be confirmed — try again",
        "저장을 확인하지 못했습니다. 다시 시도하세요",
      ));
    }, 10_000);
    return () => window.clearTimeout(timer);
  }, [pending, uiLanguage]);

  const inputClass =
    "min-w-0 flex-1 rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[12px] text-white/85 placeholder:text-white/40 focus:outline-none focus-visible:ring-1 focus-visible:ring-white/40";

  return (
    <div
      className="no-drag mt-1 rounded border border-white/10 bg-white/[0.03] px-2 py-1.5"
      role="group"
      aria-label={t("Fix this line", "이 문장 수정")}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          // Stop here: Escape is also the HUD's global dismiss.
          e.stopPropagation();
          onClose();
        }
      }}
    >
      <div className="flex items-center gap-1.5">
        {(["heard", "translated"] as const).map((option) => (
          <button
            key={option}
            type="button"
            onClick={() => setSide(option)}
            disabled={pending !== null}
            aria-pressed={side === option}
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
              side === option
                ? "bg-white/15 text-white/90"
                : "text-white/40 hover:text-white/70"
            }`}
          >
            {option === "heard" ? t("Heard", "들은 내용") : t("Translated", "번역")}
          </button>
        ))}
        <button
          type="button"
          onClick={onClose}
          disabled={pending !== null}
          title={t("Cancel (Esc)", "취소 (Esc)")}
          aria-label={t("Cancel correction", "수정 취소")}
          className="icon-button ml-auto text-white/30 transition-colors hover:text-white/70"
        >
          <X size={11} />
        </button>
      </div>

      <div className="mt-1 flex items-center gap-1.5">
        <input
          type="text"
          value={wrong}
          onChange={(e) => {
            setSelectedPhrase(null);
            setDrafts((current) => ({
              ...current, [side]: { ...current[side], wrong: e.target.value },
            }));
          }}
          onSelect={(e) => {
            const input = e.currentTarget;
            const text = input.value.slice(input.selectionStart ?? 0, input.selectionEnd ?? 0);
            setSelectedPhrase(text.trim() && sideText(chunk, side).includes(text) ? { side, text } : null);
          }}
          placeholder={t("what it said", "표시된 내용")}
          aria-label={t("What it said", "표시된 내용")}
          spellCheck={false}
          disabled={pending !== null}
          className={inputClass}
        />
        {/* Decorative, but held to the same 9-11px contrast floor as
            informative micro-text (audit UI-03) rather than allowlisted —
            the allowlist is keyed by line number and goes stale the moment
            anything above it moves. */}
        <span aria-hidden className="shrink-0 text-[11px] text-white/40">
          →
        </span>
        <input
          ref={replacementInput}
          type="text"
          value={right}
          onChange={(e) => setDrafts((current) => ({
            ...current, [side]: { ...current[side], right: e.target.value },
          }))}
          placeholder={t("what it should say", "수정할 내용")}
          aria-label={t("What it should say", "수정할 내용")}
          spellCheck={false}
          disabled={pending !== null}
          className={inputClass}
        />
      </div>

      <div className="mt-1 flex items-center gap-1.5">
        <button
          type="button"
          disabled={pending !== null || !selectedSourcePhrase}
          onClick={() => {
            if (!selectedSourcePhrase || pending) return;
            const text = selectedSourcePhrase;
            setDrafts((current) => ({ ...current, [side]: { wrong: text, right: text } }));
            setSelectedPhrase(null);
            setFocusRevision((revision) => revision + 1);
          }}
          className="rounded px-2 py-0.5 text-[11px] text-white/80 hover:bg-white/10 disabled:opacity-35"
        >
          {t("Use selected phrase", "선택한 구문 사용")}
        </button>
        <button
          type="button"
          onClick={send}
          disabled={correction === null || !canSend || !chunk.sessionId || pending !== null}
          title={
            !canSend
              ? t("Reconnect Malbit before correcting this line", "이 문장을 수정하려면 Malbit을 다시 연결하세요")
              : !chunk.sessionId
              ? t("This line has no verified meeting identity", "이 문장의 확인된 회의 ID가 없습니다")
              : chunk.uid != null
              ? t("Correct this line", "이 문장 수정")
              : t("Can't fix this line", "이 문장은 수정할 수 없음")
          }
          className="rounded bg-white/15 px-2 py-0.5 text-[11px] font-medium text-white transition-colors hover:bg-white/25 disabled:cursor-not-allowed disabled:opacity-35"
        >
          {pending?.outcome === "held"
            ? t("Waiting to reconnect…", "재연결 대기 중…")
            : pending
              ? t("Saving…", "저장 중…")
              : t("Fix", "수정")}
        </button>
        {error && <span role="alert" className="text-[10px] text-accent-alert">{error}</span>}
      </div>
    </div>
  );
}
