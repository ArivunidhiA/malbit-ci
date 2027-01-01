import { useEffect, useRef, useState, type ComponentProps } from "react";
import type { LiveCorrectionCard } from "./LiveCorrectionCard";
import { uiText } from "../lib/uiLanguage";

type Props = ComponentProps<typeof LiveCorrectionCard>;
type CardComponent = typeof LiveCorrectionCard;
let loadedCard: CardComponent | undefined;

/** Mounted only by the user's Fix action; the transcript context stays eager. */
export function DeferredCorrectionCard(props: Props) {
  const openedLine = useRef({ sessionId: props.chunk.sessionId, uid: props.chunk.uid, id: props.chunk.id });
  const sameLine = openedLine.current.sessionId === props.chunk.sessionId
    && openedLine.current.uid === props.chunk.uid && openedLine.current.id === props.chunk.id;
  const [Card, setCard] = useState<CardComponent | undefined>(() => loadedCard);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!sameLine) props.onClose();
  }, [sameLine, props.onClose]);
  useEffect(() => {
    if (Card || !sameLine) return;
    let active = true;
    import("./LiveCorrectionCard").then((module) => {
      loadedCard = module.LiveCorrectionCard;
      if (active) setCard(() => module.LiveCorrectionCard);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [Card, attempt, sameLine]);
  if (!sameLine) return null;
  if (Card) return <Card {...props} />;
  const t = (english: string, korean: string) => uiText(props.uiLanguage ?? "en", english, korean);
  return <div role="group" aria-label={t("Fix this line", "이 문장 수정")}
    className="no-drag mt-1 rounded border border-white/10 px-2 py-1.5 text-xs text-white/70"
    onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); props.onClose(); } }}>
    <p role={failed ? "alert" : "status"} aria-live="polite">
      {failed ? t("Correction unavailable", "수정을 사용할 수 없음")
        : t("Loading correction form…", "수정 양식 불러오는 중…")}
    </p>
    {failed && <button type="button" className="icon-button mt-1 px-2"
      onClick={() => { setFailed(false); setAttempt((value) => value + 1); }}>
      {t("Retry correction form", "수정 양식 다시 시도")}
    </button>}
    <button type="button" className="icon-button mt-1 px-2" onClick={props.onClose}>
      {t("Cancel correction", "수정 취소")}
    </button>
  </div>;
}
