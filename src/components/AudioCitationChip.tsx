import { useEffect, useId, useRef, useState } from "react";
import { readSessionAudio, type CitationAudioRange } from "../lib/services";
import { uiText } from "../lib/uiLanguage";
import type { UiLanguage } from "../types";

type Playback = "loading" | "playing" | "manual" | "unavailable";

export function AudioCitationChip({
  sessionId, utteranceId, range: { channel, startSeconds, endSeconds }, language, expanded, onToggle, quote,
}: {
  sessionId: string;
  utteranceId: string;
  range: CitationAudioRange;
  language: UiLanguage;
  expanded: boolean;
  onToggle: () => void;
  quote?: { original: string; translation?: string; speaker?: string };
}) {
  const quoteId = useId();
  const playerRef = useRef<HTMLAudioElement>(null);
  const [playback, setPlayback] = useState<Playback>("loading");
  const t = (en: string, ko: string) => uiText(language, en, ko);
  const time = [
    Math.floor(startSeconds / 60),
    Math.floor(startSeconds % 60),
  ].map((part) => String(part).padStart(2, "0")).join(":");

  useEffect(() => {
    const player = playerRef.current;
    if (!expanded || !player) return;
    let cancelled = false;
    let url: string | null = null;
    setPlayback("loading");
    void (async () => {
      try {
        const clip = await readSessionAudio(sessionId, `citation-audio/${utteranceId}.wav`, {
          channel, startSeconds, endSeconds,
        });
        if (cancelled) return;
        if (!clip) {
          setPlayback("unavailable");
          return;
        }
        url = URL.createObjectURL(clip);
        player.src = url;
        try {
          await player.play();
          if (!cancelled) setPlayback((current) => current === "unavailable" ? current : "playing");
        } catch (error) {
          if (cancelled) return;
          setPlayback(error instanceof DOMException && error.name === "NotAllowedError" ? "manual" : "unavailable");
        }
      } catch {
        if (!cancelled) setPlayback("unavailable");
      }
    })();
    return () => {
      cancelled = true;
      if (url) {
        player.pause();
        player.removeAttribute("src");
        URL.revokeObjectURL(url);
      }
    };
  }, [channel, endSeconds, expanded, sessionId, startSeconds, utteranceId]);

  return (
    <>
      <span className="group relative inline-flex">
        <button
          type="button"
          aria-expanded={expanded}
          aria-describedby={quote ? quoteId : undefined}
          aria-label={expanded ? t(`Close cited audio at ${time}`, `${time} 인용 오디오 닫기`)
            : t(`Play cited audio at ${time}`, `${time} 인용 오디오 재생`)}
          className="rounded bg-white/10 px-1.5 py-0.5 text-white/85 hover:bg-white/20"
          onClick={onToggle}
        >
          [{time}]
        </button>
        {quote && (
          <span
            id={quoteId}
            role="tooltip"
            className="pointer-events-none absolute left-0 top-full z-10 hidden w-64 max-w-[calc(100vw-3rem)] rounded border border-white/15 bg-black p-2 text-left text-xs text-white/90 group-hover:block group-focus-within:block"
          >
            {quote.speaker && <span className="block font-medium">{quote.speaker}</span>}
            <span className="block">{quote.original}</span>
            {quote.translation && quote.translation !== quote.original && (
              <span className="block text-white/70">{quote.translation}</span>
            )}
          </span>
        )}
      </span>
      {expanded && (
        <div className="w-full">
          {playback === "loading" && <span role="status">{t("Loading cited audio…", "인용 오디오 불러오는 중…")}</span>}
          {playback === "manual" && <span role="status">{t("Press Play to listen.", "재생 버튼을 누르세요.")}</span>}
          {playback === "unavailable" && <span role="status">{t("Cited audio is unavailable.", "인용 오디오를 사용할 수 없습니다.")}</span>}
          <audio
            ref={playerRef}
            controls
            hidden={playback === "loading" || playback === "unavailable"}
            preload="none"
            aria-label={t("Cited audio", "인용 오디오")}
            className="max-w-full"
            onPlay={() => setPlayback("playing")}
            onError={() => setPlayback("unavailable")}
          />
        </div>
      )}
    </>
  );
}
