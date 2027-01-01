import { useEffect, useMemo, useState } from "react";
import type { SessionInfo } from "../lib/services";
import { filterSessions, sessionMetadata, sessionTitle } from "../lib/sessions";
import { useAppStore } from "../stores/appStore";
import { uiText } from "../lib/uiLanguage";

interface SessionPickerProps {
  sessions: SessionInfo[] | null | undefined;
  selectedIds: string[];
  onToggle: (id: string) => void;
  onReplace?: (ids: string[]) => void;
  label?: string;
  transcriptOnly?: boolean;
}

export function SessionPicker({
  sessions, selectedIds, onToggle, onReplace, label = "Recorded meetings", transcriptOnly = false,
}: SessionPickerProps) {
  const uiLanguage = useAppStore((s) => s.settings.uiLanguage);
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  const [query, setQuery] = useState("");
  const [age, setAge] = useState<"any" | "week" | "month">("any");
  const [loadingTimedOut, setLoadingTimedOut] = useState(false);
  const [, refreshNames] = useState(0);

  useEffect(() => {
    const refresh = () => refreshNames((value) => value + 1);
    window.addEventListener("malbit-session-names-changed", refresh);
    return () => window.removeEventListener("malbit-session-names-changed", refresh);
  }, []);

  useEffect(() => {
    if (sessions !== undefined) {
      setLoadingTimedOut(false);
      return;
    }
    const timer = window.setTimeout(() => setLoadingTimedOut(true), 8000);
    return () => window.clearTimeout(timer);
  }, [sessions]);

  const eligible = useMemo(
    () => (sessions ?? []).filter((session) => !transcriptOnly || session.has_transcript),
    [sessions, transcriptOnly],
  );
  const shown = useMemo(
    () => filterSessions(eligible, { text: query, filter: "all", age }).slice(0, 20),
    [eligible, query, age],
  );
  const selected = eligible.filter((session) => selectedIds.includes(session.name));

  return (
    <div className="rounded-lg border border-white/10 bg-black/25 p-2" role="group" aria-label={label === "Recorded meetings" ? t("Recorded meetings", "저장된 회의") : label}>
      <div className="flex flex-wrap items-center gap-1.5">
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder={t("Find a meeting…", "회의 찾기…")}
          aria-label={t("Find a recorded meeting", "저장된 회의 찾기")}
          className="min-w-40 flex-1 rounded bg-white/5 px-2 py-1.5 text-xs text-white/90 placeholder:text-white/55 focus:outline-none focus:ring-1 focus:ring-white/30"
        />
        <select value={age} onChange={(event) => setAge(event.target.value as typeof age)} aria-label={t("Meeting date", "회의 날짜")} className="rounded bg-black/40 px-2 py-1.5 text-xs text-white/75">
          <option value="any">{t("Any time", "전체 기간")}</option>
          <option value="week">{t("Past week", "지난 1주")}</option>
          <option value="month">{t("Past month", "지난 1개월")}</option>
        </select>
        {onReplace && (
          <>
            <button type="button" disabled={eligible.length === 0} onClick={() => onReplace(eligible.slice(0, 1).map((s) => s.name))} className="rounded px-2 py-1 text-xs text-white/70 enabled:hover:bg-white/10 disabled:opacity-50">{t("Latest", "최신")}</button>
            <button type="button" disabled={eligible.length === 0} onClick={() => onReplace(eligible.slice(0, 3).map((s) => s.name))} className="rounded px-2 py-1 text-xs text-white/70 enabled:hover:bg-white/10 disabled:opacity-50">{t("Last 3", "최근 3개")}</button>
            <button type="button" onClick={() => onReplace([])} className="rounded px-2 py-1 text-xs text-white/70 hover:bg-white/10">{t("Clear", "지우기")}</button>
          </>
        )}
      </div>

      {selected.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1" aria-label={uiLanguage === "ko" ? `${selected.length}개 선택됨` : `${selected.length} selected`}>
          {selected.map((session) => (
            <button key={session.name} type="button" onClick={() => onToggle(session.name)} className="rounded-full bg-white/12 px-2 py-1 text-[11px] text-white/85">
              {sessionTitle(session, uiLanguage)} ×
            </button>
          ))}
        </div>
      )}

      <div className="hud-scroll mt-2 max-h-44 overflow-y-auto">
        {sessions == null ? (
          <p className="px-1 py-2 text-xs text-white/65">{sessions === null || loadingTimedOut ? t("Recorded meetings are unavailable.", "저장된 회의를 사용할 수 없습니다.") : t("Loading recorded meetings…", "저장된 회의 불러오는 중…")}</p>
        ) : eligible.length === 0 ? (
          <p className="px-1 py-2 text-xs text-white/65">{t("No recorded meetings yet.", "아직 저장된 회의가 없습니다.")}</p>
        ) : shown.length === 0 ? (
          <p className="px-1 py-2 text-xs text-white/65">{t("No meetings match.", "일치하는 회의가 없습니다.")}</p>
        ) : shown.map((session) => {
          const picked = selectedIds.includes(session.name);
          const metadata = sessionMetadata(session, uiLanguage);
          return (
            <button key={session.name} type="button" onClick={() => onToggle(session.name)} aria-pressed={picked} className={`mb-1 block w-full rounded-md px-2 py-1.5 text-left ${picked ? "bg-white/15" : "hover:bg-white/8"}`}>
              <span className="flex items-baseline justify-between gap-2">
                <span className="min-w-0 break-words text-xs font-medium text-white/90">{sessionTitle(session, uiLanguage)}</span>
                <span className="shrink-0 text-[11px] text-white/65">{picked ? t("Selected", "선택됨") : metadata}</span>
              </span>
              {session.preview && <span className="block break-words text-[11px] text-white/65">{session.preview}</span>}
            </button>
          );
        })}
      </div>
    </div>
  );
}
