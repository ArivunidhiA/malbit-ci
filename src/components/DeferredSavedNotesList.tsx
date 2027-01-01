import { useEffect, useState } from "react";
import type { SavedNotesList, SavedNotesListProps } from "./SavedNotesList";
import { uiText } from "../lib/uiLanguage";

let loadedList: typeof SavedNotesList | undefined;

/** Only saved-note presentation waits; the editor and save controller stay eager. */
export function DeferredSavedNotesList(props: SavedNotesListProps) {
  const [List, setList] = useState(() => loadedList);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (List) return;
    let active = true;
    import("./SavedNotesList").then((module) => {
      loadedList = module.SavedNotesList;
      if (active) setList(() => module.SavedNotesList);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [List, attempt]);
  if (List) return <List {...props} />;
  const t = (english: string, korean: string) => uiText(props.uiLanguage, english, korean);
  return <div className="mt-3 text-xs text-white/70">
    <p role={failed ? "alert" : "status"} aria-live="polite">{failed
      ? t("Notes unavailable", "메모를 사용할 수 없음")
      : t("Loading saved notes…", "저장된 메모 불러오는 중…")}</p>
    {props.notes.map((note) => <p key={note.note_id} className="mt-1 whitespace-pre-wrap">{note.body}</p>)}
    {failed && <button type="button" className="glass-button mt-1 px-2 py-1"
      onClick={() => { setFailed(false); setAttempt((value) => value + 1); }}>
      {t("Retry saved notes", "저장된 메모 다시 시도")}
    </button>}
  </div>;
}
