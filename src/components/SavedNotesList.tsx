import type { NoteView } from "../stores/slices/notesSlice";
import type { UiLanguage } from "../types";
import { uiText } from "../lib/uiLanguage";

export interface SavedNotesListProps {
  notes: NoteView[];
  activeNoteId: string | null;
  canMutate: boolean;
  pendingDeleteId: string | null;
  uiLanguage: UiLanguage;
  onOpen: (note: NoteView) => void;
  onVisibility: (note: NoteView) => void;
  onDelete: (noteId: string) => void;
  onPendingDelete: (noteId: string | null) => void;
}

export function SavedNotesList({ notes, activeNoteId, canMutate, pendingDeleteId, uiLanguage,
  onOpen, onVisibility, onDelete, onPendingDelete }: SavedNotesListProps) {
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  return <div className="mt-3 flex flex-col gap-1.5">
    {notes.map((note) => (
      <div key={note.note_id} className={`flex items-start gap-2 rounded px-2 py-1 text-xs ${
        note.note_id === activeNoteId ? "bg-white/10" : "bg-white/5"
      }`}>
        <button type="button" onClick={() => onOpen(note)} className="flex-1 text-left text-white/80">
          {note.body.slice(0, 120) || <em className="text-white/40">{t("empty", "비어 있음")}</em>}
          {note.pins.some((p) => p.stale) && <span className="ml-1 text-[10px] text-accent-warn">
            · {t("evidence stale", "근거가 오래됨")}
          </span>}
        </button>
        <button type="button" title={note.visibility === "shared"
          ? t("Shared — included in exports", "공유 — 내보내기에 포함")
          : t("Personal — not exported", "개인용 — 내보내지 않음")}
          disabled={!canMutate} onClick={() => onVisibility(note)}
          className="shrink-0 rounded px-2 py-1 text-[11px] text-white/70 hover:bg-white/10 hover:text-white disabled:cursor-not-allowed disabled:opacity-40">
          {note.visibility === "shared" ? t("Included in files", "파일에 포함") : t("Personal", "개인용")}
        </button>
        {pendingDeleteId === note.note_id ? <span className="flex shrink-0 items-center gap-1">
          <button type="button" disabled={!canMutate} onClick={() => onDelete(note.note_id)} className="rounded px-2 py-1 text-[11px] text-accent-alert hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-40">{t("Delete", "삭제")}</button>
          <button type="button" onClick={() => onPendingDelete(null)} className="rounded px-2 py-1 text-[11px] text-white/70 hover:bg-white/10">{t("Cancel", "취소")}</button>
        </span> : <button type="button" disabled={!canMutate} onClick={() => onPendingDelete(note.note_id)} className="shrink-0 rounded px-2 py-1 text-[11px] text-white/65 hover:bg-white/10 hover:text-accent-alert disabled:cursor-not-allowed disabled:opacity-40">{t("Remove", "제거")}</button>}
      </div>
    ))}
  </div>;
}
