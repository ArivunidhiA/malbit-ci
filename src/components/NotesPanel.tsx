import { useCallback, useEffect, useRef, useState } from "react";
import { PanelTransition } from "./PanelTransition";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import type { SendOutcome } from "../lib/commandOutbox";
import { localizeUiDiagnostic, uiText } from "../lib/uiLanguage";
import { DeferredNoteRichEditor } from "./DeferredNoteRichEditor";
import { DeferredSavedNotesList } from "./DeferredSavedNotesList";

interface NotesPanelProps {
  /** 2026-08-07: must REPORT delivery. `flushNoteNow` may only mark the
   *  editor clean for a frame that actually went out — see notesSlice. */
  sendCommand: (data: Record<string, unknown>) => SendOutcome;
}

// P1 — the notes surface.
//
// Two behaviors here are load-bearing and easy to break with an innocent
// refactor, so they are called out:
//
// 1. IME. `onCompositionStart`/`onCompositionEnd` are wired straight to the
//    store's state machine (lib/noteEditor). While a Korean syllable is being
//    composed the textarea's value holds partial jamo (ㅎ → 하 → 한), and
//    saving any of those would persist text the user never wrote. Removing
//    these handlers would make the bug invisible in English testing and
//    obvious to every Korean user.
//
// 2. Save honesty. `saved` is only shown after the sidecar acks the append.
//    A failure shows the real reason and leaves the text in the box (P1.006).
//    Never optimistically render "saved".
export function NotesPanel({ sendCommand }: NotesPanelProps) {
  // 2026-08-06 [omitted] (L-4): selector form, not a bare `useAppStore()` — see
  // the note in stores/appStore.ts for why that matters here.
  const {
    showNotes, notes, activeNoteId, editor, noteSaveError, isRecording,
    connectionStatus,
    activeSessionId, capturePending, stopPendingSessionId, lastSealedSessionId, noteSessionId,
    switchNoteSession, retryNoteSave,
    openNote, noteInput, noteCompositionStart, noteCompositionEnd,
    hasUnsavedNote, flushNoteNow,
    uiLanguage,
  } = useAppStore(
    useShallow((s) => ({
      showNotes: s.showNotes, notes: s.notes, activeNoteId: s.activeNoteId,
      isRecording: s.isRecording,
      connectionStatus: s.connectionStatus,
      activeSessionId: s.activeSessionId, noteSessionId: s.noteSessionId,
      capturePending: s.capturePending, stopPendingSessionId: s.stopPendingSessionId,
      lastSealedSessionId: s.lastSealedSession?.sessionId,
      switchNoteSession: s.switchNoteSession,
      retryNoteSave: s.retryNoteSave,
      editor: s.editor, noteSaveError: s.noteSaveError, openNote: s.openNote,
      noteInput: s.noteInput, noteCompositionStart: s.noteCompositionStart, noteCompositionEnd: s.noteCompositionEnd,
      hasUnsavedNote: s.hasUnsavedNote, flushNoteNow: s.flushNoteNow,
      uiLanguage: s.settings.uiLanguage,
    }))
  );
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  const saveError = noteSaveError ?? (editor.saveBlocked
    ? t("Note too large — shorten it", "메모가 너무 큼 — 줄여 주세요") : null);
  const localizedSaveError = saveError
    ? localizeUiDiagnostic(uiLanguage, saveError, "메모를 저장하지 못했습니다.")
    : null;
  const timer = useRef<number | null>(null);
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);
  const agenda = !isRecording && !noteSessionId && !activeSessionId;
  const canDraftNextAgenda = !agenda && !isRecording && !activeSessionId && !capturePending && !stopPendingSessionId;
  const recentMeeting = canDraftNextAgenda && noteSessionId === lastSealedSessionId;
  const canEditMeeting = isRecording || recentMeeting;
  const canMutateNotes = canEditMeeting && connectionStatus === "connected";
  const editable = (canEditMeeting || agenda) && !editor.readOnly;

  const deleteNote = (noteId: string) => {
    if (!canMutateNotes) return;
    const outcome = sendCommand({
      type: "note_event",
      kind: "note_deleted",
      ...(noteSessionId ? { session_id: noteSessionId } : {}),
      payload: { note_id: noteId },
    });
    // A disconnect can race the enabled render. Keep the confirmation and its
    // note id intact unless this exact mutation reached the active session.
    if (outcome === "sent") setPendingDeleteId(null);
  };

  // END_OF_MEETING_UX §7: this is now a thin wrapper — flushNoteNow (in
  // notesSlice) is the one implementation, also called from
  // HUD.handleStopRecording so a Stop press flushes unsaved text even if
  // this panel isn't mounted.
  const flush = useCallback(
    (force: boolean) => flushNoteNow(sendCommand, force),
    [sendCommand, flushNoteNow],
  );
  useEffect(() => () => flush(true), [flush]);

  // Debounce tick. Deliberately a poll rather than a per-keystroke timeout:
  // the state machine already knows whether a save is due, and polling keeps
  // the "first unsaved change" deadline honest even while the user keeps
  // typing (a reset-on-every-keystroke timer would postpone saving forever).
  useEffect(() => {
    if (!showNotes) return;
    timer.current = window.setInterval(() => flush(false), 200);
    return () => {
      if (timer.current !== null) window.clearInterval(timer.current);
    };
  }, [showNotes, flush]);

  // Closing the panel or stopping must not strand unsaved text.
  useEffect(() => {
    if (!showNotes) flush(true);
  }, [showNotes, flush, noteSessionId]);

  useEffect(() => {
    if (showNotes && canEditMeeting) sendCommand({
      type: "notes_read", ...(noteSessionId ? { session_id: noteSessionId } : {}),
    });
  }, [showNotes, canEditMeeting, noteSessionId, sendCommand]);

  const visible = notes.filter((n) => !n.deleted);

  return (
    <PanelTransition motion="rise">
      {showNotes && (
        <div
          data-malbit-e2e-panel="notes"
      key="notes"
      className="no-drag hud-scroll relative flex min-h-0 flex-col overflow-y-auto border-t border-white/10 bg-black px-5 py-3"
      style={{ maxHeight: "50vh" }}
    >
      <div className="mb-2 flex items-center justify-between">
        <label className="type-label text-[10px] text-white/40">{t("Notes", "메모")}</label>
        <div className="text-right text-[10px] text-white/40">
          {saveError
            ? <div role="alert" aria-atomic="true" className="text-accent-alert">
                {t("Not saved", "저장되지 않음")} <span className="text-white/70">— {localizedSaveError?.summary}</span>
              </div>
            : agenda ? t("Agenda for the next meeting", "다음 회의 안건")
            : hasUnsavedNote() ? t("Saving…", "저장 중…") : t("Saved", "저장됨")}
        </div>
      </div>

      {noteSaveError && hasUnsavedNote() && (
        <button type="button" disabled={connectionStatus !== "connected" || editor.composing || editor.saveBlocked}
          onClick={() => retryNoteSave(sendCommand)}
          className="mb-2 self-start rounded px-2 py-1 text-xs text-white/80 hover:bg-white/10 disabled:opacity-40">
          {t("Retry save", "다시 저장")}
        </button>
      )}
      {activeSessionId && noteSessionId && activeSessionId !== noteSessionId && (
        <div className="mb-2 text-xs text-white/70">
          {t("Notes from an earlier meeting", "이전 회의 메모")}
          <button type="button" onClick={() => switchNoteSession(activeSessionId)}
            className="ml-2 rounded px-2 py-1 hover:bg-white/10">
            {t("Return to current meeting", "현재 회의로 돌아가기")}
          </button>
        </div>
      )}
      {editor.readOnly && <p role="status" className="mb-2 text-xs text-accent-warn">
        {t("Read-only note", "읽기 전용 메모")}
      </p>}
      <div data-may-scroll className="hud-scroll max-h-[30vh] shrink-0 overflow-y-auto p-px">
      {editor.readOnly ? <textarea
        key={editor.documentKey}
        value={editor.value}
        aria-label={t("Meeting notes", "회의 메모")}
        onChange={(e) => noteInput(e.target.value, Date.now(), noteSessionId, undefined, editor.documentKey)}
        onCompositionStart={() => noteCompositionStart(noteSessionId, editor.documentKey)}
        onCompositionEnd={(e) =>
          noteCompositionEnd((e.target as HTMLTextAreaElement).value, Date.now(), noteSessionId, undefined, editor.documentKey)}
        onBlur={() => flush(true)}
        readOnly={editor.readOnly}
        disabled={!editable && !editor.readOnly}
        placeholder={editable
          ? t("Type a note…", "메모 입력…")
          : t("Start a meeting first", "먼저 회의를 시작하세요")}
        rows={4}
        className="w-full resize-none rounded bg-white/5 px-2 py-1.5 text-xs text-white/90 placeholder:text-white/30 focus:outline-none focus:ring-1 focus:ring-white/20 disabled:cursor-not-allowed disabled:opacity-55"
      /> : <DeferredNoteRichEditor
        key={editor.documentKey}
        state={editor} enabled={editable}
        label={t("Meeting notes", "회의 메모")} t={t}
        onInput={(body, rich) => noteInput(body, Date.now(), noteSessionId, rich, editor.documentKey)}
        onCompositionStart={() => noteCompositionStart(noteSessionId, editor.documentKey)}
        onCompositionEnd={(body, rich) => noteCompositionEnd(body, Date.now(), noteSessionId, rich, editor.documentKey)}
        onBlur={() => flush(true)}
      />}
      </div>

      {visible.length > 0 && (
        <div data-may-scroll className="hud-scroll min-h-[4rem] overflow-y-auto">
        <DeferredSavedNotesList notes={visible} activeNoteId={activeNoteId} canMutate={canMutateNotes}
          pendingDeleteId={pendingDeleteId} uiLanguage={uiLanguage} onPendingDelete={setPendingDeleteId}
          onDelete={deleteNote}
          onOpen={(note) => openNote(note.note_id, note.body, note.rich_body,
            note.rich_body_read_only || ("rich_body" in note && note.rich_body === undefined))}
          onVisibility={(note) => sendCommand({
            type: "note_event", kind: "note_visibility_changed",
            ...(noteSessionId ? { session_id: noteSessionId } : {}),
            payload: { note_id: note.note_id, visibility: note.visibility === "shared" ? "personal" : "shared" },
          })}
        />
        </div>
      )}
    </div>
      )}
    </PanelTransition>
  );
}
