import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import {
  DEFAULT_DEBOUNCE_MS,
  type EditorState,
  hasUnsavedChanges,
  initialState,
  onCompositionEnd,
  onCompositionStart,
  onInput,
  onSaveFailed,
  onSaved,
  shouldSave,
} from "../../lib/noteEditor";
import { lostNotice, type SendOutcome } from "../../lib/commandOutbox";
import { nextActionRequestId } from "../../lib/actionRequestId";
import { sameRichNote, type RichNote } from "../../lib/richNote";

interface NoteSaveSnapshot {
  requestId: string;
  noteId: string;
  sessionId: string;
  value: string;
  richValue?: RichNote;
  kind: "note_created" | "note_edited";
  sentAt: number;
}

const MAX_PENDING_NOTE_SAVES = 8;
const NOTE_RETRY_MS = 10_000;

interface NoteSessionDraft {
  activeNoteId: string | null;
  editor: EditorState;
  noteSaveError: string | null;
  pendingNoteSaves: NoteSaveSnapshot[];
}

function noteFrame(snapshot: NoteSaveSnapshot): Record<string, unknown> {
  return {
    type: "note_event", kind: snapshot.kind, request_id: snapshot.requestId,
    session_id: snapshot.sessionId,
    payload: { note_id: snapshot.noteId, body: snapshot.value,
      ...(snapshot.richValue ? { rich_body: snapshot.richValue } : {}) },
  };
}

// P1 — meeting notes in the HUD.
//
// lib/noteEditor owns the IME rules. The sidecar's append-only log owns durable
// state; bounded request snapshots identify exactly which text an ack saved.
// Missing replies leave text dirty and recoverable in the current editor.

export interface NoteView {
  note_id: string;
  body: string;
  rich_body?: unknown;
  rich_body_read_only?: boolean;
  visibility: "personal" | "shared";
  origin: "human" | "suggested";
  deleted: boolean;
  pins: Array<{
    pin_id: string;
    channel: string;
    audio_start: number;
    audio_end: number;
    stale: boolean;
  }>;
}

export interface NotesSlice {
  showNotes: boolean;
  notes: NoteView[];
  /** The note currently open in the editor, if any. */
  activeNoteId: string | null;
  editor: EditorState;
  /** Set when the last save attempt failed, so the UI can say so honestly. */
  noteSaveError: string | null;
  noteSessionId: string | null;
  noteSessionRecovered: boolean;
  pendingNoteSaves: NoteSaveSnapshot[];
  noteSessionDrafts: Record<string, NoteSessionDraft>;
  switchNoteSession: (sessionId: string | null, recovered?: boolean) => void;
  draftNextAgenda: () => void;
  retryNoteSave: (sendCommand: (data: Record<string, unknown>) => SendOutcome) => void;
  applyNoteSaveReply: (reply: Record<string, unknown>) => void;

  setShowNotes: (show: boolean) => void;
  setNotes: (notes: NoteView[]) => void;
  openNote: (noteId: string | null, body: string, rich?: unknown, readOnly?: boolean) => void;
  noteInput: (value: string, now: number, sessionId?: string | null, rich?: RichNote, documentKey?: number) => void;
  noteCompositionStart: (sessionId?: string | null, documentKey?: number) => void;
  noteCompositionEnd: (value: string, now: number, sessionId?: string | null, rich?: RichNote, documentKey?: number) => void;
  /** Returns the text to persist, or null if nothing should be written yet. */
  takeNoteSave: (now: number, force?: boolean) => string | null;
  noteSaveSucceeded: (value: string) => void;
  noteSaveFailed: (message: string, now: number) => void;
  hasUnsavedNote: () => boolean;
  /** END_OF_MEETING_UX §7: the same immediate flush NotesPanel does on
   * close/unmount (`force=true`) or its 200ms debounce tick (`force=false`),
   * lifted into the store so HUD.handleStopRecording can flush unsaved text
   * BEFORE sending "stop" without NotesPanel needing to be mounted. One
   * implementation, two callers.
   *
   * 2026-08-07: `sendCommand` must REPORT what happened to the frame. It used
   * to be `=> void`, which is why the bug below could exist at all — the only
   * honest way to decide whether the editor may be marked clean is to know
   * whether the note actually went out. */
  flushNoteNow: (
    sendCommand: (data: Record<string, unknown>) => SendOutcome,
    force?: boolean,
  ) => void;
}

export const createNotesSlice: StateCreator<AppState, [], [], NotesSlice> = (
  set,
  get,
) => ({
  showNotes: false,
  notes: [],
  activeNoteId: null,
  editor: initialState(""),
  noteSaveError: null,
  noteSessionId: null,
  noteSessionRecovered: false,
  pendingNoteSaves: [],
  noteSessionDrafts: {},

  switchNoteSession: (sessionId, recovered = false) => {
    const state = get();
    if (state.noteSessionId === sessionId) return;
    const unassignedAgenda = !state.noteSessionId && (hasUnsavedChanges(state.editor) || state.editor.composing);
    if (unassignedAgenda && recovered) return;
    const drafts = { ...state.noteSessionDrafts };
    if (state.noteSessionId && (state.editor.composing || hasUnsavedChanges(state.editor) || state.pendingNoteSaves.length)) {
      drafts[state.noteSessionId] = {
        activeNoteId: state.activeNoteId, editor: state.editor,
        noteSaveError: state.noteSaveError, pendingNoteSaves: state.pendingNoteSaves,
      };
    }
    const restored = sessionId ? drafts[sessionId] : undefined;
    if (sessionId) delete drafts[sessionId];
    set({
      ...(restored ?? {
        activeNoteId: null,
        editor: unassignedAgenda ? state.editor : initialState(""),
        noteSaveError: null, pendingNoteSaves: [],
      }),
      noteSessionId: sessionId,
      noteSessionRecovered: recovered,
      noteSessionDrafts: drafts,
      notes: [],
    });
  },

  draftNextAgenda: () => {
    const state = get();
    if (state.isRecording || state.capturePending || state.activeSessionId || state.stopPendingSessionId) return;
    state.switchNoteSession(null);
  },

  setShowNotes: (show) => set({ showNotes: show }),
  setNotes: (notes) => set({ notes }),

  openNote: (noteId, body, rich, readOnly = false) => {
    const state = get();
    if (noteId !== null && noteId === state.activeNoteId) return;
    if (state.editor.composing || state.hasUnsavedNote()) {
      set({ noteSaveError: "Save this note first" });
      return;
    }
    set({
      activeNoteId: noteId,
      editor: initialState(body, rich, readOnly),
      noteSaveError: null,
      noteSessionId: get().noteSessionId ?? get().activeSessionId,
      pendingNoteSaves: [],
    });
  },

  noteInput: (value, now, sessionId, rich, documentKey) =>
    set((state) => {
      const adoptedAgenda = sessionId === null && documentKey === state.editor.documentKey;
      if (sessionId !== undefined && sessionId !== state.noteSessionId && !adoptedAgenda) {
        const draft = sessionId ? state.noteSessionDrafts[sessionId] : undefined;
        if (!draft || !sessionId || (documentKey !== undefined && documentKey !== draft.editor.documentKey)) return state;
        return { noteSessionDrafts: {
          ...state.noteSessionDrafts,
          [sessionId]: { ...draft, editor: onInput(draft.editor, value, now, rich) },
        } };
      }
      if (documentKey !== undefined && documentKey !== state.editor.documentKey) return state;
      return {
        editor: onInput(state.editor, value, now, rich),
        noteSessionId: state.noteSessionId ?? state.activeSessionId,
      };
    }),

  noteCompositionStart: (sessionId, documentKey) =>
    set((state) => (sessionId !== undefined && sessionId !== state.noteSessionId
      && !(sessionId === null && documentKey === state.editor.documentKey))
      || (documentKey !== undefined && documentKey !== state.editor.documentKey)
      ? state : { editor: onCompositionStart(state.editor) }),

  noteCompositionEnd: (value, now, sessionId, rich, documentKey) =>
    set((state) => {
      const adoptedAgenda = sessionId === null && documentKey === state.editor.documentKey;
      if (sessionId !== undefined && sessionId !== state.noteSessionId && !adoptedAgenda) {
        const draft = sessionId ? state.noteSessionDrafts[sessionId] : undefined;
        if (!draft || !sessionId || (documentKey !== undefined && documentKey !== draft.editor.documentKey)) return state;
        return { noteSessionDrafts: {
          ...state.noteSessionDrafts,
          [sessionId]: { ...draft, editor: onCompositionEnd(draft.editor, value, now, rich) },
        } };
      }
      if (documentKey !== undefined && documentKey !== state.editor.documentKey) return state;
      return { editor: onCompositionEnd(state.editor, value, now, rich) };
    }),

  takeNoteSave: (now, force = false) => {
    const { editor, pendingNoteSaves } = get();
    if (editor.readOnly || editor.saveBlocked) return null;
    const latest = pendingNoteSaves[pendingNoteSaves.length - 1];
    // Reverting to the last acked text still needs a write when a different
    // snapshot is already in flight (especially before Stop/unmount).
    const comparison = latest ? { ...editor, savedValue: latest.value, savedRichValue: latest.richValue } : editor;
    if (!shouldSave(comparison, now, DEFAULT_DEBOUNCE_MS, force)) {
      if (editor.composing || !latest || now - latest.sentAt < NOTE_RETRY_MS) return null;
    }
    return editor.value;
  },

  noteSaveSucceeded: (value) =>
    set((state) => ({
      editor: onSaved(state.editor, value),
      noteSaveError: null,
    })),

  // P1.006: a failed save leaves the text dirty AND surfaces the reason. The
  // one thing we must never do is quietly mark it saved.
  noteSaveFailed: (message, now) =>
    set((state) => ({
      editor: onSaveFailed(state.editor, now),
      noteSaveError: message,
    })),

  hasUnsavedNote: () => get().pendingNoteSaves.length > 0 || hasUnsavedChanges(get().editor),

  applyNoteSaveReply: (reply) => {
    const state = get();
    const sessionId = typeof reply.session_id === "string" ? reply.session_id : "";
    const archived = state.noteSessionId !== sessionId ? state.noteSessionDrafts[sessionId] : undefined;
    const draft = archived ?? state;
    const index = draft.pendingNoteSaves.findIndex((snapshot) =>
      snapshot.requestId === reply.request_id
      && snapshot.noteId === reply.note_id
      && snapshot.sessionId === reply.session_id
      && snapshot.kind === reply.kind
    );
    // An old sidecar cannot identify the persisted snapshot. Keep the text
    // dirty rather than treating an ambiguous legacy ack as durable evidence.
    if (index < 0) return;
    const snapshot = draft.pendingNoteSaves[index];
    const current = draft.activeNoteId === snapshot.noteId
      && (archived !== undefined || (
        state.noteSessionId === snapshot.sessionId
        && (state.noteSessionRecovered || !state.activeSessionId || state.activeSessionId === snapshot.sessionId)
      ));
    // Replies for this socket follow durable append order. A newer reply
    // retires older snapshots, so reordered/duplicate delivery cannot regress
    // savedValue after a later save has already been acknowledged.
    if (!current) return;
    let next: NoteSessionDraft;
    if (reply.type === "ack") {
      next = {
        activeNoteId: draft.activeNoteId,
        editor: onSaved(draft.editor, snapshot.value, snapshot.richValue), noteSaveError: null,
        pendingNoteSaves: draft.pendingNoteSaves.slice(index + 1),
      };
    } else {
      // Keep the exact request available for idempotent retry. An error may
      // follow an uncertain fsync, so changing its id could duplicate a create.
      next = {
        activeNoteId: draft.activeNoteId,
        editor: onSaveFailed(draft.editor, Date.now()),
        noteSaveError: typeof reply.error === "string" ? reply.error : "could not save",
        pendingNoteSaves: draft.pendingNoteSaves,
      };
    }
    if (archived) {
      const drafts = { ...state.noteSessionDrafts };
      if (hasUnsavedChanges(next.editor) || next.pendingNoteSaves.length) drafts[sessionId] = next;
      else delete drafts[sessionId];
      set({ noteSessionDrafts: drafts });
    } else {
      set(next);
    }
  },

  retryNoteSave: (sendCommand) => {
    const { pendingNoteSaves, editor } = get();
    if (editor.composing || editor.readOnly || editor.saveBlocked) return;
    if (!pendingNoteSaves.length) {
      get().flushNoteNow(sendCommand, true);
      return;
    }
    const latest = pendingNoteSaves[pendingNoteSaves.length - 1];
    const create = pendingNoteSaves.find((snapshot) => snapshot.kind === "note_created");
    // Retry only the latest desired edit, plus an unconfirmed create if needed.
    // Replaying older failed edits after a newer durable edit could roll back
    // text. The store's stable idempotency keys make these exact retries safe.
    const retries = create && create !== latest ? [create, latest] : [latest];
    const now = Date.now();
    set({
      pendingNoteSaves: pendingNoteSaves.map((snapshot) =>
        retries.includes(snapshot) ? { ...snapshot, sentAt: now } : snapshot),
    });
    for (const snapshot of retries) {
      if (sendCommand(noteFrame(snapshot)) !== "sent") {
        get().noteSaveFailed(lostNotice({ type: "note_event" }), now);
        return;
      }
    }
    if (get().editor.value !== latest.value || !sameRichNote(get().editor.richValue, latest.richValue)) get().flushNoteNow(sendCommand, true);
  },

  flushNoteNow: (sendCommand, force = false) => {
    const { activeNoteId, takeNoteSave, noteSaveFailed } = get();
    let { pendingNoteSaves } = get();
    const value = takeNoteSave(Date.now(), force);
    if (value === null) return;
    const sessionId = get().noteSessionId ?? get().activeSessionId;
    if (!sessionId) {
      if (get().isRecording) noteSaveFailed("Note not saved", Date.now());
      return;
    }
    const latest = pendingNoteSaves[pendingNoteSaves.length - 1];
    if (latest && Date.now() - latest.sentAt >= NOTE_RETRY_MS) {
      noteSaveFailed("Saving note…", Date.now());
      get().retryNoteSave(sendCommand);
      // Stop may be the final caller after the panel unmounts. Re-read state
      // after a possibly synchronous retry reply, then submit newer text too.
      if (force && (get().editor.value !== latest.value || !sameRichNote(get().editor.richValue, latest.richValue))) get().flushNoteNow(sendCommand, true);
      return;
    }
    if (latest?.value === value && sameRichNote(latest.richValue, get().editor.richValue)) {
      return;
    }
    if (pendingNoteSaves.length >= MAX_PENDING_NOTE_SAVES) {
      if (!force) {
        noteSaveFailed("Note not saved", Date.now());
        return;
      }
      // A forced final save supersedes an older unacknowledged edit. Keep an
      // unconfirmed create, but retire one obsolete edit correlation so the
      // final snapshot fits the same hard bound and cannot be stranded.
      const obsolete = pendingNoteSaves.findIndex((snapshot) => snapshot.kind === "note_edited");
      pendingNoteSaves = pendingNoteSaves.filter((_, index) => index !== obsolete);
      set({ pendingNoteSaves });
    }
    const requestId = nextActionRequestId("note");
    const noteId = activeNoteId ?? `n-${requestId}`;
    const snapshot: NoteSaveSnapshot = {
      requestId, noteId, sessionId, value,
      richValue: get().editor.richValue ? JSON.parse(JSON.stringify(get().editor.richValue)) as RichNote : undefined,
      kind: activeNoteId ? "note_edited" : "note_created",
      sentAt: Date.now(),
    };
    // Register before handing control to the transport (including reentrant
    // adapters). Adopting an id must never reset the dirty editor state.
    set({
      activeNoteId: noteId,
      noteSessionId: sessionId,
      pendingNoteSaves: [...pendingNoteSaves, snapshot],
    });
    const outcome = sendCommand(noteFrame(snapshot));
    // Notes remain excluded from transport replay. Even a held frame is not
    // durable evidence; remove its snapshot and retain dirty text for retry.
    if (outcome !== "sent") {
      set((state) => ({
        pendingNoteSaves: state.pendingNoteSaves.filter((save) => save.requestId !== requestId),
        ...(!activeNoteId ? { activeNoteId: null } : {}),
      }));
      // Surfaced on BOTH paths, not just the create. The edit path was already
      // safe — it stays dirty and NotesPanel's 200ms poll retries — but it was
      // silent, so the user watched an editor that never said "saved" with
      // nothing anywhere saying why.
      noteSaveFailed(lostNotice({ type: "note_event" }), Date.now());
      return;
    }
  },
});
