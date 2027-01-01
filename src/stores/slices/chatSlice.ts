import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import {
  type ChatAnswer,
  type ChatRecap,
  type ChatScope,
  chatBlockedReason,
  parseChatAnswer,
  parseChatScope,
  parseRecap,
} from "../../lib/chatAnswer";

// P5 — cited chat over selected meetings.
//
// The whole feature is a set of refusals, and a store is an easy place to
// accidentally undo them. The three this slice is responsible for:
//
// * THE SCOPE IS NEVER WIDENED, AND NEVER IMPLICIT. `sidecar/cited_chat.py`
//   requires an explicit all-meetings choice or selected sources and raises
//   on a scope-less question. So this slice has no action that
//   adds a session the user did not pick, and `buildAskRequest` returns null
//   rather than sending an unscoped question. Every answer is stored together
//   with `answerScope`, the scope the SIDECAR says it ran against, so the
//   panel labels the answer with what actually happened rather than with
//   whatever the checkboxes say now. `seedChatScope` (F1.A) is the one
//   exception in spirit only: it fills an EMPTY, UNTOUCHED scope before the
//   first question is ever asked, and never fires again after that — it
//   preselects, it does not widen.
//
// * A DEFERRAL IS NOT A REJECTION. P5.006 refuses chat while live finals are
//   in flight, and the sidecar flags that case with `deferred: true`. Showing
//   it as an error would teach the user their question was bad; it wasn't,
//   the machine was busy. It gets its own state and its own retry.
//
// * AN ABSTENTION IS STORED AS AN ANSWER. `chatAnswer` holds the abstention
//   exactly as it arrived; nothing here unwraps it, blanks it, or turns it
//   into "no results". lib/chatAnswer.ts decides how it reads.

export interface ChatTurn {
  question: string;
  answer: ChatAnswer;
  scope: ChatScope;
  /** cited_chat.render_answer's markdown — the sidecar's own rendering. */
  markdown: string;
  at: number;
}

export type ChatProgressStage = "searching" | "reading" | "checking" | "preparing";

export interface ChatSlice {
  showChat: boolean;
  chatQuestion: string;
  /** Exactly the meetings the user selected. Nothing widens this. */
  chatScope: ChatScope;
  /** True once the user has manually changed the scope this session. */
  chatScopeTouched: boolean;
  /** Meeting selection specifically was changed by the user. Document choices
   * must not turn a stale auto-seeded “All meetings” list into an explicit one. */
  chatMeetingsTouched: boolean;
  chatPending: boolean;
  /** Opaque correlation id for the only answer allowed to update this UI. */
  chatRequestId: string | null;
  chatRequestStartedAt: number | null;
  /** Last truthful stage emitted by the local sidecar for this request. */
  chatProgress: ChatProgressStage | null;
  /** A user-cancelled request never renders model fragments as an answer. */
  chatStopped: boolean;
  /** The most recent answer, abstention included. */
  chatAnswer: ChatAnswer | null;
  /** The scope the sidecar reports the answer ran against. */
  answerScope: ChatScope | null;
  chatMarkdown: string;
  chatHistory: ChatTurn[];
  chatError: string | null;
  /** P5.006 — refused because live capture is producing finals right now. */
  chatDeferred: string | null;
  /** Legacy optional recap tier. The user-facing AI mode keeps this off. */
  chatRecapEnabled: boolean;
  /** The recap that arrived with the last answer, or null. */
  chatRecap: ChatRecap | null;

  setShowChat: (show: boolean) => void;
  setChatQuestion: (question: string) => void;
  setChatScope: (scope: ChatScope) => void;
  toggleChatSession: (sessionId: string) => void;
  toggleChatSource: (sourceId: string) => void;
  setChatProject: (projectId: string | null) => void;
  /** Preselect a default scope; no-op once the user has touched the scope. */
  seedChatScope: (sessionIds: string[], label: string) => void;
  /** Drop only an untouched auto-meeting seed when complete enumeration fails. */
  clearAutoChatMeetings: () => void;
  /** Preselect the known local documents alongside the default meetings. */
  seedChatKnowledge: (sourceIds: string[]) => void;
  setChatRecapEnabled: (on: boolean) => void;
  /** Why the question cannot be asked right now, or null. */
  chatBlockedReason: () => string | null;
  /** The `chat_ask` payload, or null when it must not be sent. */
  buildAskRequest: () => Record<string, unknown> | null;
  chatAskStarted: (requestId: string) => void;
  applyChatAnswer: (msg: unknown) => void;
  applyChatProgress: (msg: unknown) => void;
  stopChatRequest: (requestId: string) => void;
  chatFailed: (message: string, deferred?: boolean, requestId?: string | null) => void;
  clearChatAnswer: () => void;
}

export const emptyChatScope = (): ChatScope => ({
  sessionIds: [],
  projectId: null,
  knowledgeProjectIds: [],
  sourceIds: [],
  label: "",
});

export const createChatSlice: StateCreator<AppState, [], [], ChatSlice> = (
  set,
  get,
) => ({
  showChat: false,
  chatQuestion: "",
  chatScope: emptyChatScope(),
  chatScopeTouched: false,
  chatMeetingsTouched: false,
  chatPending: false,
  chatRequestId: null,
  chatRequestStartedAt: null,
  chatProgress: null,
  chatStopped: false,
  chatAnswer: null,
  answerScope: null,
  chatMarkdown: "",
  chatHistory: [],
  chatError: null,
  chatDeferred: null,
  chatRecapEnabled: false,
  chatRecap: null,

  setShowChat: (show) => set({ showChat: show }),
  setChatQuestion: (question) => set({ chatQuestion: question }),
  setChatScope: (scope) => set({
    chatScope: scope, chatScopeTouched: true, chatMeetingsTouched: true,
  }),

  toggleChatSession: (sessionId) =>
    set((state) => {
      const has = state.chatScope.sessionIds.includes(sessionId);
      return {
        chatScope: {
          ...state.chatScope,
          allMeetings: false,
          sessionIds: has
            ? state.chatScope.sessionIds.filter((id) => id !== sessionId)
            : [...state.chatScope.sessionIds, sessionId],
        },
        chatScopeTouched: true,
        chatMeetingsTouched: true,
      };
    }),

  toggleChatSource: (sourceId) =>
    set((state) => {
      const sourceIds = state.chatScope.sourceIds ?? [];
      const has = sourceIds.includes(sourceId);
      return {
        chatScope: {
          ...state.chatScope,
          sourceIds: has
            ? sourceIds.filter((id) => id !== sourceId)
            : [...sourceIds, sourceId],
        },
        chatScopeTouched: true,
      };
    }),

  // `project_id` only ever NARROWS in the sidecar (`_chat_scope`): it filters
  // the sessions already selected and can never add one. Same here.
  setChatProject: (projectId) =>
    set((state) => ({ chatScope: { ...state.chatScope, projectId } })),

  // Refresh the automatic "All meetings" scope whenever the meeting catalog
  // changes. Explicit user selection is the only thing that freezes it.
  seedChatScope: (sessionIds, label) =>
    set((state) =>
      state.chatMeetingsTouched
        ? {}
        : { chatScope: { ...state.chatScope, sessionIds, label } }),

  clearAutoChatMeetings: () =>
    set((state) => state.chatMeetingsTouched ? {} : {
      chatScope: { ...state.chatScope, sessionIds: [], projectId: null, label: "" },
    }),

  seedChatKnowledge: (sourceIds) =>
    set((state) =>
      state.chatScopeTouched
      || (state.chatScope.sourceIds?.length ?? 0) > 0
      || (state.chatScope.knowledgeProjectIds?.length ?? 0) > 0
        ? {}
        : { chatScope: { ...state.chatScope, sourceIds: [...sourceIds] } }),

  setChatRecapEnabled: (on) => set({ chatRecapEnabled: on }),

  chatBlockedReason: () => chatBlockedReason(get().chatQuestion, get().chatScope),

  buildAskRequest: () => {
    const state = get();
    if (state.chatBlockedReason() !== null) return null;
    const payload: Record<string, unknown> = {
      type: "chat_ask",
      question: state.chatQuestion,
      ...(state.chatScope.allMeetings ? { all_meetings: true } : {}),
      session_ids: state.chatScope.allMeetings ? [] : state.chatScope.sessionIds,
      label: state.chatScope.label,
      recap: state.chatRecapEnabled,
    };
    if (!state.chatScope.allMeetings && state.chatScope.projectId) payload.project_id = state.chatScope.projectId;
    if ((state.chatScope.knowledgeProjectIds?.length ?? 0) > 0) {
      payload.knowledge_project_ids = state.chatScope.knowledgeProjectIds;
    }
    if ((state.chatScope.sourceIds?.length ?? 0) > 0) {
      payload.source_ids = state.chatScope.sourceIds;
    }
    return payload;
  },

  // The previous answer is dropped the moment a new question is sent. Leaving
  // it up under a spinner is how an old answer gets read as the new one's.
  chatAskStarted: (requestId) =>
    set({
      chatPending: true,
      chatRequestId: requestId,
      chatRequestStartedAt: performance.now(),
      chatProgress: "searching",
      chatStopped: false,
      chatError: null,
      chatDeferred: null,
      chatAnswer: null,
      answerScope: null,
      chatMarkdown: "",
      chatRecap: null,
    }),

  applyChatAnswer: (msg) => {
    const row = (typeof msg === "object" && msg !== null ? msg : {}) as
      Record<string, unknown>;
    const requestId = typeof row.request_id === "string" ? row.request_id : null;
    if (!requestId || requestId !== get().chatRequestId) return;
    const answer = parseChatAnswer(row.answer);
    if (!answer) {
      // A `chat_answer` we cannot read is not an answer. Refusing it here is
      // the same call the sidecar makes on unparseable model output: say so,
      // rather than render an empty body that looks like a result.
      set({
        chatPending: false,
        chatRequestId: null,
        chatProgress: null,
        chatAnswer: null,
        answerScope: null,
        chatMarkdown: "",
        chatError: "Answer unreadable",
      });
      return;
    }
    const scope = parseChatScope(row.scope);
    const recap = parseRecap(row.recap);
    const turn: ChatTurn = {
      question: answer.question || get().chatQuestion,
      answer,
      scope,
      markdown: typeof row.markdown === "string" ? row.markdown : "",
      at: Date.now(),
    };
    set((state) => ({
      chatPending: false,
      chatRequestId: null,
      chatProgress: null,
      chatStopped: false,
      chatError: null,
      chatDeferred: null,
      chatAnswer: answer,
      answerScope: scope,
      chatMarkdown: turn.markdown,
      chatHistory: [...state.chatHistory, turn],
      chatRecap: recap,
    }));
  },

  applyChatProgress: (msg) => {
    const row = (typeof msg === "object" && msg !== null ? msg : {}) as Record<string, unknown>;
    const requestId = typeof row.request_id === "string" ? row.request_id : null;
    const stage = row.stage;
    if (
      !requestId
      || requestId !== get().chatRequestId
      || !["searching", "reading", "checking", "preparing"].includes(String(stage))
    ) return;
    set({ chatProgress: stage as ChatProgressStage });
  },

  stopChatRequest: (requestId) => set((state) =>
    state.chatRequestId !== requestId ? {} : {
      chatPending: false,
      chatRequestId: null,
      chatProgress: null,
      chatStopped: true,
      // There is no verified partial-answer protocol. Keeping these empty is
      // intentional: unchecked model fragments must never look authoritative.
      chatAnswer: null,
      answerScope: null,
      chatMarkdown: "",
      chatError: null,
      chatDeferred: null,
      chatRecap: null,
    }),

  // P5.006: `deferred` is carried on the error frame precisely so this is not
  // reported as a failure of the question. The panel offers a retry; the
  // question text is left untouched so the retry is one click.
  chatFailed: (message, deferred = false, requestId = null) =>
    set((state) => (
      requestId && requestId !== state.chatRequestId ? {} : {
        chatPending: false,
        chatRequestId: null,
        chatProgress: null,
        chatStopped: false,
        chatAnswer: null,
        answerScope: null,
        chatMarkdown: "",
        chatError: deferred ? null : message,
        chatDeferred: deferred ? message : null,
        chatRecap: null,
      }
    )),

  clearChatAnswer: () =>
    set({
      chatAnswer: null,
      chatProgress: null,
      chatStopped: false,
      answerScope: null,
      chatMarkdown: "",
      chatError: null,
      chatDeferred: null,
      chatRecap: null,
    }),
});
