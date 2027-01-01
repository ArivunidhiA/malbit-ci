import { useEffect, useRef, useState } from "react";
import { PanelTransition } from "./PanelTransition";
import { Clock, FileText, Loader2, MessageCircleQuestion, ShieldAlert } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import {
  chatBlockedReason as validateChatQuestion,
  sameCitedSpan,
  type ChatPassage,
  type ChatScope,
  type CitedClaim,
  type CitedSpan,
} from "../lib/chatAnswer";
import {
  ABSTAIN_TEXT_EN,
  ABSTAIN_TEXT_KO,
  describeScope,
  explainAbstention,
  formatSpan,
  formatTimestamp,
  hasDerivedSpan,
  isAbstention,
  isUncited,
  projectDisplayName,
} from "../lib/chatAnswerPresentation";
import { listAllSessions, openKnowledgeSource, type SessionInfo } from "../lib/services";
import { sessionDate, sessionTitle } from "../lib/sessions";
import { AudioCitationChip } from "./AudioCitationChip";
import { formatUiDate, localizeUiDiagnostic, uiText } from "../lib/uiLanguage";
import type { UiLanguage } from "../types";
import type { SendOutcome } from "../lib/commandOutbox";

interface ChatPanelProps {
  sendCommand: (data: Record<string, unknown>) => SendOutcome;
}

const CHAT_PROMPTS = [
  {
    label: ["Action items", "할 일"],
    question: ["What action items were agreed, and who owns them?", "어떤 할 일이 합의되었으며 담당자는 누구인가요?"],
  },
  {
    label: ["Decisions & owners", "결정 사항 및 담당자"],
    question: ["What decisions were made, and who owns each one?", "어떤 결정이 내려졌으며 각각의 담당자는 누구인가요?"],
  },
  {
    label: ["Technical specs", "기술 사양"],
    question: ["What technical specifications and numbers were mentioned? Include the units.", "언급된 기술 사양과 수치는 무엇인가요? 단위도 포함해 주세요."],
  },
] as const;

let requestSequence = 0;
function nextChatRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  requestSequence += 1;
  return `chat-${Date.now()}-${requestSequence}`;
}

interface CitationTarget {
  sessionId: string;
  label: string;
}

function describeScopeForUi(scope: ChatScope, language: UiLanguage): string {
  if (language !== "ko") return describeScope(scope);
  const knowledgeProjects = scope.knowledgeProjectIds ?? [];
  const sources = scope.sourceIds ?? [];
  if (!scope.allMeetings && scope.sessionIds.length === 0 && knowledgeProjects.length === 0 && sources.length === 0) {
    return "선택된 출처 없음";
  }
  const parts: string[] = scope.allMeetings ? ["모든 회의"] : [];
  if (scope.sessionIds.length > 0) parts.push(
    scope.sessionIds.length === 1 ? (scope.label || "회의 1개") : `회의 ${scope.sessionIds.length}개`,
  );
  if (scope.projectId) parts.push(`프로젝트 ${projectDisplayName(scope.projectId)}`);
  if (sources.length > 0) parts.push(`문서 ${sources.length}개`);
  else if (knowledgeProjects.length > 0) parts.push(`지식 프로젝트 ${knowledgeProjects.length}개`);
  if (scope.label && !(scope.sessionIds.length === 1 && parts[0] === scope.label)) {
    parts.push(scope.label);
  }
  return parts.join(" · ");
}

function formatSpanForUi(span: CitedSpan, language: UiLanguage): string {
  if (language !== "ko") return formatSpan(span);
  if (span.source_type === "meeting_memory") {
    const lines = span.source_line_ids ?? [];
    return lines.length === 1
      ? `대화록 L${lines[0]}`
      : `대화록 ${lines.map((line) => `L${line}`).join(", ")}`;
  }
  if (span.source_type !== "document") {
    const range = `${formatTimestamp(span.audio_start)}–${formatTimestamp(span.audio_end)}`;
    if (span.channel === "transcript") return `대화록 ≈${range}`;
    const channel = span.channel === "mic" ? "마이크" : span.channel === "system" ? "컴퓨터 오디오" : "오디오";
    return `${channel} ${range}`;
  }
  const row = span.locator ?? {};
  switch (row.kind) {
    case "pdf_page": return typeof row.page === "number" ? `${row.page}페이지` : "문서";
    case "docx_paragraph": return typeof row.paragraph === "number" ? `${row.paragraph}번째 단락` : "문서";
    case "docx_table_row": return typeof row.table === "number" && typeof row.row === "number" ? `표 ${row.table}, 행 ${row.row}` : "문서";
    case "pptx_shape": return typeof row.slide === "number" ? `${row.slide}번 슬라이드` : "문서";
    case "xlsx_range": return typeof row.sheet === "string" && typeof row.range === "string" ? `${row.sheet} ${row.range}` : "스프레드시트";
    case "csv_row": return typeof row.row === "number" ? `${row.row}번째 행` : "문서";
    case "json_pointer": return typeof row.pointer === "string" ? `경로 ${row.pointer}` : "문서";
    case "html_block": return typeof row.block === "number" ? `${row.block}번째 섹션` : "문서";
    case "lines": {
      const start = typeof row.line_start === "number" ? row.line_start : null;
      const end = typeof row.line_end === "number" ? row.line_end : start;
      if (start === null) return "문서";
      return start === end ? `${start}번째 줄` : `${start}–${end}번째 줄`;
    }
    default: return "문서";
  }
}

function citationLabel(session: SessionInfo, language: UiLanguage): string {
  const date = sessionDate(session);
  const day = date && formatUiDate(date, language, {
    year: "numeric", month: "short", day: "numeric",
  });
  const title = sessionTitle(session, language);
  return day && !title.includes(day) ? `${title} · ${day}` : title;
}

function citationTargetFor(
  span: CitedSpan,
  passages: ChatPassage[],
  sessions: SessionInfo[],
  language: UiLanguage,
): CitationTarget | null {
  const matches = passages.filter((candidate) => sameCitedSpan(candidate.span, span));
  const sessionId = matches[0]?.session_id;
  if (!sessionId || matches.some((passage) => passage.session_id !== sessionId)) return null;
  const session = sessions.find((candidate) => candidate.name === sessionId);
  return {
    sessionId,
    label: session ? citationLabel(session, language) : sessionId,
  };
}

function Clause({
  claim,
  passages,
  sessions,
  onOpen,
  onOpenDocument,
  audioEnabled,
  activeAudioIndex,
  onToggleAudio,
  language,
}: {
  claim: CitedClaim;
  passages: ChatPassage[];
  sessions: SessionInfo[];
  onOpen: (target: CitationTarget, span: CitedSpan) => void;
  onOpenDocument: (span: CitedSpan) => void;
  audioEnabled: boolean;
  activeAudioIndex: number | null;
  onToggleAudio: (index: number) => void;
  language: UiLanguage;
}) {
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const uncited = isUncited(claim);

  return (
    <li className="mb-3">
      <p className={`text-xs ${uncited ? "text-white/60" : "text-white/90"}`}>
        {claim.text}
      </p>
      {uncited ? (
        <p className="mt-1 flex items-center gap-1 text-[10px] text-accent-warn">
          <ShieldAlert size={10} /> {t("No source was attached. Do not rely on this.", "출처가 연결되지 않았습니다. 이 내용에 의존하지 마세요.")}
        </p>
      ) : (
        <ul className="mt-1 space-y-1.5">
          {claim.evidence.map((span, index) => {
            const target = citationTargetFor(span, passages, sessions, language);
            return (
              <li key={`${span.source_id ?? span.channel}:${span.segment_id ?? span.audio_start}:${index}`} className="rounded bg-white/[0.035] px-2 py-1.5 text-[10px] text-white/55">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                  <span className="text-white/70">
                    {span.source_type === "document"
                      ? `${span.source_title || t("Document", "문서")} · ${formatSpanForUi(span, language)}`
                      : `${target?.label ?? t("Saved meeting", "저장된 회의")} · ${span.speaker ? `${span.speaker} · ` : ""}${formatSpanForUi(span, language)}`}
                  </span>
                  {audioEnabled && target && span.source_type !== "document" && span.source_type !== "meeting_memory"
                    && (span.channel === "mic" || span.channel === "system")
                    && span.utterance_id && /^[A-Za-z0-9_-]{1,128}$/.test(span.utterance_id) && (
                    <AudioCitationChip
                      sessionId={target.sessionId} utteranceId={span.utterance_id}
                      range={{ channel: span.channel, startSeconds: span.audio_start, endSeconds: span.audio_end }}
                      language={language}
                      expanded={activeAudioIndex === index} onToggle={() => onToggleAudio(index)}
                      quote={span.text ? { original: span.text, speaker: span.speaker } : undefined}
                    />
                  )}
                  {target && span.source_type !== "document" && (
                    <button
                      type="button"
                      onClick={() => onOpen(target, span)}
                      className="inline-flex items-center gap-1 text-white/55 underline decoration-white/20 hover:text-white"
                    >
                      <FileText size={10} /> {span.utterance_id && span.channel !== "transcript"
                        ? t("Open cited line", "인용된 문장 열기") : t("Open transcript", "대화록 열기")}
                    </button>
                  )}
                  {span.source_type === "document" && span.source_id && span.segment_id && (
                    <button
                      type="button"
                      onClick={() => onOpenDocument(span)}
                      className="inline-flex items-center gap-1 text-white/55 underline decoration-white/20 hover:text-white"
                    >
                      <FileText size={10} /> {t("Open document", "문서 열기")}
                    </button>
                  )}
                </div>
                {span.text && (
                  <p className="mt-0.5 px-1 py-0.5 text-left text-white/75">
                    “{span.text}”
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </li>
  );
}

/** One evidence-first question surface over saved meetings and local sources. */
export function ChatPanel({ sendCommand }: ChatPanelProps) {
  const {
    showChat, chatQuestion, chatScope, chatPending, chatAnswer, answerScope,
    chatStopped, chatRequestStartedAt,
    chatError, chatDeferred, setShowChat, setChatQuestion, setChatScope,
    seedChatScope, clearAutoChatMeetings,
    chatBlockedReason, buildAskRequest, chatAskStarted,
    chatFailed, chatRequestId, stopChatRequest, connectionStatus, isRecording, capturePending,
    openExclusivePanel, setPendingSessionFocus,
    setPendingTranscriptHighlight, setPendingReviewUtteranceId,
    setPendingTranscriptLineIds,
    knowledgeSources, resolvedKnowledgeSource,
    pendingKnowledgeResolve, knowledgeResolveError, knowledgeResolveErrorSessionId,
    knowledgeResolveStarted, clearKnowledgeResolve,
    clearResolvedKnowledgeSource,
    uiLanguage,
  } = useAppStore(
    useShallow((s) => ({
      showChat: s.showChat, chatQuestion: s.chatQuestion, chatScope: s.chatScope,
      chatPending: s.chatPending, chatAnswer: s.chatAnswer, answerScope: s.answerScope,
      chatStopped: s.chatStopped,
      chatRequestStartedAt: s.chatRequestStartedAt,
      chatError: s.chatError, chatDeferred: s.chatDeferred,
      setShowChat: s.setShowChat,
      setChatQuestion: s.setChatQuestion, setChatScope: s.setChatScope,
      seedChatScope: s.seedChatScope, clearAutoChatMeetings: s.clearAutoChatMeetings,
      chatBlockedReason: s.chatBlockedReason, buildAskRequest: s.buildAskRequest,
      chatAskStarted: s.chatAskStarted, chatFailed: s.chatFailed,
      chatRequestId: s.chatRequestId,
      stopChatRequest: s.stopChatRequest,
      connectionStatus: s.connectionStatus, openExclusivePanel: s.openExclusivePanel,
      isRecording: s.isRecording, capturePending: s.capturePending,
      setPendingSessionFocus: s.setPendingSessionFocus,
      setPendingTranscriptHighlight: s.setPendingTranscriptHighlight,
      setPendingTranscriptLineIds: s.setPendingTranscriptLineIds,
      setPendingReviewUtteranceId: s.setPendingReviewUtteranceId,
      knowledgeSources: s.knowledgeSources,
      resolvedKnowledgeSource: s.resolvedKnowledgeSource,
      pendingKnowledgeResolve: s.pendingKnowledgeResolve,
      knowledgeResolveError: s.knowledgeResolveError,
      knowledgeResolveErrorSessionId: s.knowledgeResolveErrorSessionId,
      knowledgeResolveStarted: s.knowledgeResolveStarted,
      clearKnowledgeResolve: s.clearKnowledgeResolve,
      clearResolvedKnowledgeSource: s.clearResolvedKnowledgeSource,
      uiLanguage: s.settings.uiLanguage,
    }))
  );
  const [sessions, setSessions] = useState<SessionInfo[] | null>();
  const [pendingSecs, setPendingSecs] = useState(0);
  const [citationAudio, setCitationAudio] = useState<{
    answer: typeof chatAnswer; claim: number; evidence: number;
  } | null>(null);
  const enumerationGeneration = useRef(0);
  const knowledgeResolveSession = useRef<string | null>(nextChatRequestId());
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  const captureLocked = isRecording || capturePending;
  useEffect(() => {
    if (!showChat || captureLocked) setCitationAudio(null);
  }, [showChat, captureLocked]);
  const localizedChatError = chatError
    ? localizeUiDiagnostic(uiLanguage, chatError, "답변을 준비하지 못했습니다.")
    : null;

  // The answer/evidence workspace is idle-only. If Record is pressed while a
  // local answer is in flight, retire that exact request and get the workspace
  // out of the capture plane; the capture start never waits for AI cleanup.
  useEffect(() => {
    if (!showChat || !captureLocked) return;
    if (chatPending && chatRequestId) {
      // useWebSocket owns the single transport-loss notice. The capture path
      // still retires the local answer immediately, but must not stack a
      // second component toast on the same dropped cancellation.
      void sendCommand({ type: "chat_cancel", request_id: chatRequestId });
      stopChatRequest(chatRequestId);
    }
    setShowChat(false);
  }, [showChat, captureLocked, chatPending, chatRequestId, sendCommand, stopChatRequest, setShowChat]);

  useEffect(() => {
    if (!showChat || captureLocked) return;
    const generation = ++enumerationGeneration.current;
    let cancelled = false;
    const current = () => !cancelled && generation === enumerationGeneration.current;
    setSessions(undefined);
    sendCommand({ type: "knowledge_list", all_projects: true });
    void listAllSessions().then((list) => {
      if (!current()) return;
      setSessions(list);
      if (list === null) {
        clearAutoChatMeetings();
        return;
      }
      const transcribed = list?.filter((session) => session.has_transcript) ?? [];
      if (transcribed.length > 0) {
        seedChatScope(
          transcribed.map((session) => session.name),
          uiLanguage === "ko" ? `회의 ${transcribed.length}개 전체` : `All ${transcribed.length} meetings`,
        );
      } else {
        clearAutoChatMeetings();
      }
    }).catch(() => {
      if (!current()) return;
      setSessions(null);
      clearAutoChatMeetings();
    });
    return () => {
      cancelled = true;
      if (generation === enumerationGeneration.current) {
        enumerationGeneration.current += 1;
      }
    };
  }, [showChat, captureLocked, seedChatScope, clearAutoChatMeetings, sendCommand, uiLanguage]);

  useEffect(() => {
    if (showChat && !captureLocked) {
      if (!knowledgeResolveSession.current) {
        knowledgeResolveSession.current = nextChatRequestId();
      }
      return;
    }
    const clientSessionId = knowledgeResolveSession.current;
    knowledgeResolveSession.current = null;
    if (clientSessionId) clearKnowledgeResolve(clientSessionId);
  }, [showChat, captureLocked, clearKnowledgeResolve]);

  useEffect(() => {
    if (!resolvedKnowledgeSource) return;
    if (
      !showChat
      || captureLocked
      || resolvedKnowledgeSource.clientSessionId !== knowledgeResolveSession.current
    ) {
      clearResolvedKnowledgeSource();
      return;
    }
    const path = resolvedKnowledgeSource.path;
    clearResolvedKnowledgeSource();
    void openKnowledgeSource(path);
  }, [
    resolvedKnowledgeSource, showChat, captureLocked,
    clearResolvedKnowledgeSource,
  ]);

  useEffect(() => {
    if (
      !pendingKnowledgeResolve
      || pendingKnowledgeResolve.clientSessionId !== knowledgeResolveSession.current
    ) return;
    const requestId = pendingKnowledgeResolve.requestId;
    const clientSessionId = pendingKnowledgeResolve.clientSessionId;
    const timer = window.setTimeout(() => {
      const current = useAppStore.getState().pendingKnowledgeResolve;
      if (
        current?.requestId !== requestId
        || current.clientSessionId !== clientSessionId
      ) return;
      clearKnowledgeResolve(clientSessionId);
    }, 10_000);
    return () => window.clearTimeout(timer);
  }, [pendingKnowledgeResolve, clearKnowledgeResolve]);

  useEffect(() => {
    if (!chatPending) {
      setPendingSecs(0);
      return;
    }
    const update = () => setPendingSecs(chatRequestStartedAt === null
      ? 0 : Math.max(0, Math.floor((performance.now() - chatRequestStartedAt) / 1000)));
    update();
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [chatPending, chatRequestStartedAt]);

  const transcribed = sessions?.filter((session) => session.has_transcript) ?? [];
  const blocked = captureLocked
    ? t("Available after recording", "녹음 후 사용 가능")
    : connectionStatus === "connected"
      ? (uiLanguage === "ko"
        ? (!chatQuestion.trim()
          ? "먼저 질문을 입력하세요."
          : !chatScope.allMeetings && chatScope.sessionIds.length === 0
            && (chatScope.knowledgeProjectIds?.length ?? 0) === 0
            && (chatScope.sourceIds?.length ?? 0) === 0
            ? "검색할 회의를 하나 이상 선택하세요."
            : null)
        : chatBlockedReason())
      : t("Offline — restart to ask", "오프라인 — 다시 시작 후 질문");

  const ask = (prompt?: string) => {
    // `ask` is shared by the primary button, Enter, and the deferred retry.
    // Keep the refusal at the action boundary so a secondary affordance cannot
    // bypass connection/capture validation or start a duplicate in-flight ask.
    const current = useAppStore.getState();
    if (!current.showChat || current.chatPending || current.isRecording
      || current.capturePending || current.connectionStatus !== "connected"
      || (prompt !== undefined && current.chatQuestion.trim())
      || validateChatQuestion(prompt ?? current.chatQuestion, current.chatScope) !== null) return;
    if (prompt !== undefined) setChatQuestion(prompt);
    const request = buildAskRequest();
    if (!request) return;
    const requestId = nextChatRequestId();
    request.request_id = requestId;
    const outcome = sendCommand(request);
    if (outcome !== "sent") {
      // chat_ask is intentionally not replayable: a late answer could arrive
      // in a workspace the user has already left. Never start fictional
      // progress when the socket did not accept this exact request.
      chatFailed(
        t(
          "Not sent — offline",
          "전송 안 됨 — 오프라인",
        ),
        false,
      );
      return;
    }
    chatAskStarted(requestId);
  };

  const replaceChatMeetings = (ids: string[]) => {
    if (ids.length === 0) {
      setChatScope({ ...chatScope, allMeetings: false, sessionIds: [], projectId: null, label: "" });
      return;
    }
    const selected = transcribed.filter((session) => ids.includes(session.name));
    setChatScope({
      allMeetings: false,
      sessionIds: ids,
      projectId: chatScope.projectId,
      knowledgeProjectIds: chatScope.knowledgeProjectIds,
      sourceIds: chatScope.sourceIds,
      label: selected.length === transcribed.length
        ? (uiLanguage === "ko" ? `회의 ${selected.length}개 전체` : `All ${selected.length} meetings`)
        : selected.length === 1
          ? sessionTitle(selected[0], uiLanguage)
          : (uiLanguage === "ko" ? `회의 ${selected.length}개` : `${selected.length} meetings`),
    });
  };

  const openCitation = (target: CitationTarget, span: CitedSpan) => {
    // Native utterance ids are the occurrence-safe locator. A plain text
    // search would highlight the first identical phrase in the meeting, not
    // necessarily the cited later utterance. Legacy backfill has no manifest
    // row, so it retains transcript highlighting as an explicitly approximate
    // fallback.
    const reviewUtterance = span.source_type !== "meeting_memory"
      && span.utterance_id && span.channel !== "transcript"
      ? span.utterance_id : null;
    setPendingSessionFocus(target.sessionId);
    setPendingTranscriptLineIds(
      span.source_type === "meeting_memory" ? [...(span.source_line_ids ?? [])] : null,
    );
    // Memory rows carry exact transcript line ids rather than an audio
    // occurrence id. The sessions panel cannot scroll to line ids yet, so
    // open the owning transcript and highlight its verbatim source text;
    // never route the synthetic 0/0 compatibility values as playable audio.
    setPendingTranscriptHighlight(reviewUtterance ? null : (span.text || null));
    setPendingReviewUtteranceId(reviewUtterance);
    openExclusivePanel("sessions");
  };

  const openDocumentCitation = (span: CitedSpan) => {
    const source = knowledgeSources.find((candidate) => candidate.sourceId === span.source_id);
    if (!source || !span.segment_id) return;
    const clientSessionId = knowledgeResolveSession.current;
    if (!clientSessionId || captureLocked || !showChat) return;
    const requestId = nextChatRequestId();
    knowledgeResolveStarted({
      requestId,
      clientSessionId,
      projectId: source.projectId,
      sourceId: source.sourceId,
      segmentId: span.segment_id,
    });
    const outcome = sendCommand({
      type: "knowledge_resolve",
      request_id: requestId,
      client_session_id: clientSessionId,
      project_id: source.projectId,
      source_id: source.sourceId,
      segment_id: span.segment_id,
    });
    if (outcome !== "sent") {
      clearKnowledgeResolve(clientSessionId);
    }
  };

  const stop = () => {
    if (!chatRequestId) return;
    const outcome = sendCommand({ type: "chat_cancel", request_id: chatRequestId });
    // useWebSocket owns the one transport-loss notice. Duplicating it here
    // produced two successive toasts for one click and hid the first.
    void outcome;
    stopChatRequest(chatRequestId);
  };

  // Remember the last single-meeting scope so "This meeting" can come back.
  const singleRef = useRef<ChatScope | null>(null);
  if (!chatScope.allMeetings && chatScope.sessionIds.length === 1
    && !chatScope.projectId && (chatScope.sourceIds?.length ?? 0) === 0) {
    singleRef.current = chatScope;
  }
  const singleScope = singleRef.current;
  const onSingle = singleScope !== null && chatScope === singleScope;

  return (
    <PanelTransition motion="rise">
      {showChat && (
        <div
          data-malbit-e2e-panel="ai"
          key="chat"
          className="no-drag hud-scroll relative flex min-h-0 flex-col overflow-y-auto border-t border-white/10 bg-black px-5 py-3"
          style={{ maxHeight: "66vh" }}
        >
          <div className="mb-2">
            <h2 className="type-heading text-sm text-white/90">AI</h2>
          </div>

          {/* 2026-08-23: single column — the sticky Evidence aside is gone;
              each cited span carries its own open-the-source affordance. */}
          <div className="flex min-h-0 flex-col">
            <div className="flex min-h-0 min-w-0 flex-col">
              {/* One box. It searches all meetings unless the user came from a
                  single meeting; the two buttons switch between those scopes.
                  Source pickers stay out of sight (their state still works). */}
              <div className="mb-2 flex flex-wrap items-center gap-1.5 text-[11px] text-white/60" role="group" aria-label={t("Where to look", "검색 범위")}>
                {singleScope && transcribed.length > 0 ? (
                  <>
                    <button type="button" data-malbit-e2e="chat-scope-all" aria-pressed={!onSingle}
                      onClick={() => replaceChatMeetings(transcribed.map((session) => session.name))}
                      className="glass-button px-2 py-0.5 text-[11px] aria-pressed:bg-white/15">
                      {t("All meetings", "모든 회의")}
                    </button>
                    <button type="button" data-malbit-e2e="chat-scope-this" aria-pressed={onSingle}
                      onClick={() => setChatScope(singleScope)}
                      className="glass-button px-2 py-0.5 text-[11px] aria-pressed:bg-white/15">
                      {t("This meeting", "이 회의")}
                    </button>
                  </>
                ) : (
                  <span className="break-words">{describeScopeForUi(chatScope, uiLanguage)}</span>
                )}
              </div>

              <div className="flex items-start gap-2">
                <textarea
                  value={chatQuestion}
                  aria-label={t("Ask AI a question", "AI에게 질문하기")}
                  onChange={(event) => setChatQuestion(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                      event.preventDefault();
                      if (blocked === null && !chatPending) ask();
                    }
                  }}
                  placeholder={t("When was the latest tooling review?", "최근 금형 검토는 언제였나요?")}
                  rows={2}
                  className="min-w-0 flex-1 resize-none rounded bg-white/5 px-2 py-1.5 text-xs text-white/90 placeholder:text-white/30 focus:outline-none focus:ring-1 focus:ring-white/20"
                />
                {chatPending ? (
                  <button
                    type="button"
                    onClick={stop}
                    title={t("Stop this local AI request", "이 로컬 AI 요청 중지")}
                    className="rounded border border-white/20 bg-white/[0.06] px-2 py-1.5 text-xs text-white/75 hover:bg-white/10"
                  >
                    {t("Stop", "중지")} · {pendingSecs}s
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => ask()}
                    disabled={blocked !== null}
                    title={blocked ?? t("Ask your saved sources", "저장된 출처에 질문")}
                    className="flex items-center gap-1 rounded bg-white/10 px-2 py-1.5 text-xs text-white/80 hover:bg-white/15 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <MessageCircleQuestion size={11} /> {t("Ask", "질문")}
                  </button>
                )}
              </div>

              {!chatQuestion.trim() && !chatPending && (
                <div role="group" className="mt-1.5 flex flex-wrap gap-1" aria-label={t("Suggested questions", "추천 질문")}>
                  {CHAT_PROMPTS.map(({ label, question }) => {
                    const text = t(question[0], question[1]);
                    return (
                      <button key={label[0]} type="button" onClick={() => ask(text)}
                        disabled={captureLocked || connectionStatus !== "connected" || validateChatQuestion(text, chatScope) !== null}
                        className="glass-button px-2 py-0.5 text-[10px] disabled:opacity-40">
                        {t(label[0], label[1])}
                      </button>
                    );
                  })}
                </div>
              )}

              {chatPending && (
                <p role="status" aria-live="polite" className="mt-2 flex items-center gap-1.5 text-[11px] text-white/70">
                  <Loader2 size={12} aria-hidden="true" className="shrink-0 animate-spin" />
                  {t("Searching meetings…", "회의 검색 중…")}
                </p>
              )}
              {chatStopped && (
                <p role="status" className="mt-2 text-[10px] text-white/50">
                  {t("Stopped — no answer kept", "중지됨 — 답변 없음")}
                </p>
              )}
              {blocked && <p className="mt-2 text-[10px] text-white/40">{blocked}</p>}
              {knowledgeResolveError
                && knowledgeResolveErrorSessionId === knowledgeResolveSession.current && (
                <p role="alert" className="mt-2 text-[10px] text-accent-alert">
                  {t("Can’t open document", "문서를 열 수 없음")} — {localizeUiDiagnostic(
                    uiLanguage,
                    knowledgeResolveError,
                    "문서를 열 수 없습니다.",
                  ).summary}
                </p>
              )}

              {chatDeferred && (
                <div className="mt-2 flex items-start gap-1.5 rounded bg-white/5 px-2 py-1.5">
                  <Clock size={11} className="mt-0.5 shrink-0 text-white/50" />
                  <div className="text-[11px] text-white/70">
                    {/* Chat runs during a meeting; a deferral here is only the
                        long queue deadline. */}
                    {t("Answer timed out", "답변 시간 초과")}
                    <button
                      type="button"
                      onClick={() => ask()}
                      disabled={blocked !== null || chatPending}
                      className="ml-2 underline decoration-white/20 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {t("Try again", "다시 시도")}
                    </button>
                  </div>
                </div>
              )}

              {localizedChatError && (
                <div className="mt-2 text-[10px] text-accent-alert">
                  <p>{t("Couldn’t answer", "답변할 수 없음")} — {localizedChatError.summary}</p>
                </div>
              )}

              {chatAnswer && (
                <div data-may-scroll className="hud-scroll mt-3 min-h-[4rem] overflow-y-auto border-t border-white/10 pt-2">
                  <p className="text-[10px] text-white/40">{t("From", "출처")} {describeScopeForUi(answerScope ?? chatScope, uiLanguage)}</p>
                  {isAbstention(chatAnswer) ? (
                    <div className="mt-1.5 rounded bg-white/5 px-2 py-2">
                      <p className="text-xs font-medium text-white/90">{ABSTAIN_TEXT_EN}</p>
                      <p className="mt-0.5 text-xs text-white/75">{ABSTAIN_TEXT_KO}</p>
                      <p className="mt-1 text-[10px] text-white/45">
                        {explainAbstention(chatAnswer.abstainReason, uiLanguage)}
                      </p>
                    </div>
                  ) : (
                    <ul className="mt-1.5">
                      {chatAnswer.clauses.map((claim, index) => (
                        <Clause
                          key={claim.claim_id || index}
                          claim={claim}
                          passages={chatAnswer.passages}
                          sessions={sessions ?? []}
                          onOpen={openCitation}
                          onOpenDocument={openDocumentCitation}
                          audioEnabled={showChat && !captureLocked}
                          activeAudioIndex={citationAudio?.answer === chatAnswer && citationAudio.claim === index
                            ? citationAudio.evidence : null}
                          onToggleAudio={(evidence) => {
                            // An exiting panel can retain the prior render's
                            // handlers after capture or answer ownership changes.
                            const state = useAppStore.getState();
                            if (!state.showChat || state.isRecording || state.capturePending || state.chatAnswer !== chatAnswer) return;
                            setCitationAudio((active) =>
                              active?.answer === chatAnswer && active.claim === index && active.evidence === evidence
                                ? null : { answer: chatAnswer, claim: index, evidence });
                          }}
                          language={uiLanguage}
                        />
                      ))}
                    </ul>
                  )}
                  {chatAnswer.rejected.length > 0 && (
                    <p className="mt-1 text-[10px] text-white/40">
                      {uiLanguage === "ko"
                        ? `근거가 부족한 문장 ${chatAnswer.rejected.length}개를 제외했습니다.`
                        : `${chatAnswer.rejected.length} unsupported sentence${chatAnswer.rejected.length === 1 ? " was" : "s were"} left out.`}
                    </p>
                  )}
                  {hasDerivedSpan(chatAnswer) && (
                    <p className="mt-1 text-[10px] text-white/40">{t("≈ Times approximate", "≈ 시간은 근사치")}</p>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </PanelTransition>
  );
}
