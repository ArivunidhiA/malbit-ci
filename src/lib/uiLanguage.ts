import type { UiLanguage } from "../types";

// Store each stable message identity once; keep both languages synchronous.
const MESSAGE_COPY = {
  "chrome.minimize": ["Minimize", "최소화"],
  "chrome.close": ["Close", "닫기"],
  "chrome.closeRecording": ["Close — recording", "닫기 — 녹음 중"],
  "chrome.closeWhileRecording": ["Close while recording", "녹음 중 닫기"],
  "chrome.closeRecordingBody": ["Closing ends the recording.", "닫으면 녹음이 끝납니다."],
  "chrome.closeAgainUnsaved": ["Closing again won’t save.", "다시 닫으면 저장되지 않습니다."],
  "chrome.saving": ["Saving…", "저장 중…"],
  "chrome.saveClose": ["Save & close", "저장 후 닫기"],
  "chrome.keepRecording": ["Keep recording", "계속 녹음"],
  "footer.settings": ["Settings", "설정"],
  "footer.notes": ["Notes", "메모"],
  "footer.meetings": ["Meetings", "회의"],
  "footer.stop": ["Stop", "중지"],
  "footer.starting": ["Starting…", "시작 중…"],
  "footer.record": ["Record", "녹음"],
  "window.resizeKeyboard": ["Resize — arrow keys", "크기 조절 — 화살표 키"],
  "onboarding.retentionHeading": ["Local storage", "로컬 저장"],
  "onboarding.retentionBody": ["Everything stays on this computer until you delete it.", "모든 내용은 삭제하기 전까지 이 컴퓨터에만 저장됩니다."],
  // M-46: an informed-consent disclosure has to say WHERE, not only WHAT. The
  // path is resolved from the backend (it is configurable, and a managed
  // install can repoint it), so the fallback below is only for the case where
  // the backend cannot be reached at first run.
  "onboarding.openRecordingsFolder": ["Open recordings folder", "녹음 폴더 열기"],
  "health.ready": ["Ready", "준비됨"],
  "health.running": ["Running", "실행 중"],
  "health.notRunning": ["Not running", "실행되지 않음"],
  "health.unknown": ["Unknown", "알 수 없음"],
  "health.engineNotRunning": ["Translation not running", "번역이 실행되지 않음"],
  "health.engineStarting": ["Translation starting…", "번역 시작 중…"],
  "health.connecting": ["Connecting…", "연결 중…"],
  "health.disconnected": ["Disconnected", "연결 끊김"],
  "health.loading": ["Loading…", "불러오는 중…"],
  "health.error": ["Error", "오류"],
  "health.degraded": ["Degraded", "성능 저하"],
  "health.down": ["Down", "중단됨"],
  "checklist.sidecar.connected": ["Translation — Connected", "번역 — 연결됨"],
  "checklist.sidecar.connecting": ["Translation — Connecting", "번역 — 연결 중"],
  "checklist.sidecar.notConnected": ["Translation — Not connected", "번역 — 연결되지 않음"],
  "checklist.model.unavailable": ["Speech model — Unavailable", "음성 모델 — 사용할 수 없음"],
  "checklist.model.ready": ["Speech model — Ready", "음성 모델 — 준비됨"],
  "checklist.model.waiting": ["Speech model — Waiting", "음성 모델 — 대기 중"],
  "checklist.summary.ready": ["Summary model — Ready", "요약 모델 — 준비됨"],
  "checklist.summary.notRunning": ["Summary model — Not running", "요약 모델 — 실행되지 않음"],
  "checklist.summary.checking": ["Summary model — Checking", "요약 모델 — 확인 중"],
  "checklist.mic.needsAccess": ["Microphone — Needs access", "마이크 — 접근 권한 필요"],
  "checklist.mic.available": ["Microphone — Available", "마이크 — 사용 가능"],
  "checklist.mic.unverified": ["Microphone — Access unverified", "마이크 — 접근 권한 미확인"],
  "checklist.computerAudio.needsAccess": ["Computer audio — Needs access", "컴퓨터 오디오 — 접근 권한 필요"],
  "checklist.computerAudio.available": ["Computer audio — Available", "컴퓨터 오디오 — 사용 가능"],
  "checklist.computerAudio.unverified": ["Computer audio — Access unverified", "컴퓨터 오디오 — 접근 권한 미확인"],
  "checklist.hint.restart": ["Select Restart to try again.", "다시 시작을 선택해 재시도하세요."],
  "checklist.hint.modelLoad": ["Speech model failed — restart Malbit", "음성 모델 실패 — Malbit을 다시 시작하세요"],
  "checklist.hint.firstLoad": ["First load can take a minute", "처음 불러오는 데 1분쯤 걸립니다"],
  "checklist.hint.waitingEngine": ["Waiting for translation to connect.", "번역 연결을 기다리는 중입니다."],
  "checklist.hint.reinstall": ["Restart or reinstall Malbit", "Malbit을 다시 시작하거나 재설치하세요"],
  "checklist.hint.checking": ["Checking…", "확인 중…"],
  "checklist.hint.microphone": ["Allow in System Settings → Microphone", "시스템 설정 → 마이크에서 허용하세요"],
  "checklist.hint.computerAudio": ["Allow in System Settings → Screen Recording", "시스템 설정 → 화면 녹화에서 허용하세요"],
  "outbox.held.stop": ["Offline — will finish on reconnect", "오프라인 — 다시 연결되면 마칩니다"],
  "outbox.held.term": ["Offline — term added on reconnect", "오프라인 — 다시 연결되면 용어를 추가합니다"],
  "outbox.held.correction": ["Offline — fix saved on reconnect", "오프라인 — 다시 연결되면 수정을 저장합니다"],
  "outbox.held.fallback": ["Offline — sent on reconnect", "오프라인 — 다시 연결되면 보냅니다"],
  "outbox.lost.stop": ["Meeting not saved — restart Malbit", "회의가 저장되지 않음 — Malbit을 다시 시작하세요"],
  "outbox.lost.term": ["Term not added — offline", "용어 추가 안 됨 — 오프라인"],
  "outbox.lost.note": ["Note not sent — Malbit is disconnected.", "메모가 전송되지 않았습니다. Malbit 연결이 끊겼습니다."],
  "outbox.lost.correction": ["Correction not saved — offline", "수정 저장 안 됨 — 오프라인"],
  "outbox.lost.chatCancel": ["Stop not confirmed — reconnect", "중지 확인 안 됨 — 다시 연결하세요"],
  "outbox.lost.fallback": ["Not sent — offline", "전송 안 됨 — 오프라인"],
  "chat.abstain.noEvidence": ["Nothing matched your sources", "선택한 자료에서 일치하는 내용 없음"],
  "chat.abstain.modelUnavailable": ["Model didn't answer", "모델이 답하지 않음"],
  "chat.abstain.unparseable": ["Answer discarded — unreadable", "답변 폐기 — 읽을 수 없음"],
  "chat.abstain.modelDeclined": ["Sources don't answer this", "선택한 자료로는 답할 수 없음"],
  "chat.abstain.noSupportedClause": ["Answer discarded — unverified", "답변 폐기 — 확인되지 않음"],
  "chat.abstain.fallback": ["No supported answer", "근거 있는 답변 없음"],
  // Wrap-up redesign (2026-12-13): the meeting-document buttons.
  "wrapup.docs.group": ["Meeting documents", "회의 문서"],
  "wrapup.docs.minutes": ["Meeting minutes", "회의록"],
  "wrapup.docs.actionItems": ["Action items", "할 일"],
  "wrapup.docs.openMinutes": ["Open meeting minutes", "회의록 열기"],
  "wrapup.docs.openActionItems": ["Open action items", "할 일 열기"],
  "wrapup.docs.empty": ["Nothing to put in this document.", "문서에 담을 내용이 없습니다."],
  "wrapup.docs.failed": ["Couldn't create — try again", "만들지 못함 — 다시 시도하세요"],
  "plain.liveLatest": ["Latest ↓", "최신 ↓"],
} as const satisfies Record<string, readonly [string, string]>;

export type UiMessageKey = keyof typeof MESSAGE_COPY;
const en = {} as Record<UiMessageKey, string>;
const ko = {} as Record<UiMessageKey, string>;
for (const [key, [english, korean]] of Object.entries(MESSAGE_COPY)) {
  en[key as UiMessageKey] = english;
  ko[key as UiMessageKey] = korean;
}
export const UI_COPY: Readonly<Record<UiLanguage, Readonly<Record<UiMessageKey, string>>>> = {
  en,
  ko,
};

export function uiMessage(language: UiLanguage, key: UiMessageKey): string {
  return UI_COPY[language][key];
}

/** A producer-owned message identity plus its English diagnostic text.
 * Renderers translate the identity through `UI_COPY`; the English field is
 * retained for logs, tests, and backwards-compatible persisted diagnostics. */
export interface KeyedUiMessage {
  key: UiMessageKey;
  english: string;
}

export function keyedUiMessage(key: UiMessageKey): KeyedUiMessage {
  return { key, english: UI_COPY.en[key] };
}

export function renderKeyedUiMessage(
  language: UiLanguage,
  message: KeyedUiMessage,
): string {
  return UI_COPY[language][message.key];
}

/**
 * UI-language helpers. Meeting content is deliberately excluded: transcript,
 * notes, document titles, quotes, and user-authored instructions must remain
 * exactly as recorded. Only Malbit-authored interface copy goes through here.
 */
export function uiText(language: UiLanguage, english: string, korean: string): string {
  return language === "ko" ? korean : english;
}

export function uiLocale(language: UiLanguage): "en-US" | "ko-KR" {
  return language === "ko" ? "ko-KR" : "en-US";
}

export function formatUiDate(
  value: Date,
  language: UiLanguage,
  options: Intl.DateTimeFormatOptions,
): string {
  return value.toLocaleDateString(uiLocale(language), options);
}

export function formatUiTime(
  value: Date,
  language: UiLanguage,
  options: Intl.DateTimeFormatOptions,
): string {
  return value.toLocaleTimeString(uiLocale(language), options);
}

export function formatElapsed(totalSeconds: number): string {
  const seconds = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const remainder = seconds % 60;
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`
    : `${minutes}:${String(remainder).padStart(2, "0")}`;
}

/** Translate the small, finite set of renderer-authored error lines.
 * Unknown text is preserved because it may be a diagnostic or user/source
 * content; inventing a translation would hide the original failure detail. */
export function translateUiMessage(language: UiLanguage, message: string): string {
  if (language !== "ko") return message;
  const exact: Record<string, string> = {
    "Malbit could not read the saved instructions.": "저장된 답변 지침을 읽을 수 없습니다.",
    "Document record unreadable": "문서 기록을 읽을 수 없음",
    "Finish the meeting first": "회의를 먼저 마치세요",
    "Connection changed — reopen Settings": "연결이 바뀜 — 설정을 다시 여세요",
    "No space left on device": "기기의 저장 공간이 부족합니다.",
    "Answer unreadable": "답변을 읽을 수 없음",
  };
  return exact[message] ?? message;
}

/**
 * Renderer failures may contain raw OS/helper diagnostics that are valuable
 * for support but must not make Korean mode look half-translated. Show a
 * stable localized summary first and retain the verbatim diagnostic behind a
 * deliberately opened details control.
 */
export function localizeUiDiagnostic(
  language: UiLanguage,
  message: string,
  koreanFallback: string,
): { summary: string; rawDetail: string | null } {
  if (language !== "ko" || /[\u3131-\uD79D]/.test(message)) {
    return { summary: message, rawDetail: null };
  }
  const translated = translateUiMessage(language, message);
  return {
    summary: translated === message ? koreanFallback : translated,
    rawDetail: message,
  };
}
