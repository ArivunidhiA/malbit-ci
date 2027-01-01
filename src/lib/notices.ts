import { isFinishedMeetingBanner } from "./commandOutbox";
import type { ReliabilityIncidents } from "../stores/slices/uiSlice";
import type { UiLanguage } from "../types";

/**
 * The only notices Malbit ever shows. A notice appears when the user must act
 * or something is actually lost; it never reports internal state (saving,
 * processing, connecting, warming up, storage level, model loading).
 * One short line each, shown below the panel, never over captions.
 */
export const NOTICES = {
  micPermission: { en: "Microphone access needed", ko: "마이크 권한 필요" },
  screenAudioPermission: { en: "Screen audio unavailable", ko: "화면 오디오 사용 불가" },
  recordingStopped: { en: "Recording stopped", ko: "녹음 중지됨" },
  micStopped: { en: "Microphone stopped", ko: "마이크 중지됨" },
  screenAudioStopped: { en: "Screen audio stopped", ko: "화면 오디오 중지됨" },
  diskFull: { en: "Disk full — recording stopped", ko: "디스크 가득 참 — 녹음 중지됨" },
  stopNotConfirmed: { en: "Stop not confirmed", ko: "중지 확인 안 됨" },
  cannotStart: { en: "Malbit can't start", ko: "Malbit을 시작할 수 없음" },
  diskLow: { en: "Disk space almost full", ko: "디스크 공간 거의 없음" }, // added on Windows: warns before the write fails
  micChanged: { en: "Microphone changed", ko: "마이크 변경됨" }, // added on Windows: chosen mic is gone, default is recording
  speechMissing: { en: "Speech not included", ko: "음성 인식 없음" }, // added on Windows: this build has no speech model
  closeAgain: { en: "Close again to quit", ko: "다시 닫으면 종료" },
} as const;

export type NoticeKey = keyof typeof NOTICES;
export const NOTICE_KEYS = Object.keys(NOTICES) as NoticeKey[];

export function noticeText(key: NoticeKey, language: UiLanguage): string {
  return language === "ko" ? NOTICES[key].ko : NOTICES[key].en;
}

export function isNoticeKey(value: unknown): value is NoticeKey {
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(NOTICES, value);
}

/** What the user can do about a notice, if anything. */
export type NoticeAction = "stop-again" | "restart" | "dismiss";

export interface ActiveNotice {
  key: NoticeKey;
  action?: NoticeAction;
}

export interface NoticeInput {
  stopFailed: boolean;
  micError: NoticeKey | null;
  sidecarError: string | null;
  sidecarErrorCode: unknown;
  connectionStatus: "connected" | "connecting" | "disconnected" | "error";
  startingUp: boolean;
  isRecording: boolean;
  capturePending: boolean;
  meetingCaptureMode: string | null;
  /** A required capture channel that has stopped delivering audio. */
  interrupted: { mic: boolean; system: boolean };
  incidents: ReliabilityIncidents;
  /** Windows: free space is low or critical. */
  diskLow?: boolean;
  /** Windows: the chosen microphone is not connected; the system default is used. */
  micChanged?: boolean;
  /** Windows: this build ships without speech recognition. */
  speechNotIncluded?: boolean;
}

const SPOOL_WRITE_FAILED = "Audio could not be written to the recovery spool";

/**
 * The single notice to show right now, or null. Everything here is derived from
 * state, so it disappears the moment the state that caused it ends.
 */
export function deriveNotice(input: NoticeInput): ActiveNotice | null {
  if (input.stopFailed) return { key: "stopNotConfirmed", action: "stop-again" };
  if (isFinishedMeetingBanner(input.sidecarErrorCode)) return { key: "recordingStopped" };
  if (input.sidecarError?.startsWith(SPOOL_WRITE_FAILED)) return { key: "diskFull" };
  if (isNoticeKey(input.micError)) return { key: input.micError, action: "dismiss" };
  const { captureRecovery, engineRestarted } = input.incidents;
  if (captureRecovery) {
    return { key: captureRecovery.source === "mic" ? "micStopped"
      : captureRecovery.source === "system" ? "screenAudioStopped" : "recordingStopped" };
  }
  if (engineRestarted) return { key: "recordingStopped" };
  if (input.isRecording) {
    if (input.interrupted.mic && input.interrupted.system) return { key: "recordingStopped" };
    if (input.interrupted.mic) return { key: "micStopped" };
    if (input.interrupted.system) return { key: "screenAudioStopped" };
    if (input.meetingCaptureMode === "system-only") return { key: "micStopped" };
    if (input.meetingCaptureMode === "mic-only") return { key: "screenAudioStopped" };
  }
  if (input.speechNotIncluded && !input.isRecording) return { key: "speechMissing" };
  const engineDown = input.connectionStatus === "disconnected" || input.connectionStatus === "error";
  if (!input.isRecording && !input.capturePending && !input.startingUp
    && (engineDown || input.sidecarErrorCode === "speech_model_load_failed")) {
    return { key: "cannotStart", action: "restart" };
  }
  if (input.micChanged) return { key: "micChanged" };
  if (input.diskLow) return { key: "diskLow" };
  return null;
}
