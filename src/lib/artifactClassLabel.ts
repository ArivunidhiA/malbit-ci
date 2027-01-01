import type { UiLanguage } from "../types";

/** Human-facing names for the backend's stable purge taxonomy. */
export function artifactClassLabel(language: UiLanguage, value: string): string {
  const labels: Record<string, readonly [string, string]> = {
    audio: ["Audio", "오디오"],
    transcript: ["Transcript", "대화 기록"],
    journal: ["Processing history", "처리 기록"],
    projection: ["Generated meeting data", "생성된 회의 데이터"],
    pcm: ["Working audio", "처리용 오디오"],
    recovery: ["Recovery data", "복구 데이터"],
    wal: ["Database recovery data", "데이터베이스 복구 데이터"],
    temp: ["Temporary data", "임시 데이터"],
    lock: ["Processing lock", "처리 잠금"],
    session_record: ["Meeting record", "회의 기록"],
    user_artifact: ["Meeting files", "회의 파일"],
    export: ["Exported files", "내보낸 파일"],
    unknown: ["Other meeting data", "기타 회의 데이터"],
    session_dir: ["Meeting folder", "회의 폴더"],
    directory: ["Data folder", "데이터 폴더"],
    learning_queue: ["Learning queue", "학습 대기 데이터"],
    export_root: ["Export folder", "내보내기 폴더"],
    external_artifact: ["Linked meeting file", "연결된 회의 파일"],
    search_index: ["Search index", "검색 색인"],
    meeting_memory: ["Meeting memory", "회의 기억 데이터"],
    voiceprint: ["Speaker profile", "화자 프로필"],
    term_candidates: ["Term candidates", "용어 후보"],
  };
  const pair = labels[value];
  if (pair) return language === "ko" ? pair[1] : pair[0];
  if (language === "ko") return "기타 회의 데이터";
  return value
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}
