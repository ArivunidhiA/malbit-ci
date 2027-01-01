import { useEffect, useRef, useState } from "react";
import { openArtifactOrRevealDir } from "../lib/artifactOpen";
import { useAppStore } from "../stores/appStore";
import { storageEpoch } from "../lib/storageEpoch";
import { uiText } from "../lib/uiLanguage";
import type { UiLanguage } from "../types";

type DocumentFile = "minutes.docx" | "open_items.xlsx";
type Notice = {
  sessionId: string;
  epoch: number;
  file: DocumentFile;
  outcome: "refused" | "revealed" | "failed";
};

export function useMeetingDocumentOpen(
  sessionId: string | null, language: UiLanguage, surface: "archive" | "wrapup",
) {
  const [notice, setNotice] = useState<Notice | null>(null);
  const request = useRef(0);
  useEffect(() => () => { request.current += 1; }, [sessionId]);

  const openDocument = async (file: DocumentFile) => {
    if (!sessionId) return;
    const token = ++request.current;
    const epoch = storageEpoch();
    const ownsOpen = () => {
      const state = useAppStore.getState();
      const visible = surface === "archive"
        ? state.showSessions && state.viewedSessionId === sessionId && !state.isRecording && !state.capturePending
        : state.wrapUp?.sessionId === sessionId && !state.isCollapsed && !state.showOnboarding;
      return visible && token === request.current && epoch === storageEpoch();
    };
    if (!ownsOpen()) return;
    setNotice(null);
    const outcome = await openArtifactOrRevealDir(sessionId, file, ownsOpen);
    if (!ownsOpen() || outcome === "opened" || outcome === "cancelled") return;
    setNotice({ sessionId, epoch, file, outcome });
  };

  const current = notice?.sessionId === sessionId && notice.epoch === storageEpoch() ? notice : null;
  let openNotice: { text: string; role: "alert" | "status" } | null = null;
  if (current) {
    const minutes = current.file === "minutes.docx";
    const t = (en: string, ko: string) => uiText(language, en, ko);
    if (current.outcome === "refused") {
      openNotice = { role: "alert", text: minutes
        ? t("Malbit could not verify these meeting minutes for opening.", "열기 전에 이 회의록을 확인할 수 없습니다.")
        : t("Malbit could not verify these action items for opening.", "열기 전에 이 할 일을 확인할 수 없습니다.") };
    } else if (current.outcome === "revealed") {
      openNotice = { role: "status", text: t(
        "Opened the meeting folder because the document could not be opened.",
        "문서를 열 수 없어 회의 폴더를 열었습니다.",
      ) };
    } else {
      openNotice = { role: "alert", text: minutes
        ? t("Couldn’t open the meeting minutes or their folder.", "회의록과 회의 폴더를 열 수 없습니다.")
        : t("Couldn’t open the action items or their folder.", "할 일 문서와 회의 폴더를 열 수 없습니다.") };
    }
  }
  return { openDocument, openNotice: current && openNotice ? { ...openNotice, file: current.file } : null };
}
