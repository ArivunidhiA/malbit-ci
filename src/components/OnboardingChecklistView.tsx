import { CheckCircle2, Download, Loader2, Pause, Play, RefreshCw, Square, X, XCircle } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { deriveHealthView } from "../lib/health";
import { buildChecklist, checklistAllOk, type ChecklistItem } from "../lib/checklist";
import type { AppState } from "../stores/types";
import { useAppStore } from "../stores/appStore";
import type { RuntimeStatus } from "../lib/services";
import type { UiLanguage } from "../types";
import { invokeMalbit } from "../lib/tauriInvoke";
import { isNoticeKey, noticeText } from "../lib/notices";
import { renderKeyedUiMessage, uiMessage, uiText } from "../lib/uiLanguage";

interface Props extends Pick<AppState, "connectionStatus" | "sidecarReady" | "health" | "polledHealth" | "micError" | "sidecarError" | "sidecarErrorCode"> {
  language: UiLanguage;
  runtime: RuntimeStatus | null;
  modelAction: "installing" | "paused" | null;
  servicesAvailable: boolean;
  restarting: boolean;
  dismiss: () => void;
  handleRestart: () => Promise<void>;
  handleOpenRecordings: () => Promise<void>;
  installModels: (resume?: boolean) => Promise<void>;
  pauseModels: () => Promise<void>;
  cancelModels: () => Promise<void>;
}

function ItemIcon({ state }: { state: ChecklistItem["state"] }) {
  if (state === "ok") return <CheckCircle2 size={14} className="shrink-0 text-white/70" />;
  if (state === "fail") return <XCircle size={14} className="shrink-0 text-white" />;
  return <Loader2 size={14} className="shrink-0 animate-spin text-white/70" />;
}


export function OnboardingChecklistView(props: Props) {
  const { language, runtime, modelAction, servicesAvailable, restarting,
    connectionStatus, sidecarReady, health, polledHealth, micError, sidecarError, sidecarErrorCode,
    dismiss, handleRestart, handleOpenRecordings, installModels, pauseModels, cancelModels } = props;
  const [permissionError, setPermissionError] = useState(false);
  const [permissions, setPermissions] = useState<{ microphone: string; system_audio: string } | null>(null);
  useEffect(() => {
    let request = 0;
    const refresh = async () => {
      const current = ++request;
      const status = await invokeMalbit<{ microphone: string; system_audio: string }>("capture_permission_status").catch(() => null);
      if (current === request) setPermissions(status);
    };
    void refresh();
    window.addEventListener("focus", refresh);
    return () => {
      request += 1;
      window.removeEventListener("focus", refresh);
    };
  }, []);
  const items = useMemo(() => {
    const view = deriveHealthView({
      connectionStatus,
      sidecarReady,
      wsHealth: health,
      polledSidecar: polledHealth.sidecar,
      polledOllama: polledHealth.ollama,
    });
    return buildChecklist({
      connectionStatus,
      sidecarReady,
      ollamaLevel: view.ollama.level,
      micError: null,
      microphonePermission: permissions?.microphone,
      systemAudioPermission: permissions?.system_audio,
      // N-4: the sidecar already reported a speech-model load failure and the
      // store already held it; the checklist just never asked, so the row sat
      // on "Loading Whisper…" forever for a user whose weights were never
      // downloaded.
      sttError: sidecarErrorCode === "speech_model_load_failed" ? sidecarError : null,
    });
  }, [connectionStatus, sidecarReady, health, polledHealth, permissions,
      sidecarError, sidecarErrorCode]);
  // Without the speech runtime there is nothing to install, start or restart here.
  const speechNotIncluded = useAppStore((s) => s.speechNotIncluded);
  const modelsRequired = !speechNotIncluded && runtime?.bundled === true;
  const modelsReady = !modelsRequired || runtime?.model_ready === true;
  const profileReady = !modelsRequired || runtime?.device_profile?.selection?.valid === true;
  const policyReady = !modelsRequired || runtime?.managed_policy?.valid !== false;
  const recordingAllowed = runtime?.managed_policy?.recording_enabled !== false
    && runtime?.managed_policy?.require_content_encryption !== true;
  const allOk = !micError && checklistAllOk(items) && modelsReady && profileReady && policyReady && recordingAllowed;
  const modelProgress = runtime?.model_progress;
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const localizedChecklist = (item: ChecklistItem): ChecklistItem => ({
    ...item,
    label: renderKeyedUiMessage(language, { key: item.labelKey, english: item.label }),
    hint: item.hintKey
      ? renderKeyedUiMessage(language, { key: item.hintKey, english: item.hint })
      : "",
  });
  const missingItems = items.filter((item) => item.state !== "ok" && item.id !== "sidecar");
  const missingAudio = missingItems.filter((item) => item.id === "mic" || item.id === "computerAudio");
  const missingModels = speechNotIncluded ? []
    : missingItems.filter((item) => item.id === "model" || item.id === "ollama");
  const openPrivacySettings = async (command: "open_microphone_settings" | "open_screen_recording_settings") => {
    setPermissionError(false);
    try {
      await invokeMalbit(command);
    } catch {
      setPermissionError(true);
    }
  };
  const modelPercent = modelProgress && modelProgress.total_bytes > 0
    ? Math.min(100, Math.round((modelProgress.downloaded_bytes / modelProgress.total_bytes) * 100))
    : 0;
  const modelProgressLabel = modelProgress
    ? language === "ko"
      ? ({
          idle: "대기 중",
          preflight: "설치 준비 확인 중",
          downloading: "모델 다운로드 중",
          verifying: "다운로드 확인 중",
          smoke_test: "로컬 모델 확인 중",
          installed: "설치 완료",
          paused: "일시 정지됨",
          cancelled: "취소됨",
          failed: "설치 실패",
        } as const)[modelProgress.phase]
      : modelProgress.detail ?? modelProgress.artifact ?? modelProgress.phase.replace("_", " ")
    : "";

  const renderChecklistItem = (rawItem: ChecklistItem) => {
    const item = localizedChecklist(rawItem);
    return <div key={item.id} className="flex items-start gap-2.5">
      <div className="mt-0.5">
        <ItemIcon state={item.state} />
      </div>
      <div className="min-w-0 flex-1">
        <div className="text-xs text-white/85">{item.label}</div>
        {item.hint && !(item.state === "fail" && (item.id === "computerAudio" || (item.id === "mic" && permissions?.microphone === "denied"))) && (
          <div className="mt-0.5 text-[11px] leading-snug text-white/40">
            {item.hint}
          </div>
        )}
      </div>
      {item.state === "fail" && (item.id === "computerAudio" || (item.id === "mic" && permissions?.microphone === "denied")) && (
        <button type="button"
          onClick={() => void openPrivacySettings(item.id === "mic" ? "open_microphone_settings" : "open_screen_recording_settings")}
          className="glass-button shrink-0 px-2 py-0.5 text-[11px]">
          {item.id === "mic" ? t("Open microphone settings", "마이크 설정 열기")
            : t("Open computer audio settings", "컴퓨터 오디오 설정 열기")}
        </button>
      )}
      {item.id === "sidecar" && item.state === "fail" && servicesAvailable && (
        <button
          type="button"
          onClick={handleRestart}
          disabled={restarting}
          className="glass-button flex shrink-0 items-center gap-1 px-2 py-0.5 text-[11px] disabled:opacity-50"
        >
          <RefreshCw size={10} className={restarting ? "animate-spin" : ""} />
          {t("Restart", "다시 시작")}
        </button>
      )}
    </div>;
  };

  return <>
            <button
              type="button"
              onClick={dismiss}
              aria-label={t("Dismiss checklist", "확인 목록 닫기")}
              className="icon-button absolute right-2 top-2 text-white/30 transition-colors hover:text-white/70"
            >
              <X size={14} />
            </button>
            <section
              aria-labelledby="retention-disclosure-heading"
              className="mt-1 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-lg border border-white/10 bg-white/[0.04] p-2.5"
            >
              <h3 id="retention-disclosure-heading" className="w-full text-[13px] font-medium text-white/90">
                {uiMessage(language, "onboarding.retentionHeading")}
              </h3>
              <p className="text-xs text-white/75">
                {uiMessage(language, "onboarding.retentionBody")}
              </p>
              <button
                type="button"
                onClick={handleOpenRecordings}
                className="glass-button px-2.5 py-1 text-[11px]"
              >
                {uiMessage(language, "onboarding.openRecordingsFolder")}
              </button>
            </section>
            {(missingItems.length > 0 || (modelsRequired && !modelsReady)) && (
              <section aria-label={t("Missing local prerequisites", "미완료 로컬 필수 항목")} className="mt-2 space-y-2">
                {missingAudio.length > 0 && (
                  <div className="space-y-1">
                    <h3 className="text-xs font-medium text-white/85">{t("Audio permissions", "오디오 권한")}</h3>
                    {missingAudio.map(renderChecklistItem)}
                  </div>
                )}
                {(missingModels.length > 0 || (modelsRequired && !modelsReady)) && (
                  <div className="space-y-1">
                    <h3 className="text-xs font-medium text-white/85">{t("Local models", "로컬 모델")}</h3>
              {modelsRequired && !modelsReady && (
                <div className="rounded-lg border border-white/10 bg-white/[0.03] p-2">
                  <div className="flex items-start gap-2">
                    {modelAction === "installing" || runtime?.model_installing ? (
                      <Loader2 size={14} className="mt-0.5 shrink-0 animate-spin text-white/70" />
                    ) : (
                      <Download size={14} className="mt-0.5 shrink-0 text-white/50" />
                    )}
                    <div className="flex min-w-0 flex-1 flex-wrap items-center justify-between gap-x-2">
                      <div className="text-xs text-white/85">{t("Local speech and translation models", "로컬 음성 및 번역 모델")}</div>
                      {runtime?.platform !== "windows" && <div className="order-last w-full text-[11px] leading-snug text-white/40">
                        {t("Needs Apple Silicon, 18 GB RAM", "Apple Silicon, 18GB RAM 필요")}
                      </div>}
                      {modelProgress && modelProgress.phase !== "idle" && (
                        <div className="order-last mt-2 w-full">
                          <div className="mb-1 flex justify-between text-[10px] text-white/45">
                            <span>{modelProgressLabel}</span>
                            {modelProgress.total_bytes > 0 && <span>{modelPercent}%</span>}
                          </div>
                          <div className="h-1 overflow-hidden rounded-full bg-white/10">
                            <div
                              className="h-full rounded-full bg-white/70 transition-[width]"
                              style={{ width: `${modelProgress.total_bytes > 0 ? modelPercent : modelProgress.phase === "installed" ? 100 : 8}%` }}
                            />
                          </div>
                        </div>
                      )}
                      <div className="flex flex-wrap gap-1.5">
                          {modelAction === "installing" || runtime?.model_installing ? (
                            <button type="button" onClick={pauseModels} className="glass-button flex items-center gap-1 px-2 py-0.5 text-[11px]">
                              <Pause size={10} /> {t("Pause", "일시 정지")}
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={runtime?.managed_policy?.disable_model_downloads}
                              onClick={() => void installModels(modelAction === "paused" || runtime?.model_paused)}
                              className="glass-button flex items-center gap-1 px-2 py-0.5 text-[11px] disabled:cursor-not-allowed disabled:opacity-40"
                            >
                              <Play size={10} /> {modelAction === "paused" || runtime?.model_paused ? t("Resume", "계속") : t("Install", "설치")}
                            </button>
                          )}
                          {(modelAction || runtime?.model_installing) && (
                            <button type="button" onClick={cancelModels} className="glass-button flex items-center gap-1 px-2 py-0.5 text-[11px]">
                              <Square size={9} /> {t("Cancel", "취소")}
                            </button>
                          )}
                      </div>
                    </div>
                  </div>
                </div>
              )}
                    {missingModels.map(renderChecklistItem)}
                  </div>
                )}
                {permissionError && <p role="status" className="text-[11px] text-white/70">
                  {t("Can’t open settings", "설정을 열 수 없음")}
                </p>}
              </section>
            )}
            {modelsRequired && !profileReady && (
              <p role="status" className="mt-3 text-[11px] leading-snug text-white/70">
                {t("This computer can’t run Malbit", "이 컴퓨터에서는 Malbit을 실행할 수 없음")}
              </p>
            )}
            {isNoticeKey(micError) && <p className="mt-3 text-[11px] leading-snug text-white/70">{noticeText(micError, language)}</p>}
            {items.filter((item) => item.id === "sidecar" && item.state !== "ok").map(renderChecklistItem)}

            <button
              type="button"
              onClick={dismiss}
              className={`mt-2 w-full rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                allOk
                  ? "border-white bg-white text-black hover:bg-white/90"
                  : "border-white/10 bg-white/5 text-white/60 hover:bg-white/10"
              }`}
            >
              {allOk ? t("Continue to Malbit", "Malbit으로 계속") : t("Close for now", "지금은 닫기")}
            </button>

  </>;
}
