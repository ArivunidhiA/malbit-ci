import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { PanelTransition } from "./PanelTransition";
import { X } from "lucide-react";
import { ask as askDialog, open as openDialog } from "@tauri-apps/plugin-dialog";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import type { MeetingArtifacts, MeetingRole, MeetingType } from "../types";
import {
  listAudioInputs,
  type AudioInput,
} from "../lib/audioDevices";
import { SuggestedTerms } from "./SuggestedTerms";
import { TermCandidates } from "./TermCandidates";
import {
  openRecordingsDir,
  runtimeStatus,
  setUpdateChannel,
} from "../lib/services";
import { updateCheck, updateDownload, updateInstall, confirmInstall, type UpdateChannel } from "../lib/updateManager";
import { DEFAULT_KNOWLEDGE_PROJECT_ID } from "../stores/slices/knowledgeSlice";
import { useDialog } from "../hooks/useDialog";
import { localizeUiDiagnostic, uiText } from "../lib/uiLanguage";
import { nextActionRequestId } from "../lib/actionRequestId";
import { invokeMalbit } from "../lib/tauriInvoke";
import { lostNotice, type SendOutcome } from "../lib/commandOutbox";
import { cancelStorageCommand, prepareStorageCommand } from "../lib/storageProtocol";
import { MeetingDetectionControl } from "./MeetingDetectionControl";
import { createMeetingDetectionBridge, type MeetingDetectionBridge } from "../lib/meetingDetectionBridge";

interface SettingsPanelProps {
  sendCommand: (data: Record<string, unknown>) => SendOutcome;
  meetingDetection?: MeetingDetectionBridge;
}

type SettingsTab = "recording" | "appearance" | "files";
const PROTECTION_ACK_TIMEOUT_MS = 10_000;
const DICTIONARY_RETRY_TIMEOUT_MS = 10_000;
const SETTINGS_TAB_KEY = "malbit.settings.active-tab.v1";
const LEGACY_UPDATE_CHANNEL_KEY = "malbit.update.channel";
const SETTINGS_TABS: SettingsTab[] = ["recording", "appearance", "files"];
// Opens as tall as the window allows so no tab has to scroll; can be dragged down.
const MIN_SETTINGS_HEIGHT = 1 / 3;
const MAX_SETTINGS_HEIGHT = 1;
const DEFAULT_SETTINGS_HEIGHT = MAX_SETTINGS_HEIGHT;

function savedSettingsTab(): SettingsTab {
  try {
    const value = localStorage.getItem(SETTINGS_TAB_KEY);
    if (SETTINGS_TABS.includes(value as SettingsTab)) return value as SettingsTab;
  } catch {
    // A read-only WebView still gets the safe default.
  }
  return "recording";
}

function legacyUpdateChannel(): UpdateChannel | null {
  try {
    const value = localStorage.getItem(LEGACY_UPDATE_CHANNEL_KEY);
    return value === "pilot" || value === "stable" ? value : null;
  } catch {
    return null;
  }
}

function clearLegacyUpdateChannel(): void {
  try {
    localStorage.removeItem(LEGACY_UPDATE_CHANNEL_KEY);
  } catch {
    // Native config is authoritative; an unavailable WebView store is benign.
  }
}

// Kept as the frontend copy of sidecar/config.py's artifact-role contract.
// The UI now exposes the actual files directly instead of asking users to
// interpret meeting-role language.
export const ROLE_PRESETS: Record<Exclude<MeetingRole, "custom">, MeetingArtifacts> = {
  participant: { summary: false, minutes: false, open_items: false,
                 notes: false, documents: false },
  notetaker: { summary: true, minutes: false, open_items: false,
               notes: true, documents: true },
  owner: { summary: true, minutes: true, open_items: true,
           notes: true, documents: true },
};

const NOTE_TEMPLATES = [
  ["other", "General notes", "일반 회의록"],
  ["quality_review", "Quality review", "품질 검토"],
  ["change_control", "Change control", "변경 관리"],
  ["daily_production", "Daily production", "일일 생산"],
  ["supplier", "Supplier", "협력사"],
  ["maintenance", "Maintenance", "설비 보전"],
] as const;

function sidecarOwnsLiveSession(state: {
  isRecording: boolean;
  capturePending: boolean;
  activeSessionId: string | null;
  stopPendingSessionId: string | null;
  sessionLifecycle: { state: string };
}): boolean {
  return state.isRecording
    || state.capturePending
    || state.activeSessionId !== null
    || state.stopPendingSessionId !== null
    || state.sessionLifecycle.state === "starting"
    || state.sessionLifecycle.state === "recording"
    || state.sessionLifecycle.state === "quiescing"
    || state.sessionLifecycle.state === "sealed"
    || state.sessionLifecycle.state === "finalizing";
}

export function SettingsPanel({ sendCommand, meetingDetection }: SettingsPanelProps) {
  const [emptyDetectionBridge] = useState(createMeetingDetectionBridge);
  const detectionBridge = meetingDetection ?? emptyDetectionBridge;
  const detectionController = useSyncExternalStore(detectionBridge.subscribe, detectionBridge.get);
  // 2026-08-06 audit (L-4): selector form, not a bare `useAppStore()` — see
  // the note in stores/appStore.ts for why that matters here.
  const {
    settings,
    updateSettings,
    flushSettingsWrites,
    showSettings,
    setShowSettings,
    isRecording,
    capturePending,
    connectionStatus,
    activeSessionId,
    stopPendingSessionId,
    sessionLifecycle,
    learnedRewrites,
    retention,
    retentionDaysDraft: retentionDays,
    setRetentionDaysDraft: setRetentionDays,
    syncRetentionDraftAuthority,
    retentionPreview,
    dismissRetentionPreview,
    knowledgeProjects,
    knowledgeInstructionDrafts,
    setKnowledgeInstructionDraft,
    knowledgeSources,
    knowledgeHealth,
    knowledgeBusy,
    knowledgeError,
    clearKnowledgeNotice,
  } = useAppStore(
    useShallow((s) => ({
      settings: s.settings, updateSettings: s.updateSettings, flushSettingsWrites: s.flushSettingsWrites,
      showSettings: s.showSettings,
      setShowSettings: s.setShowSettings,
      isRecording: s.isRecording, capturePending: s.capturePending,
      connectionStatus: s.connectionStatus,
      activeSessionId: s.activeSessionId,
      stopPendingSessionId: s.stopPendingSessionId,
      sessionLifecycle: s.sessionLifecycle,
      learnedRewrites: s.learnedRewrites, retention: s.retention,
      retentionDaysDraft: s.retentionDaysDraft,
      setRetentionDaysDraft: s.setRetentionDaysDraft,
      syncRetentionDraftAuthority: s.syncRetentionDraftAuthority,
      retentionPreview: s.retentionPreview,
      dismissRetentionPreview: s.dismissRetentionPreview,
      knowledgeProjects: s.knowledgeProjects, knowledgeSources: s.knowledgeSources,
      knowledgeInstructionDrafts: s.knowledgeInstructionDrafts,
      setKnowledgeInstructionDraft: s.setKnowledgeInstructionDraft,
      knowledgeHealth: s.knowledgeHealth, knowledgeBusy: s.knowledgeBusy,
      knowledgeError: s.knowledgeError,
      clearKnowledgeNotice: s.clearKnowledgeNotice,
    }))
  );
  const dictionaryUpdate = useAppStore((s) => s.dictionaryUpdate);
  const expireDictionaryUpdate = useAppStore((s) => s.expireDictionaryUpdate);
  const dictionaryRetryId = dictionaryUpdate && "requestId" in dictionaryUpdate
    ? dictionaryUpdate.requestId : null;
  const dictionaryActivationBlocked = dictionaryUpdate !== null && dictionaryUpdate.phase !== "write-refused";
  const termWriteReplies = useAppStore((s) => s.termWriteReplies);
  const [protection, setProtection] = useState<
    { term: string; requestId: string } | { term: string; saved: boolean } | null
  >(null);
  const protectionPending = protection !== null && "requestId" in protection;
  const protectionReply = protectionPending && termWriteReplies.find((reply) =>
    reply.command === "glossary_term" && reply.requestId === protection.requestId);
  useEffect(() => {
    if (!protectionPending) return;
    const { term } = protection;
    if (protectionReply) {
      setProtection({ term, saved: protectionReply.ok });
      return;
    }
    const timer = window.setTimeout(() => {
      setProtection({ term, saved: false });
    }, PROTECTION_ACK_TIMEOUT_MS);
    return () => window.clearTimeout(timer);
  }, [protection, protectionPending, protectionReply]);

  const [releaseBusy, setReleaseBusy] = useState(false);
  const updateActionInFlight = useRef(false);
  const knowledgeDialogInFlight = useRef(false);
  const [knowledgeDialogOpen, setKnowledgeDialogOpen] = useState(false);
  const [updateChannel, setUpdateChannelState] = useState<UpdateChannel>("stable");
  const [updateChannelBusy, setUpdateChannelBusy] = useState(true);
  const [activeTab, setActiveTabState] = useState<SettingsTab>(savedSettingsTab);
  const [settingsHeight, setSettingsHeight] = useState(DEFAULT_SETTINGS_HEIGHT);
  const resizeStart = useRef<{ pointerId: number; y: number; heightPx: number; containingHeight: number } | null>(null);
  const settingsBodyRef = useRef<HTMLDivElement | null>(null);
  // 2026-08-08 audit (F-18): the inputs this Mac actually has.
  const [inputs, setInputs] = useState<AudioInput[]>([]);
  const knowledgeInstructions = knowledgeInstructionDrafts.get(DEFAULT_KNOWLEDGE_PROJECT_ID)
    ?? knowledgeProjects.find((project) => project.projectId === DEFAULT_KNOWLEDGE_PROJECT_ID)?.instructions
    ?? "";
  const [permissions, setPermissions] = useState<{
    microphone: string;
    system_audio: string;
  } | null>(null);
  const language = settings.uiLanguage;
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const closeSettings = useCallback(() => setShowSettings(false), [setShowSettings]);
  const dialogRef = useDialog(showSettings, closeSettings);
  const containingHeight = () => {
    let element = dialogRef.current?.parentElement ?? null;
    while (element && getComputedStyle(element).position === "static") element = element.parentElement;
    return element?.clientHeight ?? 0;
  };
  const setPanelHeight = (height: number) => {
    const basis = containingHeight();
    const dock = 0.5 * parseFloat(getComputedStyle(document.documentElement).fontSize);
    const max = basis ? Math.min(MAX_SETTINGS_HEIGHT, (basis - dock) / basis) : MAX_SETTINGS_HEIGHT;
    const next = Math.min(max, Math.max(MIN_SETTINGS_HEIGHT, height));
    if (dialogRef.current) dialogRef.current.style.height = `${next * 100}%`;
    return next;
  };
  useEffect(() => {
    if (showSettings) setSettingsHeight(DEFAULT_SETTINGS_HEIGHT);
  }, [showSettings]);
  const captureLocked = isRecording || capturePending;
  const socketMutationCaptureLocked = sidecarOwnsLiveSession({
    isRecording,
    capturePending,
    activeSessionId,
    stopPendingSessionId,
    sessionLifecycle,
  });
  const sidecarConnected = connectionStatus === "connected";
  const socketMutationLocked = socketMutationCaptureLocked || !sidecarConnected;
  const socketMutationTitle = socketMutationCaptureLocked
    ? t(
      "Available after the meeting finishes",
      "회의가 끝난 후 사용할 수 있습니다",
    )
    : !sidecarConnected
      ? t(
        "Reconnect Malbit to make this change",
        "이 설정을 변경하려면 Malbit을 다시 연결하세요",
      )
      : undefined;

  const transmitStorage = useCallback((data: Record<string, unknown>, notify: boolean) => {
    const prepared = prepareStorageCommand(data, notify ? () => {
      if (data.type === "set_retention_policy") useAppStore.getState().dismissRetentionPreview();
    } : undefined);
    if (!prepared) return false;
    if (sendCommand(prepared.message) === "sent") return true;
    cancelStorageCommand(prepared.requestId);
    return false;
  }, [sendCommand]);

  /**
   * Re-read both guards at click time to close the render-to-send race.
   * Callers decide which delivery outcomes let them advance.
   */
  const sendSettingsMutation = (data: Record<string, unknown>): SendOutcome => {
    const current = useAppStore.getState();
    if (sidecarOwnsLiveSession(current) || current.connectionStatus !== "connected") return "dropped";
    return sendCommand(data);
  };

  const retryDictionaryActivation = () => {
    if (useAppStore.getState().dictionaryUpdate?.phase !== "activation-required") return;
    const requestId = nextActionRequestId("dictionary-activation");
    useAppStore.setState({ dictionaryUpdate: { phase: "activating", requestId } });
    if (sendSettingsMutation({ type: "reload_glossary", request_id: requestId }) !== "sent") {
      expireDictionaryUpdate(requestId);
    }
  };

  const protectSpelling = (term: string) => {
    if (protectionPending) return;
    const requestId = nextActionRequestId("glossary-term");
    const delivery = sendSettingsMutation({ type: "glossary_term", request_id: requestId, term });
    setProtection(delivery === "sent" || delivery === "held" ? { term, requestId } : { term, saved: false });
  };

  const sendStorageMutation = (data: Record<string, unknown>): boolean => {
    const current = useAppStore.getState();
    if (sidecarOwnsLiveSession(current)) return false;
    if (current.connectionStatus !== "connected") return false;
    return transmitStorage(data, true);
  };

  const sendKnowledgeMutation = (data: Record<string, unknown>): boolean => {
    const current = useAppStore.getState();
    if (sidecarOwnsLiveSession(current)) {
      current.knowledgeFailed(t(
        "Finish the meeting first",
        "회의를 먼저 마치세요",
      ), true);
      return false;
    }
    if (current.connectionStatus !== "connected") {
      current.knowledgeFailed(lostNotice(data, current.settings.uiLanguage));
      return false;
    }
    if (sendCommand(data) !== "sent") {
      current.knowledgeFailed(lostNotice(data, current.settings.uiLanguage));
      return false;
    }
    current.knowledgeStarted();
    return true;
  };

  const setActiveTab = (tab: SettingsTab) => {
    setActiveTabState(tab);
    if (settingsBodyRef.current) settingsBodyRef.current.scrollTop = 0;
    try {
      localStorage.setItem(SETTINGS_TAB_KEY, tab);
    } catch {
      // Tab persistence is a convenience, not a requirement for Settings.
    }
  };

  const moveTab = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const current = SETTINGS_TABS.indexOf(activeTab);
    const next = event.key === "Home"
      ? 0
      : event.key === "End"
        ? SETTINGS_TABS.length - 1
        : (current + (event.key === "ArrowRight" ? 1 : -1) + SETTINGS_TABS.length)
          % SETTINGS_TABS.length;
    const tab = SETTINGS_TABS[next];
    setActiveTab(tab);
    document.getElementById(`settings-tab-${tab}`)?.focus();
  };

  const refreshPermissions = async () => {
    try {
      const status = await invokeMalbit<{ microphone: string; system_audio: string }>(
        "capture_permission_status",
      );
      setPermissions(status);
    } catch {
      setPermissions({ microphone: "unknown", system_audio: "unknown" });
    }
  };

  const openPrivacySettings = async (command: "open_microphone_settings" | "open_screen_recording_settings") => {
    try {
      await invokeMalbit(command);
    } catch {
      // The system pane could not be opened; the user can open it themselves.
    }
  };

  // Enumerate whenever the panel opens. `audioDeviceId` is the PHYSICAL mic
  // preference used by Presentation and the mic half of dual Meeting mode;
  // never put BlackHole into it. The fallback-only loopback lookup remains
  // automatic inside resolveMeetingDeviceId(), and must not replace the room
  // microphone merely because Settings was opened.
  useEffect(() => {
    if (!showSettings) return;
    let cancelled = false;
    (async () => {
      // Passive enumeration only. Settings must never open a throwaway
      // getUserMedia stream: in the packaged app a second CoreAudio client can
      // tear down native capture, and labels are not worth that risk.
      const found = await listAudioInputs();
      if (cancelled) return;
      const physicalInputs = found.filter((input) => !/blackhole/i.test(input.label));
      setInputs(physicalInputs);
      // Migrate the old auto-selected loopback value once. It was written by
      // prior Settings code and otherwise routes every future Presentation
      // session away from the physical mic. This changes preference state
      // only; it never touches an active capture graph.
      const selected = found.find((input) => input.deviceId === settings.audioDeviceId);
      if (selected && /blackhole/i.test(selected.label)) {
        updateSettings({ audioDeviceId: "" });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [showSettings, settings.audioDeviceId, updateSettings]);

  useEffect(() => {
    const update = useAppStore.getState().dictionaryUpdate;
    if (!showSettings || !sidecarConnected || (update && update.phase !== "write-refused")) return;
    sendCommand({ type: "list_dictionary_terms" });
  }, [showSettings, sidecarConnected, sendCommand]);

  useEffect(() => {
    if (!dictionaryRetryId) return;
    if (!sidecarConnected) {
      expireDictionaryUpdate(dictionaryRetryId);
      return;
    }
    const timer = window.setTimeout(() => expireDictionaryUpdate(dictionaryRetryId), DICTIONARY_RETRY_TIMEOUT_MS);
    return () => window.clearTimeout(timer);
  }, [dictionaryRetryId, sidecarConnected, expireDictionaryUpdate]);

  useEffect(() => {
    if (dictionaryUpdate?.phase !== "refreshing" || !sidecarConnected) return;
    if (sendCommand({ type: "list_dictionary_terms", request_id: dictionaryUpdate.requestId }) !== "sent") {
      expireDictionaryUpdate(dictionaryUpdate.requestId);
    }
  }, [dictionaryUpdate, sidecarConnected, sendCommand, expireDictionaryUpdate]);

  useEffect(() => {
    if (!showSettings) return;
    void refreshPermissions();
  }, [showSettings]);

  useEffect(() => {
    if (!showSettings || socketMutationCaptureLocked) return;
    if (sidecarConnected) {
      transmitStorage({ type: "storage_status" }, false);
      sendCommand({ type: "knowledge_list", all_projects: true });
      sendCommand({ type: "knowledge_health" });
    }
  }, [
    showSettings,
    socketMutationCaptureLocked,
    sidecarConnected,
    sendCommand,
    transmitStorage,
  ]);

  useEffect(() => {
    syncRetentionDraftAuthority(retention?.retainDays);
  }, [retention?.retainDays, syncRetentionDraftAuthority]);

  const selectedRetentionDays = Number.parseInt(retentionDays, 10);
  const retentionDaysValid = Number.isInteger(selectedRetentionDays)
    && selectedRetentionDays >= 1 && selectedRetentionDays <= 3650;
  const unavailableKnowledgeFormats = Object.entries(knowledgeHealth?.parsers ?? {})
    .filter(([, state]) => state !== "available")
    .map(([extension]) => extension.replace(/^\./, "").toUpperCase());
  const localizedKnowledgeMessage = knowledgeError
    ? localizeUiDiagnostic(language, knowledgeError, "문서 작업을 완료하지 못했습니다.")
    : null;

  useEffect(() => {
    if (!showSettings || socketMutationCaptureLocked) return;
    let cancelled = false;
    setUpdateChannelBusy(true);
    (async () => {
      const runtime = await runtimeStatus();
      if (cancelled) return;
      if (!runtime) {
        setUpdateChannelBusy(false);
        return;
      }
      const current: UpdateChannel = runtime.update_channel === "pilot" ? "pilot" : "stable";
      if (runtime.update_channel_configured) {
        clearLegacyUpdateChannel();
        setUpdateChannelState(current);
        setUpdateChannelBusy(false);
        return;
      }
      // Builds before M-61 kept this preference in WebView localStorage. Move
      // it exactly once into native config.json; remove the legacy copy only
      // after the backend confirms the durable write.
      const migrated = await setUpdateChannel(legacyUpdateChannel() ?? current);
      if (cancelled) return;
      if (migrated) {
        clearLegacyUpdateChannel();
        setUpdateChannelState(migrated);
      } else {
        setUpdateChannelState(current);
      }
      setUpdateChannelBusy(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [showSettings, socketMutationCaptureLocked]);

  // A cleanup preview is consent for one exact, idle-state enumeration.  It
  // must not survive Record being pressed: even though the active session is
  // excluded from deletion, purging older meetings on the sidecar event loop
  // can still interfere with capture.  The backend independently refuses the
  // stale command; clearing it here also removes the dangerous affordance.
  useEffect(() => {
    const previewLeaseExpired = socketMutationCaptureLocked || !sidecarConnected;
    if (previewLeaseExpired && retentionPreview) dismissRetentionPreview();
  }, [
    socketMutationCaptureLocked,
    sidecarConnected,
    retentionPreview,
    dismissRetentionPreview,
  ]);

  const formatBytes = (bytes: number) => {
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
    if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`;
    if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${bytes} bytes`;
  };
  const retentionSummaryText = retention
    ? retention.usageComplete === false
      ? retention.retainDays === null
        ? t(
          "Forever saved · storage totals unavailable",
          "영구 보관 저장됨 · 저장 공간 합계를 확인할 수 없음",
        )
        : t(
          `${retention.retainDays}-day policy saved · storage totals unavailable`,
          `${retention.retainDays}일 정책 저장됨 · 저장 공간 합계를 확인할 수 없음`,
        )
      : t(
        `${retention.sessionCount} saved · ${formatBytes(retention.totalBytes)}`,
        `${retention.sessionCount}개 저장됨 · ${formatBytes(retention.totalBytes)}`,
      )
    : null;

  // The device is gone (unplugged, or a label the browser will not give up
  // until permission is granted). Capture silently falls back to the system
  // default, so the panel has to say so rather than keep showing a selection
  // that is not in force.
  const chosenInput = inputs.find((d) => d.deviceId === settings.audioDeviceId);
  const chosenMissing = Boolean(settings.audioDeviceId) && inputs.length > 0 && !chosenInput;
  const permissionMissing = Boolean(permissions)
    && (["microphone", "system_audio"] as const).some((key) => {
      const status = permissions![key];
      return status !== "granted" && status !== "checking" && status !== "unknown";
    });

  const pushArtifacts = (artifacts: MeetingArtifacts) => {
    // Each ticked deliverable is produced when the meeting stops; unticked
    // ones can still be created per meeting. Do not claim a new preference
    // unless this exact frame reached the active engine: a socket can drop
    // between the enabled render and this click, and keeping the optimistic
    // local value would make the next meeting silently omit requested files.
    if (sendSettingsMutation({ type: "set_artifacts", artifacts }) !== "sent") return;
    updateSettings({ artifacts });
  };

  const toggleArtifact = (key: keyof MeetingArtifacts) => {
    pushArtifacts({ ...settings.artifacts, [key]: !settings.artifacts[key] });
  };

  const ARTIFACT_LABELS: Array<[keyof MeetingArtifacts, string]> = [
    ["summary", t("Summary", "요약")],
    ["notes", t("Notes", "메모")],
    ["documents", t("Transcript", "대화록")],
    ["minutes", t("Meeting minutes", "회의록")],
    ["open_items", t("Action items", "할 일")],
  ];

  const handleShowRecordings = async () => {
    await openRecordingsDir();
  };

  const handleUpdate = async () => {
    if (updateActionInFlight.current || updateChannelBusy) return;
    if (sidecarOwnsLiveSession(useAppStore.getState())) return;
    updateActionInFlight.current = true;
    setReleaseBusy(true);
    try {
      const checkResult = await updateCheck(updateChannel);
      if (checkResult.status !== "available") return;
      const update = checkResult.update;
      if (!(await updateDownload())) return;
      // 2026-07-26 (audit MAC-02): window.confirm() never returns true in
      // wry's WKWebView — this used to make the install step unreachable.
      if (!(await confirmInstall(language === "ko"
        ? `Malbit ${update.version} 버전이 검증되어 준비되었습니다. 지금 설치하고 안내에 따라 다시 시작할까요?`
        : `Malbit ${update.version} is verified and ready. Install it now and restart when prompted?`))) {
        return;
      }
      // Fast renderer feedback only. This is not the authority: a meeting can
      // still begin after either check, so updateInstall always enters the
      // Rust-owned reservation before any destructive updater operation.
      if (sidecarOwnsLiveSession(useAppStore.getState())) return;
      await runtimeStatus();
      if (sidecarOwnsLiveSession(useAppStore.getState())) return;
      await updateInstall({ explicitRestartConsent: true });
    } finally {
      updateActionInFlight.current = false;
      setReleaseBusy(false);
    }
  };

  const handleKnowledgeImport = async () => {
    if (knowledgeDialogInFlight.current) return;
    if (sidecarOwnsLiveSession(useAppStore.getState())) {
      useAppStore.getState().knowledgeFailed(t("Stop recording first", "먼저 녹음을 중지하세요"), true);
      return;
    }
    knowledgeDialogInFlight.current = true;
    setKnowledgeDialogOpen(true);
    try {
      clearKnowledgeNotice();
      const selected = await openDialog({
        multiple: true,
        directory: false,
        title: t("Add documents to Malbit", "Malbit에 문서 추가"),
        filters: [{
          name: t("Documents", "문서"),
          extensions: ["txt", "md", "markdown", "csv", "json", "html", "htm", "docx", "xlsx", "pptx", "pdf"],
        }],
      });
      const paths = typeof selected === "string" ? [selected] : selected ?? [];
      if (paths.length === 0) return;
      if (sidecarOwnsLiveSession(useAppStore.getState())) {
        useAppStore.getState().knowledgeFailed(t("Stop recording first", "먼저 녹음을 중지하세요"), true);
        return;
      }
      for (const path of paths) {
        sendKnowledgeMutation({
          type: "knowledge_import",
          path,
          project_id: DEFAULT_KNOWLEDGE_PROJECT_ID,
        });
      }
    } catch {
      useAppStore.getState().knowledgeFailed(t("Can’t open picker", "선택 창을 열 수 없음"));
    } finally {
      knowledgeDialogInFlight.current = false;
      setKnowledgeDialogOpen(false);
    }
  };

  const saveKnowledgeInstructions = () => {
    if (sidecarOwnsLiveSession(useAppStore.getState())) {
      useAppStore.getState().knowledgeFailed(t("Finish the meeting first", "회의를 먼저 마치세요"), true);
      return;
    }
    sendKnowledgeMutation({
      type: "knowledge_project_update",
      project_id: DEFAULT_KNOWLEDGE_PROJECT_ID,
      instructions: knowledgeInstructions,
    });
  };

  const deleteKnowledgeSource = async (projectId: string, sourceId: string, title: string) => {
    if (knowledgeDialogInFlight.current) return;
    if (sidecarOwnsLiveSession(useAppStore.getState())) {
      useAppStore.getState().knowledgeFailed(t("Stop recording first", "먼저 녹음을 중지하세요"), true);
      return;
    }
    knowledgeDialogInFlight.current = true;
    setKnowledgeDialogOpen(true);
    try {
      const confirmed = await askDialog(language === "ko" ? `Malbit 지식 자료에서 “${title}”을(를) 제거할까요?` : `Remove “${title}” from Malbit's knowledge base?`, {
        title: t("Remove document", "문서 제거"),
        kind: "warning",
        okLabel: t("Remove", "제거"),
        cancelLabel: t("Cancel", "취소"),
      });
      if (!confirmed) return;
      if (sidecarOwnsLiveSession(useAppStore.getState())) {
        useAppStore.getState().knowledgeFailed(t("Stop recording first", "먼저 녹음을 중지하세요"), true);
        return;
      }
      sendKnowledgeMutation({
        type: "knowledge_delete",
        project_id: projectId,
        source_id: sourceId,
      });
    } catch {
      useAppStore.getState().knowledgeFailed(t("Can’t open confirmation", "확인 창을 열 수 없음"));
    } finally {
      knowledgeDialogInFlight.current = false;
      setKnowledgeDialogOpen(false);
    }
  };

  return (
    <PanelTransition motion="scale">
      {showSettings && (
        <div
          data-malbit-e2e-panel="settings"
      ref={dialogRef}
      key="settings-dialog"
      role="dialog"
      aria-modal="true"
      aria-label={t("Malbit settings", "Malbit 설정")}
      tabIndex={-1}
      style={{ height: `${settingsHeight * 100}%`, maxHeight: "calc(100% - 0.5rem)" }}
      className="no-drag absolute inset-x-3 bottom-1 z-30 flex flex-col overflow-hidden rounded-xl border border-white/12 bg-black shadow-2xl"
    >
      <div
        role="separator"
        aria-label={t("Resize settings", "설정 크기 조절")}
        aria-orientation="horizontal"
        aria-valuemin={33}
        aria-valuemax={100}
        aria-valuenow={Math.round(settingsHeight * 100)}
        tabIndex={0}
        onPointerDown={(event) => {
          if (event.button !== 0 || !event.isPrimary || resizeStart.current) return;
          const panel = dialogRef.current;
          const basis = containingHeight();
          if (!panel || !basis) return;
          resizeStart.current = { pointerId: event.pointerId, y: event.clientY, heightPx: panel.offsetHeight, containingHeight: basis };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (!resizeStart.current || resizeStart.current.pointerId !== event.pointerId) return;
          const { y, heightPx, containingHeight } = resizeStart.current;
          setPanelHeight((heightPx + y - event.clientY) / containingHeight);
        }}
        onPointerUp={(event) => {
          if (!resizeStart.current || resizeStart.current.pointerId !== event.pointerId) return;
          const { y, heightPx, containingHeight } = resizeStart.current;
          setSettingsHeight(setPanelHeight((heightPx + y - event.clientY) / containingHeight));
          resizeStart.current = null;
          event.currentTarget.releasePointerCapture(event.pointerId);
        }}
        onPointerCancel={() => {
          if (resizeStart.current) setPanelHeight(settingsHeight);
          resizeStart.current = null;
        }}
        onLostPointerCapture={() => {
          if (resizeStart.current) setPanelHeight(settingsHeight);
          resizeStart.current = null;
        }}
        onKeyDown={(event) => {
          const delta = event.key === "ArrowUp" ? 0.05 : event.key === "ArrowDown" ? -0.05 : 0;
          if (!delta && event.key !== "Home" && event.key !== "End") return;
          event.preventDefault();
          const basis = containingHeight();
          const current = basis && dialogRef.current ? dialogRef.current.offsetHeight / basis : settingsHeight;
          setSettingsHeight(setPanelHeight(event.key === "Home" ? MIN_SETTINGS_HEIGHT : event.key === "End" ? MAX_SETTINGS_HEIGHT : current + delta));
        }}
        className="flex h-3 shrink-0 cursor-ns-resize items-center justify-center touch-none focus-visible:outline focus-visible:outline-1 focus-visible:outline-white/70"
      >
        <span className="h-0.5 w-8 rounded-full bg-white/35" />
      </div>
      <div className="shrink-0 border-b border-white/10 bg-black px-3 pb-1">
        <h2 className="sr-only">{t("Settings", "설정")}</h2>
        <div className="flex items-center gap-1">
        <div
          role="tablist"
          aria-label={t("Settings sections", "설정 섹션")}
          onKeyDown={moveTab}
          className="hud-scroll flex min-w-0 flex-1 items-center gap-1 overflow-x-auto pb-0.5"
        >
          {SETTINGS_TABS.map((tab) => {
            const label = {
              recording: t("Recording", "녹음"),
              appearance: t("Display", "화면"),
              files: t("Glossary", "용어집"),
            }[tab];
            return (
              <button
                key={tab}
                id={`settings-tab-${tab}`}
                type="button"
                role="tab"
                aria-selected={activeTab === tab}
                aria-controls={`settings-panel-${tab}`}
                data-dialog-initial-focus={activeTab === tab ? "" : undefined}
                tabIndex={activeTab === tab ? 0 : -1}
                onClick={() => setActiveTab(tab)}
                className={`shrink-0 rounded-md px-2.5 py-1 text-[11px] transition-colors ${
                  activeTab === tab
                    ? "bg-white/15 text-white/90"
                    : "text-white/45 hover:bg-white/8 hover:text-white/75"
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>
          <button type="button" onClick={closeSettings} aria-label={t("Close settings", "설정 닫기")} className="icon-button ml-auto shrink-0 text-white/65 hover:text-white">
            <X size={15} aria-hidden />
          </button>
        </div>
      </div>

      <div ref={settingsBodyRef} className="hud-scroll min-h-0 flex-1 overflow-y-auto px-3 py-2">

      <div
        id="settings-panel-recording"
        role="tabpanel"
        aria-labelledby="settings-tab-recording"
        hidden={activeTab !== "recording"}
      >
      {activeTab === "recording" && <>
      <div>
        <label
          htmlFor="malbit-input-device"
          className="type-label text-[10px] text-white/40 mb-1 block"
        >
          {t("Microphone", "마이크")}
        </label>
        <select
          id="malbit-input-device"
          value={chosenMissing ? "" : settings.audioDeviceId}
          disabled={captureLocked}
          onChange={(e) => updateSettings({ audioDeviceId: e.target.value })}
          title={captureLocked ? t("Stop recording to change the microphone", "마이크를 변경하려면 녹음을 중지하세요") : undefined}
          className="w-full rounded border border-white/15 bg-black/30 px-1.5 py-1 text-xs text-white/80 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <option value="">{t("System default", "시스템 기본값")}</option>
          {inputs.map((d, i) => (
            <option key={d.deviceId || `input-${i}`} value={d.deviceId}>
              {d.label || `${t("Input", "입력")} ${i + 1}`}
            </option>
          ))}
        </select>
      </div>

      <div className="min-w-0">
        <label htmlFor="malbit-note-template" className="type-label mb-1 block text-[10px] text-white/40">
          {t("Template", "양식")}
        </label>
        <select
          id="malbit-note-template"
          value={settings.meetingType}
          disabled={captureLocked}
          onChange={(event) => updateSettings({ meetingType: event.target.value as MeetingType })}
          title={captureLocked ? t("Stop recording to change the template", "양식을 변경하려면 녹음을 중지하세요") : undefined}
          className="w-full rounded border border-white/15 bg-black/30 px-1.5 py-1 text-xs text-white/80 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {NOTE_TEMPLATES.map(([value, english, korean]) => (
            <option key={value} value={value}>{t(english, korean)}</option>
          ))}
        </select>
      </div>

      {detectionController && <MeetingDetectionControl controller={detectionController} language={settings.uiLanguage} />}

      {permissionMissing && (
        <details open role="region" aria-label={t("Audio access", "오디오 접근")} className="mt-3 rounded border border-white/8 bg-white/[0.025] p-2">
          <summary id="capture-permissions-heading" className="cursor-pointer text-[10px] text-white/60">{t("Audio access", "오디오 권한")}</summary>
          <div className="mt-2 flex items-center justify-between gap-2">
            <button type="button" onClick={() => void refreshPermissions()} className="text-[10px] text-white/50 hover:text-white">
              {t("Recheck", "다시 확인")}
            </button>
          </div>
          <div className="mt-1.5 grid gap-1 text-xs min-[420px]:grid-cols-2">
            {([
              ["microphone", t("Microphone", "마이크"), "open_microphone_settings"],
              ["system_audio", t("Computer audio", "컴퓨터 오디오"), "open_screen_recording_settings"],
            ] as const).map(([key, label, command]) => {
              const status = permissions?.[key] ?? "checking";
              const granted = status === "granted";
              // Only what needs fixing is listed; a granted channel is not news.
              if (granted) return null;
              return (
                <div key={key} className="flex flex-wrap items-center justify-between gap-2 rounded bg-black/20 px-2 py-1 text-white/80">
                  <span>
                    {label}
                    <span className="ml-1 text-[10px] text-accent-warn">
                      {status === "checking" ? "…" : t("Needed", "필요")}
                    </span>
                  </span>
                  {status !== "checking" && (
                    <button type="button" onClick={() => void openPrivacySettings(command)} className="text-[10px] text-white/55 underline decoration-white/20 hover:text-white">
                      {t("Open Settings", "시스템 설정 열기")}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </details>
      )}

      <section className="mt-3" aria-labelledby="files-heading">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-3">
          <h3 id="files-heading" className="type-label text-white/65">{t("After meeting", "회의 후")}</h3>
          <button type="button" onClick={handleShowRecordings} className="text-[11px] text-white/50 hover:text-white">
            {t("Recordings", "녹음 폴더")}
          </button>
        </div>
        <div className="grid max-w-3xl grid-cols-2 gap-x-6 gap-y-1">
          {ARTIFACT_LABELS.map(([key, label]) => (
            <label
              key={key}
              className="flex cursor-pointer items-start gap-2 py-0.5 text-xs text-white/70"
            >
              <input
                type="checkbox"
                checked={settings.artifacts[key]}
                disabled={socketMutationLocked}
                title={socketMutationTitle}
                onChange={() => toggleArtifact(key)}
                className="mt-0.5 accent-white/70 disabled:cursor-not-allowed disabled:opacity-40"
              />
              <span>{label}</span>
            </label>
          ))}
        </div>
      </section>
      </>}
      </div>

      <div
        id="settings-panel-appearance"
        role="tabpanel"
        aria-labelledby="settings-tab-appearance"
        hidden={activeTab !== "appearance"}
      >
      {activeTab === "appearance" && <>
      <section aria-labelledby="language-heading">
        <div className="flex items-center justify-between gap-3">
          <h3 id="language-heading" className="type-label text-white/65">
            {t("Language", "언어")}
          </h3>
          <div className="flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5" role="group" aria-label={t("Language", "언어")}>
            {(["en", "ko"] as const).map((option) => (
              <button
                key={option}
                type="button"
                aria-pressed={language === option}
                onClick={() => updateSettings({ uiLanguage: option })}
                className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                  language === option ? "bg-white/15 text-white/90" : "text-white/45 hover:text-white/75"
                }`}
              >
                {option === "en" ? "English" : "한국어"}
              </button>
            ))}
          </div>
        </div>
      </section>

      <div className="mt-4">
      <section aria-labelledby="appearance-heading">
        <h3 id="appearance-heading" className="sr-only">{t("Appearance", "화면")}</h3>
      {/* 2026-07-27 (owner report, two fixes):
          (1) VERTICAL — the range input is inline-block by default with no
          explicit line-box height, so its visible 4px track sat lower than
          the button rows even though both content areas' box-model centers
          matched. Each group is `flex flex-col` with its control wrapped in
          a `flex-1 items-center` area, so the track and both button rows
          center in the identical leftover space below their label.
          (2) HORIZONTAL — this was an equal-thirds grid, but the slider
          STRETCHES to fill its column while the button groups are compact
          and left-aligned. Measured: only 12px between the slider's end and
          the Font Size buttons, vs 172px between Font Size and Primary
          Language — so Font Size read as glued to Opacity. A flex row with
          `justify-between` (and an explicit 1/3 basis so the slider still
          has a real width) splits the leftover space into two EQUAL gaps
          instead, which is what actually centers Font Size between the
          other two. Below 480px it still stacks vertically. */}
      <div className="grid max-w-3xl gap-3 min-[480px]:grid-cols-[minmax(12rem,1fr)_auto] min-[480px]:items-end min-[480px]:gap-6">
        <div className="flex min-w-0 flex-col">
          <label className="type-label text-[10px] text-white/40 mb-1 block">
            {t("Opacity", "투명도")} {settings.opacity}%
          </label>
          <div className="flex flex-1 items-center">
            <input
              type="range"
              aria-label={t("Window opacity", "창 투명도")}
              aria-valuetext={`${settings.opacity}%`}
              min={20}
              max={100}
              value={settings.opacity}
              onChange={(e) => updateSettings({ opacity: parseInt(e.target.value) })}
              onPointerUp={flushSettingsWrites}
              onKeyUp={flushSettingsWrites}
              onBlur={flushSettingsWrites}
              className="block w-full h-1 bg-white/10 rounded-full appearance-none cursor-pointer accent-white"
            />
          </div>
        </div>

        <div className="flex flex-col">
          <label className="type-label text-[10px] text-white/40 mb-1 block">{t("Font size", "글자 크기")}</label>
          <div className="flex flex-1 items-center">
            <div
              className="flex flex-wrap gap-1"
              role="group"
              aria-label={t("Font size", "글자 크기")}
            >
              {/* 2026-07-26 (audit UI-05): "room" ("XL") reads the translation
                  line from 2-3m — a real conference-room distance the other
                  three steps were never sized for. */}
              {(["small", "medium", "large", "room"] as const).map((size) => (
                <button
                  key={size}
                  type="button"
                  aria-label={t(
                    `${size === "small" ? "Small" : size === "medium" ? "Medium" : size === "large" ? "Large" : "Extra large"} font`,
                    `${size === "small" ? "작은" : size === "medium" ? "보통" : size === "large" ? "큰" : "매우 큰"} 글자`,
                  )}
                  aria-pressed={settings.fontSize === size}
                  onClick={() => updateSettings({ fontSize: size })}
                  className={`px-2 py-0.5 rounded text-xs transition-colors ${
                    settings.fontSize === size
                      ? "bg-white/15 text-white/90"
                      : "bg-white/5 text-white/40 hover:bg-white/10"
                  }`}
                >
                  {size === "small" ? "S" : size === "medium" ? "M" : size === "large" ? "L" : "XL"}
                </button>
              ))}
            </div>
          </div>
        </div>

      </div>
      </section>

      </div>

      <section className="mt-4 border-t border-white/10 pt-3" aria-labelledby="privacy-heading">
        <h3 id="privacy-heading" className="sr-only">{t("Privacy", "개인정보")}</h3>
        <label className="flex items-center gap-2 text-xs text-white/60 cursor-pointer">
          <input
            type="checkbox"
            checked={settings.contentProtected}
            onChange={(e) => updateSettings({ contentProtected: e.target.checked })}
            className="shrink-0 accent-white"
          />
          <span title={t("Some apps may still show Malbit", "일부 앱에는 표시될 수 있음")}>{t("Ask to hide when sharing", "공유 시 숨김 요청")}</span>
        </label>
      </section>



      <section className="mt-4 border-t border-white/10 pt-3" aria-labelledby="storage-heading">
        <h3 id="storage-heading" className="type-label text-white/65">{t("Storage", "저장 공간")}</h3>
        {retentionSummaryText && (
          <p className={`mt-0.5 break-words text-[11px] ${retention?.usageComplete === false ? "text-accent-warn" : "text-white/55"}`}>
            {retentionSummaryText}
          </p>
        )}
        <div className="mt-2 flex flex-wrap items-end gap-2">
          <label className="text-[10px] text-white/50">
            {t("Delete after", "삭제 기간")}
            <span className="mt-0.5 flex items-center gap-1">
              <input
                type="number"
                min={1}
                max={3650}
                value={retentionDays}
                disabled={captureLocked}
                onChange={(event) => setRetentionDays(event.target.value)}
                className="w-20 rounded border border-white/15 bg-black/30 px-1.5 py-1 text-xs text-white/80"
                aria-label={t("Retention window in days", "보관 기간(일)")}
              />
              {t("days", "일")}
            </span>
          </label>
          <button
            type="button"
            disabled={socketMutationLocked || !retentionDaysValid}
            title={socketMutationTitle}
            onClick={() => {
              if (sendStorageMutation({
                type: "retention_policy_preview",
                retain_days: selectedRetentionDays,
              })) dismissRetentionPreview();
            }}
            className="glass-button px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
          >
            {t("Review", "검토")}
          </button>
          {retention?.retainDays !== null && retention?.retainDays !== undefined && (
            <button
              type="button"
              disabled={socketMutationLocked}
              title={socketMutationTitle}
              onClick={() => {
                if (sendStorageMutation({
                  type: "set_retention_policy",
                  retain_days: null,
                })) dismissRetentionPreview();
              }}
              className="glass-button px-2.5 py-1 text-xs disabled:opacity-40"
            >
              {t("Keep forever", "영구 보관")}
            </button>
          )}
        </div>
        {retentionPreview && (
          <div role="alertdialog" aria-label={t("Confirm retention cleanup", "보관 정리 확인")} className="mt-2 rounded border border-accent-warn/30 bg-accent-warn/8 p-2 text-xs text-white/75">
            <p>
              {language === "ko"
                ? `회의 ${retentionPreview.expiredSessionCount}개(${formatBytes(retentionPreview.expiredBytes)})를 지금 삭제합니다.`
                : `Delete ${retentionPreview.expiredSessionCount} meeting${retentionPreview.expiredSessionCount === 1 ? "" : "s"} (${formatBytes(retentionPreview.expiredBytes)}) now.`}
            </p>
            <p className="mt-1 text-[10px] text-white/50">{t("Can’t be undone", "되돌릴 수 없음")}</p>
            <div className="mt-2 flex gap-2">
              <button
                type="button"
                disabled={socketMutationLocked}
                title={socketMutationTitle}
                onClick={() => {
                  const current = useAppStore.getState();
                  if (current.isRecording || current.capturePending) {
                    current.dismissRetentionPreview();
                    return;
                  }
                  if (sendStorageMutation({
                    type: "set_retention_policy",
                    retain_days: retentionPreview.retainDays,
                    preview_id: retentionPreview.previewId,
                  })) dismissRetentionPreview();
                }}
                className="glass-button px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
              >
                {t("Delete", "삭제")}
              </button>
              <button type="button" onClick={dismissRetentionPreview} className="px-2 py-1 text-xs text-white/55 hover:text-white">
                {t("Cancel", "취소")}
              </button>
            </div>
          </div>
        )}
      </section>

      <div className="mt-4 border-t border-white/10 pt-3">
        <button
          type="button"
          onClick={handleUpdate}
          disabled={releaseBusy || updateChannelBusy || socketMutationCaptureLocked}
          title={socketMutationCaptureLocked ? t("Not during a meeting", "회의 중에는 불가") : undefined}
          className="glass-button px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
        >
          {releaseBusy ? t("Checking…", "확인 중…") : t("Check for updates", "업데이트 확인")}
        </button>
      </div>

      </>}
      </div>

      <div
        id="settings-panel-files"
        role="tabpanel"
        aria-labelledby="settings-tab-files"
        hidden={activeTab !== "files"}
      >
      {activeTab === "files" && <>
      <details open className="group">
        <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-3 text-xs text-white/70 marker:content-none">
          <span className="type-label">{t("Documents", "문서")}</span>
          <span className="text-[11px] text-white/55">
            {language === "ko" ? `문서 ${knowledgeSources.length}개` : `${knowledgeSources.length} document${knowledgeSources.length === 1 ? "" : "s"}`}
          </span>
        </summary>
        <div className="mt-2 space-y-3">
          <div>
            <button
              type="button"
              disabled={socketMutationLocked || knowledgeBusy || knowledgeDialogOpen}
              onClick={() => void handleKnowledgeImport()}
              title={socketMutationTitle}
              className="glass-button inline-flex items-center gap-1.5 px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
            >
              {t("Add documents", "문서 추가")}
            </button>
          </div>

          {knowledgeSources.length > 0 && (
            <ul className="space-y-1" aria-label={t("Knowledge documents", "지식 문서")}>
              {knowledgeSources.map((source) => (
                <li key={source.sourceId} className="flex items-center gap-2 rounded bg-white/[0.03] px-2 py-1.5 text-xs">
                  <span className="min-w-0 flex-1">
                    <span className="block break-words text-white/75">{source.title}</span>
                    <span className="block text-[10px] text-white/40">
                      {source.extension.replace(/^\./, "").toUpperCase() || "FILE"} · {formatBytes(source.sizeBytes)}
                    </span>
                  </span>
                  <button
                    type="button"
                    disabled={socketMutationLocked || knowledgeBusy || knowledgeDialogOpen}
                    onClick={() => void deleteKnowledgeSource(source.projectId, source.sourceId, source.title)}
                    className="rounded px-2 py-1 text-[10px] text-white/50 hover:bg-white/8 hover:text-accent-alert disabled:opacity-40"
                  >
                    {t("Remove", "제거")}
                  </button>
                </li>
              ))}
            </ul>
          )}

          <label className="block text-[10px] text-white/50">
            {t("Instructions", "지침")}
            <textarea
              value={knowledgeInstructions}
              maxLength={10000}
              disabled={socketMutationLocked || knowledgeBusy}
              onChange={(event) => setKnowledgeInstructionDraft(DEFAULT_KNOWLEDGE_PROJECT_ID, event.target.value)}
              placeholder={t("Korean first, then English…", "한국어 먼저, 다음 영어…")}
              rows={3}
              className="mt-1 block w-full resize-y rounded border border-white/15 bg-black/30 px-2 py-1.5 text-xs text-white/80 placeholder:text-white/40 disabled:opacity-40"
            />
          </label>
          <button
            type="button"
            disabled={socketMutationLocked || knowledgeBusy}
            onClick={saveKnowledgeInstructions}
            className="glass-button px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
          >
            {t("Save", "저장")}
          </button>

          {localizedKnowledgeMessage && (
            <p role="status" className="text-[10px] text-accent-alert">
              {localizedKnowledgeMessage.summary}
            </p>
          )}
          {unavailableKnowledgeFormats.length > 0 && (
            <p className="text-[10px] text-white/40">
              {t("Unavailable", "사용 불가")}: {unavailableKnowledgeFormats.join(", ")}
            </p>
          )}
        </div>
        <SuggestedTerms sendCommand={sendCommand} />
        <TermCandidates sendCommand={sendCommand} />

        {(learnedRewrites.length > 0 || dictionaryUpdate) && (
          <section className="mt-3" aria-label={t("Corrections", "교정")}>
            <h4 className="type-label text-[10px] text-white/50">
              {t("Corrections", "교정")}{" "}
              <span className="text-white/45">{language === "ko" ? `${learnedRewrites.length}개 기억됨` : `${learnedRewrites.length} remembered`}</span>
            </h4>
          <p className="mt-1 text-[11px] text-white/65">
            {t(
              "Corrections fix what Malbit hears. Keep a spelling in translations to prevent transliteration.",
              "교정은 Malbit이 잘못 인식한 말을 고칩니다. 번역에서 원래 표기를 유지하려면 표기 유지를 선택하세요.",
            )}
          </p>
          {dictionaryUpdate && (
            <div className="mt-1 text-[11px] text-white/75">
              <p role="status">
                {dictionaryUpdate.phase === "write-refused"
                  ? t("Couldn’t change this correction.", "이 교정 규칙을 변경하지 못했습니다.")
                  : t(
                    "Malbit saved this change. Activation is still pending.",
                    "변경 사항을 저장했습니다. 아직 Malbit에 적용되지 않았습니다.",
                  )}
              </p>
              {dictionaryActivationBlocked && (
                <button
                  type="button"
                  disabled={socketMutationLocked || dictionaryRetryId !== null}
                  title={socketMutationTitle}
                  onClick={retryDictionaryActivation}
                  className="glass-button mt-1 px-2 py-1 disabled:opacity-40"
                >
                  {dictionaryRetryId ? t("Applying…", "적용 중…") : t("Retry activation", "다시 적용")}
                </button>
              )}
            </div>
          )}
          {protection && (
            <p role="status" className="mt-1 text-[11px] text-white/75">
              {protectionPending
                ? t(`Saving translation protection for ${protection.term}…`, `${protection.term} 번역 표기 설정 저장 중…`)
                : protection.saved
                  ? t(`${protection.term} spelling protected in translations.`, `번역에서 ${protection.term} 표기가 유지됩니다.`)
                  : t(`Could not confirm translation protection for ${protection.term}.`, `${protection.term}의 번역 표기 설정을 확인하지 못했습니다.`)}
            </p>
          )}
          <ul className="mt-1.5 space-y-1" aria-label={t("Remembered correction rules", "기억된 교정 규칙")}>
            {learnedRewrites.map((rule) => (
              <li key={rule.id} className="flex flex-wrap items-center gap-2 rounded bg-white/[0.03] px-2 py-1 text-xs">
              <input
                type="checkbox"
                checked={rule.enabled}
                disabled={socketMutationLocked || dictionaryActivationBlocked}
                title={socketMutationTitle}
                onChange={(event) => sendSettingsMutation({
                  type: "set_dictionary_term_enabled",
                  id: rule.id,
                    enabled: event.target.checked,
                  })}
                  aria-label={language === "ko"
                    ? `${rule.enabled ? "끄기" : "켜기"} ${rule.from} → ${rule.to}`
                    : `${rule.enabled ? "Disable" : "Enable"} ${rule.from} to ${rule.to}`}
                  className="accent-white"
                />
                <span className={`min-w-0 flex-1 break-words ${rule.enabled ? "text-white/75" : "text-white/35 line-through"}`}>
                  {rule.from} → {rule.to} <span className="text-[10px] text-white/50">{rule.lang}</span>
                </span>
                <button
                  type="button"
                  disabled={socketMutationLocked || dictionaryActivationBlocked || protectionPending}
                  title={socketMutationTitle}
                  aria-label={t(`Keep ${rule.to} spelling in translations`, `번역에서 ${rule.to} 표기 유지`)}
                  onClick={() => protectSpelling(rule.to)}
                  className="glass-button px-2 py-1 text-[11px] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {t("Keep spelling in translations", "번역에서 표기 유지")}
                </button>
                <button
                  type="button"
                  disabled={socketMutationLocked || dictionaryActivationBlocked}
                  title={socketMutationTitle}
                  onClick={() => sendSettingsMutation({
                    type: "delete_dictionary_term",
                    id: rule.id,
                  })}
                  aria-label={language === "ko"
                    ? `기억된 교정 삭제 ${rule.from} → ${rule.to}`
                    : `Delete remembered correction ${rule.from} to ${rule.to}`}
                  className="rounded px-2 py-1 text-[11px] text-white/65 hover:bg-white/10 hover:text-accent-alert disabled:cursor-not-allowed disabled:opacity-40"
                >
                    {t("Delete", "삭제")}
                </button>
              </li>
            ))}
          </ul>
          </section>
        )}
      </details>
      </>}
      </div>
      </div>
    </div>
      )}
    </PanelTransition>
  );
}
