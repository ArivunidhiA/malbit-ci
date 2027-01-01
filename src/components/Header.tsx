import { useEffect, useRef, useState, type ReactNode } from "react";
import { Minus, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import {
  cancelCloseWindow, closeWindow, confirmCloseWindow, minimizeWindow,
} from "../lib/tauriWindow";
import { formatElapsed, uiMessage, uiText } from "../lib/uiLanguage";
import { useDialog } from "../hooks/useDialog";
import { OverflowMenu, type OverflowItem } from "./OverflowMenu";
import { hasForeignCloseOwner, hasMatchingCloseSeal, waitForCloseSeal } from "../lib/waitForCloseSeal";

interface HeaderProps {
  /**
   * 2026-08-08 audit (F-20): seal the live meeting before the window goes.
   *
   * The Footer's Stop is guarded by a whole confirmation popover because
   * ending a meeting at minute 43 splits the record in two — and the X button
   * two inches away called `closeWindow()` unconditionally, which is the same
   * loss with no question at all. HUD supplies its real stop path here so the
   * answer to "yes, close it" is a sealed session rather than a killed one.
   */
  onSealAndClose?: () => boolean | "pending" | Promise<boolean | "pending">;
  stopIncomplete?: boolean;
  /** Windows: a requested Stop is still waiting for the capture helpers. */
  liveControls?: ReactNode;
  /** Idle notch: the header is the whole HUD, so its menu also holds what the footer would. */
  idleStrip?: boolean;
  onMenuOpenChange?: (open: boolean) => void;
}

export function Header({
  onSealAndClose, stopIncomplete = false, liveControls,
  idleStrip = false, onMenuOpenChange,
}: HeaderProps = {}) {
  const closeAttempt = useRef<AbortController | null>(null);
  const [closeError, setCloseError] = useState(false);
  useEffect(() => () => closeAttempt.current?.abort(), []);
  const {
    isRecording, isCollapsed, recordingStartedAt, uiLanguage,
    viewMode, updateSettings, setCollapsed,
    showSettings, setShowSettings,
    showNotes, setShowNotes, setTranscriptTools,
    openExclusivePanel,
    closeConfirm, requestCloseConfirm, clearCloseConfirm,
  } = useAppStore(
    useShallow((s) => ({
      isRecording: s.isRecording,
      isCollapsed: s.isCollapsed,
      recordingStartedAt: s.recordingStartedAt,
      uiLanguage: s.settings.uiLanguage,
      viewMode: s.settings.viewMode,
      updateSettings: s.updateSettings,
      setCollapsed: s.setCollapsed,
      showSettings: s.showSettings,
      setShowSettings: s.setShowSettings,
      showNotes: s.showNotes,
      setShowNotes: s.setShowNotes,
      setTranscriptTools: s.setTranscriptTools,
      openExclusivePanel: s.openExclusivePanel,
      closeConfirm: s.closeConfirm,
      requestCloseConfirm: s.requestCloseConfirm,
      clearCloseConfirm: s.clearCloseConfirm,
    }))
  );
  const m = (key: Parameters<typeof uiMessage>[1]) => uiMessage(uiLanguage, key);
  const t = (english: string, korean: string) => uiText(uiLanguage, english, korean);
  const [sealing, setSealing] = useState(false);
  const [stillSaving, setStillSaving] = useState(false); // only Windows renews the close wait
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    if (!isRecording || !recordingStartedAt) {
      setElapsedSeconds(0);
      return;
    }
    const update = () => setElapsedSeconds(Math.max(0, (Date.now() - recordingStartedAt) / 1000));
    update();
    const interval = window.setInterval(update, 1000);
    return () => window.clearInterval(interval);
  }, [isRecording, recordingStartedAt]);

  // The header says one thing: a live meeting's clock. Problems are notices
  // below the panel (lib/notices.ts); readiness and progress are not shown.
  const statusText = isRecording ? formatElapsed(elapsedSeconds) : "";

  const requestClose = () => {
    if (closeConfirm?.native) return;
    if (!isRecording && !stopIncomplete) {
      void closeWindow();
      return;
    }
    requestCloseConfirm(false);
  };

  const sealAndClose = async () => {
    const request = closeConfirm;
    if (!request || closeAttempt.current) return;
    const controller = new AbortController();
    closeAttempt.current = controller;
    const isCurrent = () => !controller.signal.aborted
      && useAppStore.getState().closeConfirm === request;
    const before = useAppStore.getState();
    const sessionId = request.sessionId;
    let clearRequest = false;
    setCloseError(false);
    setStillSaving(false);
    setSealing(true);
    try {
      if (hasForeignCloseOwner(before.activeSessionId, sessionId)) { setCloseError(true); return; }
      // Dispatch/queue ownership is not a durable seal. Observe this captured
      // session's matching seal before asking the native close guard to exit.
      const alreadySealed = hasMatchingCloseSeal(before, sessionId);
      const stopped = alreadySealed ? true : await onSealAndClose?.();
      if (!isCurrent()) return;
      if (stopped !== true && stopped !== "pending") {
        if (request.native && request.generation !== null) void cancelCloseWindow(request.generation);
        clearRequest = true;
        return;
      }
      const outcome = sessionId === null ? "failed" : await waitForCloseSeal(
        sessionId, request, controller.signal, () => setStillSaving(true));
      if (!isCurrent()) return;
      const activeOwner = useAppStore.getState().activeSessionId;
      if (hasForeignCloseOwner(activeOwner, sessionId)) { setCloseError(true); return; }
      if (outcome !== "sealed") {
        if (outcome !== "superseded" && outcome !== "aborted") setCloseError(true);
        return;
      }
      if (request.native && request.generation !== null) {
        const accepted = await confirmCloseWindow(request.generation);
        if (!accepted) {
          if (isCurrent()) setCloseError(true);
          return;
        }
      } else {
        await closeWindow();
      }
      clearRequest = true;
    } catch {
      if (isCurrent()) setCloseError(true);
      return;
    } finally {
      if (!controller.signal.aborted) setSealing(false);
      if (closeAttempt.current === controller) closeAttempt.current = null;
      if (clearRequest) clearCloseConfirm(request);
    }
  };

  const keepRecording = () => {
    if (closeConfirm?.native && closeConfirm.generation !== null) void cancelCloseWindow(closeConfirm.generation);
    clearCloseConfirm(closeConfirm);
  };
  const closeDialogRef = useDialog(Boolean(closeConfirm), keepRecording);

  // Everything that is not the clock, Stop, minimize or close lives in one menu.
  const menuItems: OverflowItem[] = [];
  if (idleStrip) {
    menuItems.push(
      { key: "settings", e2e: "settings", label: t("Settings", "설정"), onSelect: () => openExclusivePanel("settings") },
      { key: "notes", e2e: "notes", label: t("Notes", "메모"), onSelect: () => openExclusivePanel("notes") },
      { key: "ai", e2e: "ai", label: "AI", onSelect: () => openExclusivePanel("chat") },
      { key: "meetings", e2e: "meetings", label: t("Meetings", "회의"), onSelect: () => openExclusivePanel("sessions") },
    );
  } else if (isRecording && !isCollapsed) {
    menuItems.push(
      {
        key: "settings", e2e: "settings", label: t("Settings", "설정"),
        onSelect: () => (showSettings ? setShowSettings(false) : openExclusivePanel("settings")),
      },
      {
        key: "notes", e2e: "notes", label: t("Notes", "메모"),
        onSelect: () => (showNotes ? setShowNotes(false) : openExclusivePanel("notes")),
      },
      { key: "transcript-search", label: t("Search", "검색"), onSelect: () => setTranscriptTools("search") },
      { key: "transcript-options", label: t("Options", "옵션"), onSelect: () => setTranscriptTools("options") },
    );
  }
  if (!isCollapsed) {
    // One quick switch between the three views; Full screen toggles back.
    const viewGroup = t("View", "보기");
    for (const [key, label] of [
      ["notch", t("Notch", "노치")], ["window", t("Window", "창")], ["fullscreen", t("Full screen", "전체 화면")],
    ] as const) {
      menuItems.push({
        key: `view-${key}`, label, group: viewGroup, role: "menuitemradio", checked: viewMode === key,
        onSelect: () => updateSettings({ viewMode: key === "fullscreen" && viewMode === key ? "window" : key }),
      });
    }
  }
  menuItems.push({
    key: "collapse", e2e: "minimize",
    label: isCollapsed ? t("Expand", "펼치기") : t("Collapse", "접기"),
    onSelect: () => setCollapsed(!isCollapsed),
  });

  return (
    <div
      // "deep": a bare attribute drags only when the pointer lands on this very
      // element, so the logo and status (children) never moved the window.
      // Buttons still opt out on their own; popovers below say "false".
      data-tauri-drag-region="deep"
      // Tauri maximizes on a header double-click (mouseup); a HUD must not.
      onMouseUp={(event) => { if (event.detail >= 2) event.stopPropagation(); }}
      className="glass-header hud-header relative flex items-center justify-between gap-2 rounded-t-[16px] px-3"
    >
      <div className="flex min-w-0 shrink items-center gap-1.5">
        <span className="type-heading shrink-0 leading-none text-accent-warm/90 text-[0.9375rem]">
          Malbit
        </span>

        {isRecording && (
          <div className="flex items-center gap-1.5" role="status" aria-label={t("Recording", "녹음 중")}>
            <div aria-hidden className="h-2 w-2 shrink-0 rounded-full bg-accent-ready" />
            <span className="whitespace-nowrap text-xs font-medium tabular-nums text-white/80">{statusText}</span>
          </div>
        )}
      </div>

      {liveControls}
      <div data-tauri-drag-region="false" className="no-drag flex shrink-0 items-center gap-0.5">
        <OverflowMenu
          label={t("More", "더 보기")}
          items={menuItems}
          placement="down"
          onOpenChange={onMenuOpenChange}
        />
        <button
          type="button"
          onClick={() => minimizeWindow()}
          title={m("chrome.minimize")}
          aria-label={m("chrome.minimize")}
          className="icon-button text-white/30 hover:text-white/70 transition-colors"
        >
          <Minus size={14} aria-hidden />
        </button>
        <button
          type="button"
          data-malbit-e2e="close"
          onClick={requestClose}
          title={isRecording ? m("chrome.closeRecording") : m("chrome.close")}
          aria-label={isRecording ? m("chrome.closeRecording") : m("chrome.close")}
          aria-haspopup={isRecording ? "dialog" : undefined}
          aria-expanded={isRecording ? closeConfirm !== null : undefined}
          className="icon-button text-white/30 hover:text-white/70 transition-colors"
        >
          <X size={14} aria-hidden />
        </button>
      </div>

      {/* F-20. Same shape as the footer's stop popover on purpose: the two
          controls impose the identical cost, so they ask the identical
          question. Quitting is not offered as the quiet default — the button
          that seals first is. */}
      {closeConfirm && (
        <div
          ref={closeDialogRef}
          role="dialog"
          tabIndex={-1}
          aria-modal="true"
          aria-label={m("chrome.closeWhileRecording")}
          aria-describedby="close-recording-consequence"
          data-tauri-drag-region="false"
          className="no-drag absolute right-3 top-full z-30 mt-1 w-64 rounded-lg border border-white/12 bg-black p-2.5 text-xs shadow-lg shadow-black/50"
        >
          {/* One line: while saving, the pending Stop is ours and needs no confirming. */}
          <p id="close-recording-consequence" aria-live="polite" className="mb-2 leading-snug text-white/80">
            {sealing && stillSaving
              ? t("Still finishing the captions…", "자막을 마무리하는 중입니다…")
              : stopIncomplete && !sealing
                ? t("Confirm Stop before closing", "닫기 전에 중지를 확인하세요")
                : m("chrome.closeRecordingBody")}
          </p>
          {closeError && <p role="alert" className="mb-2 text-white/90">{t("Not saved yet — keep this open", "아직 저장되지 않음 — 창을 열어 두세요")}</p>}
          {/* The native side stops asking after three presses. That is a real
              thing about to happen to the user's meeting, so it is said — as
              one plain sentence on the last press, not as a press counter. */}
          {closeConfirm.native && closeConfirm.pressesUntilForce === 1 && (
            <p className="mb-2 leading-snug text-accent-warn/80">
              {m("chrome.closeAgainUnsaved")}
            </p>
          )}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void sealAndClose()}
              disabled={sealing}
              className="rounded-md border border-white bg-white px-2 py-1 text-xs font-medium text-black transition-colors hover:bg-white/90 disabled:opacity-60"
            >
              {sealing ? m("chrome.saving") : m("chrome.saveClose")}
            </button>
            <button
              type="button"
              onClick={keepRecording}
              disabled={sealing}
              data-dialog-initial-focus
              className="glass-button px-2 py-1 text-xs disabled:opacity-60"
            >
              {m("chrome.keepRecording")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
