import { Loader2, Square } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import { uiMessage, uiText } from "../lib/uiLanguage";
import { OverflowMenu, type OverflowItem } from "./OverflowMenu";

export type { MeetingType } from "../types";

interface FooterProps {
  onStartRecording: () => void;
  onStopRecording: () => void;
  compact?: boolean;
}

export function Footer({
  onStartRecording,
  onStopRecording,
  compact = false,
}: FooterProps) {
  // 2026-08-06 audit (L-4): the footer is the hardest of these to get right,
  // because it is the one always-visible surface that genuinely derives from
  // the transcript — and `chunks` is replaced on every single sidecar message.
  // Subscribing to the array would re-render the whole footer 15-30 times a
  // second for a two-character language tag that changes once a minute. So the
  // two transcript-derived values are selected as SCALARS instead: the
  // selector still runs per write (it must), but the footer only re-renders
  // when the number or the tag actually changes.
  const {
    isRecording,
    showSettings,
    setShowSettings,
    showNotes, setShowNotes,
    showChat, setShowChat,
    showSessions,
    setShowSessions,
    openExclusivePanel,
    capturePending,
    knowledgeBusy,
    startIntent,
    setStartIntent,
    speechNotIncluded,
    uiLanguage,
  } = useAppStore(
    useShallow((s) => ({
      isRecording: s.isRecording,
      capturePending: s.capturePending,
      knowledgeBusy: s.knowledgeBusy,
      startIntent: s.startIntent,
      speechNotIncluded: s.speechNotIncluded,
      setStartIntent: s.setStartIntent,
      uiLanguage: s.settings.uiLanguage,
      showSettings: s.showSettings,
      setShowSettings: s.setShowSettings,
      showNotes: s.showNotes, setShowNotes: s.setShowNotes,
      showChat: s.showChat, setShowChat: s.setShowChat,
      showSessions: s.showSessions,
      setShowSessions: s.setShowSessions,
      openExclusivePanel: s.openExclusivePanel,
    }))
  );
  const m = (key: Parameters<typeof uiMessage>[1]) => uiMessage(uiLanguage, key);
  const archiveLocked = isRecording || capturePending;

  // 2026-08-06 audit (X-9): this was the one control with no accessible name
  // in the state where it does the destructive thing — `title` was set only
  // for the disabled "engine still loading" case, so while recording a screen
  // reader announced it as its bare icon plus the word "Stop", and nothing
  // said what stopping costs.
  //
  // The cost is in the NAME, not the tooltip: with an aria-label present a
  // `title` stops contributing to the accessible name and degrades to a
  // description that is announced late or not at all, so putting it there
  // would have reached sighted mouse users only. The visible word "Stop" is
  // still contained in the name (WCAG 2.5.3).
  //
  // In the recording state it now also declares the popup it opens. That is
  // not decoration: this button no longer stops anything. Its only job is to
  // ASK, which is what makes a stray double-click on a 26px button in a
  // frameless always-on-top overlay harmless — a second click just re-asks.
  // 2026-08-08 audit (F-25): the third state this button always had and never
  // showed. `isRecording` only flips once the sidecar has accepted every
  // capture channel, which for a meeting's system channel can take a real
  // moment (ScreenCaptureKit permission + display enumeration). Until now the
  // button sat there saying "Record", enabled, through all of it — so the
  // honest response to a slow start was to press it again, which starts a
  // second session.
  const starting = capturePending && !isRecording;
  // A press before the engine is ready is remembered (F20), not refused: the
  // button stays clickable, shows "Starting…", and a second click cancels.
  const queued = startIntent !== null && !isRecording && !starting;

  const noSpeech = speechNotIncluded && !isRecording;
  const recordLabel = isRecording ? m("footer.stop") : starting || queued ? m("footer.starting") : m("footer.record");

  // Secondary actions live in one menu so Record stays the only loud control.
  const menuItems: OverflowItem[] = [
    {
      key: "settings", e2e: "settings", label: m("footer.settings"),
      onSelect: () => (showSettings ? setShowSettings(false) : openExclusivePanel("settings")),
    },
    {
      key: "notes", e2e: "notes", label: m("footer.notes"),
      onSelect: () => (showNotes ? setShowNotes(false) : openExclusivePanel("notes")),
    },
    {
      key: "ai", e2e: "ai", label: "AI", disabled: archiveLocked,
      onSelect: () => (showChat ? setShowChat(false) : openExclusivePanel("chat")),
    },
  ];
  const recordButton = (
    <button
      type="button"
      data-malbit-e2e="record"
      onClick={isRecording ? onStopRecording : queued ? () => setStartIntent(null) : onStartRecording}
      // Disabled for the whole startup window, so the second press cannot
      // be issued at all. HUD.handleStartRecording refuses re-entry too —
      // this is the visible half of that guard, not a substitute for it.
      disabled={!isRecording && (noSpeech || starting || knowledgeBusy)}
      title={recordLabel}
      aria-label={recordLabel}
      aria-busy={starting || queued || undefined}
      aria-keyshortcuts="Meta+Shift+R Control+Shift+R"
      className={`flex shrink-0 appearance-none items-center gap-1.5 rounded-lg px-4 py-1.5 text-xs font-medium transition-[background-color,border-color,color,scale] duration-press ease-press ${
        isRecording
          ? "border border-transparent bg-white/15 text-white hover:bg-white/25"
          : starting
            ? "bg-white/5 text-white/50 border border-white/15 cursor-wait"
            : queued
              ? "bg-white/5 text-white/50 border border-white/15"
              : !knowledgeBusy && !noSpeech
              ? "bg-white/15 text-white border border-white/40 hover:bg-white/20"
              : "bg-white/5 text-white/30 border border-white/10 cursor-not-allowed"
      }`}
    >
      {(starting || queued) && (
        <Loader2 size={12} className="animate-spin" />
      )}
      {isRecording && <Square size={12} aria-hidden />}
      {recordLabel}
    </button>
  );

  // The live header already carries its own menu; here only Stop is needed.
  if (compact) return <div data-tauri-drag-region="false" className="no-drag flex shrink-0 items-center gap-1">{recordButton}</div>;

  return (
    <div className="glass-footer flex items-center justify-between gap-3 rounded-b-[16px] px-3 py-2.5">
      <div className="flex min-w-0 shrink items-center gap-2">
        {recordButton}
        <button
          type="button"
          data-malbit-e2e="meetings"
          onClick={() => (showSessions ? setShowSessions(false) : openExclusivePanel("sessions"))}
          disabled={archiveLocked}
          title={m("footer.meetings")}
          className={`rounded-md px-2 py-1 text-xs transition-colors ${
            archiveLocked ? "cursor-not-allowed text-white/25"
              : showSessions ? "text-white/70" : "text-white/40 hover:text-white/70"
          }`}
        >
          {m("footer.meetings")}
        </button>
      </div>

      {/* F-24: the window can still be narrow, so this row reveals progressively. */}
      <div className="flex min-w-0 shrink-0 items-center gap-3">
        <OverflowMenu label={uiText(uiLanguage, "More", "더 보기")} items={menuItems} placement="up" />
      </div>
    </div>
  );
}
