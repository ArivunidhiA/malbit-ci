import type { StateCreator } from "zustand";
import type { HudSettings } from "../../types";
import { persistedDeclaredMode } from "../../lib/captureMode";
import { parseMalbitConfig, type MalbitConfig } from "../../lib/malbitConfig";
import { readSidecarConfig, writeSidecarConfig } from "../../lib/services";
import { applyOpacityTint, applyOpacityVars } from "../../lib/opacity";

// Quiet time after the last slider move before the native config is written.
const OPACITY_WRITE_DEBOUNCE_MS = 250;

const SETTINGS_KEY = "malbit.hud.settings";
const MODE_DECLARATION_KEY = "malbit.hud.mode-declared.v1";
// Bumped when the final minimalist navigation shipped so installations that
// briefly ran the earlier in-progress build get one clean reset too.
// Set only when the user picks a font size. Every settings write persists the
// whole object, so a stored "medium" alone cannot tell "chose Medium" from
// "never touched it" (it was the old default).
const FONT_SIZE_CHOSEN_KEY = "malbit.hud.font-size-chosen.v1";
// Same idea for the view: the first build with views stored "window" as a
// default, so only this marker tells a real choice from an untouched default.
const VIEW_MODE_CHOSEN_KEY = "malbit.hud.view-mode-chosen.v1";

const DEFAULT_SETTINGS: HudSettings = {
  opacity: 90,
  // Owner decision 2026-12-17: the notch is the default view; Window and
  // Full screen are one tap away in the More menu.
  viewMode: "notch",
  fontSize: "small",
  autoPlayTts: false,
  // 2026-08-23 (owner decision 37): always-dual capture — "meeting" is the
  // only mode; the selector is gone. persistedDeclaredMode pins old values.
  mode: "meeting",
  onlineIncludeMyVoice: true,
  // Meeting text is confidential by default. Users may explicitly opt out
  // when they need to capture the Malbit window itself.
  contentProtected: true,
  clickThrough: false,
  primaryLang: "auto",
  // Speech is detected automatically and generated files preserve both sides.
  // These are product defaults rather than choices users have to maintain.
  docLangs: "en+ko",
  // The "notetaker" role: your own recap and notes, but nothing the team
  // would have to reconcile. Minutes and the open-items tracker are the
  // meeting owner's to publish, and default off for everyone else.
  artifacts: {
    summary: true,
    minutes: false,
    open_items: false,
    notes: true,
    documents: true,
  },
  audioDeviceId: "",
  meetingType: "other",
  showWrapUp: true,
  uiLanguage: "en",
};

const FONT_SIZES: readonly string[] = ["small", "medium", "large", "room"];
const VIEW_MODES: readonly string[] = ["notch", "window", "fullscreen"];

function loadSettings(): HudSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    // Always force clickThrough off on load: a persisted `true` from an older
    // build would reopen the window unclickable with no on-screen way back.
    // Also force opacity to 90 on every open (per request: it should always
    // start at 90%; the user can still change it during the session).
    if (raw) {
      const parsed = JSON.parse(raw);
      // Builds that auto-detected mode rewrote this same settings field from
      // helper launch success. Without explicit provenance that old value is
      // not a user declaration, so migrate it fail-safe to Presentation.
      const mode = persistedDeclaredMode(
        parsed.mode,
        localStorage.getItem(MODE_DECLARATION_KEY) === "1"
      );
      const onlineIncludeMyVoice = typeof parsed.onlineIncludeMyVoice === "boolean"
        ? parsed.onlineIncludeMyVoice
        : mode === "meeting";
      // A stored "medium" without the chosen marker is the old default, not a
      // choice: it becomes the new default. Other stored sizes were picked.
      const fontSize = parsed.fontSize === "medium" && localStorage.getItem(FONT_SIZE_CHOSEN_KEY) !== "1"
        ? DEFAULT_SETTINGS.fontSize
        : parsed.fontSize;
      return {
        ...DEFAULT_SETTINGS,
        ...parsed,
        fontSize: FONT_SIZES.includes(fontSize) ? fontSize : DEFAULT_SETTINGS.fontSize,
        viewMode: VIEW_MODES.includes(parsed.viewMode)
          && (parsed.viewMode !== "window" || localStorage.getItem(VIEW_MODE_CHOSEN_KEY) === "1")
          ? parsed.viewMode : DEFAULT_SETTINGS.viewMode,
        mode,
        onlineIncludeMyVoice,
        primaryLang: "auto",
        docLangs: "en+ko",
        clickThrough: false,
        opacity: 90,
      };
    }
  } catch {
    /* ignore */
  }
  return DEFAULT_SETTINGS;
}

export interface SettingsSlice {
  settings: HudSettings;
  updateSettings: (settings: Partial<HudSettings>) => void;
  /** Write any debounced setting (the opacity slider) to the native config now. */
  flushSettingsWrites: () => void;
  loadRuntimeSettings: () => Promise<void>;
  captureBatching: { enabled: boolean; backend: string; canDisable: boolean } | null;
  captureBatchingPending: { requestId: string; command: "get_capture_batching" | "set_capture_batching" } | null;
  captureBatchingError: string | null;
  beginCaptureBatching: (requestId: string, command: "get_capture_batching" | "set_capture_batching") => boolean;
  applyCaptureBatchingReply: (frame: Record<string, unknown>) => void;
  failCaptureBatching: (requestId: string, message: string) => void;
  resetCaptureBatching: () => void;
}

export const createSettingsSlice: StateCreator<SettingsSlice> = (set, get) => {
  const editVersions = { primaryLang: 0, opacity: 0, onlineIncludeMyVoice: 0 };
  let pendingVoiceWrites = 0;
  // Opacity moves at pointer rate. The visual is applied on every move; the
  // native config is written once, shortly after the last move.
  let opacityTimer: ReturnType<typeof setTimeout> | null = null;
  let opacityWritesInFlight = 0;
  const writeConfig = (patch: Partial<MalbitConfig>, release?: () => void) => {
    const opacityWrite = patch.hud_opacity !== undefined;
    if (opacityWrite) opacityWritesInFlight += 1;
    try {
      void writeSidecarConfig(JSON.stringify(patch)).finally(() => {
        release?.();
        if (opacityWrite) opacityWritesInFlight -= 1;
      }).catch(() => {});
    } catch {
      release?.();
      if (opacityWrite) opacityWritesInFlight -= 1;
      // Preview-only hosts may provide no native writer.
    }
  };
  const flushOpacityWrite = () => {
    if (opacityTimer === null) return;
    clearTimeout(opacityTimer);
    opacityTimer = null;
    applyOpacityVars(get().settings.opacity);
    writeConfig({ hud_opacity: get().settings.opacity / 100 });
  };
  return {
  settings: loadSettings(),
  captureBatching: null,
  captureBatchingPending: null,
  captureBatchingError: null,
  beginCaptureBatching: (requestId, command) => {
    if (get().captureBatchingPending) return false;
    set({ captureBatchingPending: { requestId, command }, captureBatchingError: null });
    return true;
  },
  applyCaptureBatchingReply: (frame) => {
    const pending = get().captureBatchingPending;
    if (!pending || frame.request_id !== pending.requestId) return;
    if (frame.type === "error" && frame.cmd === pending.command) {
      set({ captureBatchingPending: null,
        captureBatchingError: typeof frame.error === "string" ? frame.error : "Capture batching is unavailable." });
    } else if (frame.type === "capture_batching" && frame.applied === true
        && typeof frame.enabled === "boolean"
        && ((frame.backend === "sqlite_hwm_v1" && frame.can_disable === true)
          || (frame.backend === "append_ledger_v1" && frame.can_disable === false && frame.enabled === true))) {
      set({ captureBatching: { enabled: frame.enabled, backend: frame.backend, canDisable: frame.can_disable },
        captureBatchingPending: null, captureBatchingError: null });
    }
  },
  failCaptureBatching: (requestId, message) => {
    if (get().captureBatchingPending?.requestId === requestId) {
      set({ captureBatching: null, captureBatchingPending: null, captureBatchingError: message });
    }
  },
  resetCaptureBatching: () => set({ captureBatching: null, captureBatchingPending: null, captureBatchingError: null }),

  loadRuntimeSettings: async () => {
    const versions = { ...editVersions };
    const voiceWritePendingAtRead = pendingVoiceWrites > 0;
    const opacityWritePendingAtRead = opacityTimer !== null || opacityWritesInFlight > 0;
    try {
      const raw = await readSidecarConfig();
      if (raw === null) return;
      const config = parseMalbitConfig(raw);
      set((state) => ({ settings: {
        ...state.settings,
        primaryLang: editVersions.primaryLang === versions.primaryLang ? config.source_lang : state.settings.primaryLang,
        opacity: !opacityWritePendingAtRead && opacityTimer === null && opacityWritesInFlight === 0
          && editVersions.opacity === versions.opacity
          ? Math.round(config.hud_opacity * 100) : state.settings.opacity,
        onlineIncludeMyVoice: !voiceWritePendingAtRead && pendingVoiceWrites === 0
          && editVersions.onlineIncludeMyVoice === versions.onlineIncludeMyVoice
          ? config.include_my_voice : state.settings.onlineIncludeMyVoice,
      } }));
      applyOpacityVars(get().settings.opacity);
    } catch {
      // Browser preview keeps its local preferences when native settings are unavailable.
    }
  },

  flushSettingsWrites: () => flushOpacityWrite(),

  updateSettings: (newSettings) => {
    const patch: Partial<MalbitConfig> = {};
    const writesVoice = newSettings.onlineIncludeMyVoice !== undefined;
    if (newSettings.primaryLang !== undefined) {
      editVersions.primaryLang += 1;
      patch.source_lang = newSettings.primaryLang;
    }
    if (newSettings.opacity !== undefined) {
      editVersions.opacity += 1;
      patch.hud_opacity = newSettings.opacity / 100;
    }
    if (writesVoice) {
      editVersions.onlineIncludeMyVoice += 1;
      pendingVoiceWrites += 1;
      patch.include_my_voice = newSettings.onlineIncludeMyVoice;
    }
    set((state) => {
      const settings = { ...state.settings, ...newSettings };
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
        if (newSettings.fontSize !== undefined) localStorage.setItem(FONT_SIZE_CHOSEN_KEY, "1");
        if (newSettings.viewMode !== undefined) localStorage.setItem(VIEW_MODE_CHOSEN_KEY, "1");
      } catch {
        /* ignore */
      }
      return { settings };
    });
    // Visual first, in this same task: never behind IPC, disk, or a render.
    const keys = Object.keys(patch);
    if (newSettings.opacity !== undefined) {
      // Slider drag = tint only; a write that carries other settings commits.
      if (keys.length === 1) applyOpacityTint(newSettings.opacity);
      else applyOpacityVars(newSettings.opacity);
    }
    if (keys.length === 0) return;
    if (keys.length === 1 && patch.hud_opacity !== undefined) {
      // Slider drag: coalesce to one write after the last move (or at release).
      if (opacityTimer !== null) clearTimeout(opacityTimer);
      opacityTimer = setTimeout(() => flushOpacityWrite(), OPACITY_WRITE_DEBOUNCE_MS);
      return;
    }
    if (opacityTimer !== null) {
      // A drag is still pending: it rides along with this write.
      clearTimeout(opacityTimer);
      opacityTimer = null;
      applyOpacityVars(get().settings.opacity);
      patch.hud_opacity = get().settings.opacity / 100;
    }
    writeConfig(patch, writesVoice ? () => { pendingVoiceWrites -= 1; } : undefined);
  },

  // declareMode was removed 2026-08-23 with the mode selector (owner
  // decision 37): capture is always dual, so there is no mode to declare.
  };
};
