import { create, createStore, useStore } from "zustand";
import type { AppState } from "./types";
import { createSettingsSlice, type SettingsSlice } from "./slices/settingsSlice";
import { createUiSlice } from "./slices/uiSlice";
import { createCaptureSlice } from "./slices/captureSlice";
import { createSessionSlice } from "./slices/sessionSlice";
import { createTranscriptSlice } from "./slices/transcriptSlice";
import { createNotesSlice } from "./slices/notesSlice";
import { createClaimsSlice } from "./slices/claimsSlice";
import { createLedgerSlice } from "./slices/ledgerSlice";
import { createSearchSlice } from "./slices/searchSlice";
import { createChatSlice } from "./slices/chatSlice";
import { createChangeReviewSlice } from "./slices/changeReviewSlice";
import { createEomSlice } from "./slices/eomSlice";
import { createPurgeSlice } from "./slices/purgeSlice";
import { createPreferencesSlice } from "./slices/preferencesSlice";
import { createKnowledgeSlice } from "./slices/knowledgeSlice";
import { createTermLearningSlice } from "./slices/termLearningSlice";

export type { PolledHealth } from "./slices/sessionSlice";
export { isSidecarMessageForVisibleSession } from "./slices/transcriptSlice";

const settingsStore = createStore<SettingsSlice>((_set, get, api) => createSettingsSlice(
  // Legacy selectors still compose settings with live and session state. Pass
  // edits through that publication point until those callers are migrated.
  (update) => useAppStore.setState(typeof update === "function" ? (state) => update(state) : update),
  get,
  api,
));
const settingsKeys = Object.keys(settingsStore.getInitialState()) as (keyof SettingsSlice)[];

export const useSettingsStore = Object.assign(
  <Value>(selector: (state: SettingsSlice) => Value) => useStore(settingsStore, selector),
  { getState: settingsStore.getState, subscribe: settingsStore.subscribe },
);

// Combined store, assembled from the slices under ./slices/ (zustand
// "slices pattern" — https://zustand.docs.pmnd.rs/guides/slices-pattern).
// Each slice owns one cohesive piece of state/actions; this file is purely
// the wiring that stitches them into a single store.
//
// 2026-08-06 audit (L-4) — READ THIS BEFORE "SIMPLIFYING" A COMPONENT'S READ.
//
// Never call `useAppStore()` with no selector in a component. A selector-less
// read subscribes to the WHOLE store, and this store is written 15-30 times a
// second while someone is speaking (`handleSidecarMessage` in
// slices/transcriptSlice.ts). Twenty components did exactly that, so every
// sidecar message re-rendered essentially the entire HUD — including panels
// that were closed and banners that were rendering nothing. That is not a
// tidiness point on this product: the WebView shares a thermal envelope with
// whisper on the GPU and an 8B model, so those renders come out of
// transcription quality on a laptop that is already throttling.
//
// Two things make a selector actually work:
//
//  * `useShallow` (or a per-field selector). zustand re-renders on
//    referential inequality, so `useAppStore((s) => ({ a: s.a, b: s.b }))`
//    allocates a fresh object on every store write and is no better than no
//    selector at all. Measured — it re-renders exactly as often.
//  * Selecting the SCALAR a component actually shows, not the collection it
//    is derived from. Footer.tsx is the worked example: it needs two values
//    out of `chunks`, and subscribing to `chunks` would have re-rendered it
//    on every message for a two-character language tag.
//
// Anything a component reads through a store GETTER during render (e.g.
// `searchBlockedReason()`) must also have that getter's own inputs in the
// selector, or the derived value goes stale.
//
// src/renderBudget.test.tsx measures all of this and holds the budget; it
// also asserts every converted component still re-renders when its own data
// changes, which is the half that matters more.
export const useAppStore = create<AppState>((set, get, api) => ({
  ...settingsStore.getInitialState(),
  ...createUiSlice(set, get, api),
  ...createCaptureSlice(set, get, api),
  ...createSessionSlice(set, get, api),
  ...createTranscriptSlice(set, get, api),
  ...createNotesSlice(set, get, api),
  ...createClaimsSlice(set, get, api),
  ...createLedgerSlice(set, get, api),
  ...createSearchSlice(set, get, api),
  ...createChatSlice(set, get, api),
  ...createChangeReviewSlice(set, get, api),
  ...createEomSlice(set, get, api),
  ...createPurgeSlice(set, get, api),
  ...createPreferencesSlice(set, get, api),
  ...createKnowledgeSlice(set, get, api),
  ...createTermLearningSlice(set, get, api),
}));

// Register before external subscribers so a mixed legacy update exposes
// matching snapshots to both subscriber sets. A live-only write never wakes
// settings subscribers or creates a new settings snapshot.
useAppStore.subscribe((state, previous) => {
  if (settingsKeys.some((key) => !Object.is(state[key], previous[key]))) {
    const settings = Object.fromEntries(settingsKeys.map((key) => [key, state[key]])) as unknown as SettingsSlice;
    settingsStore.setState(settings, true);
  }
});
