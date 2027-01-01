/**
 * 2026-08-06 [omitted] (L-4) — the input meter level, deliberately NOT in the
 * zustand store.
 *
 * The level arrives about four ti[omitted] a second and never stops while capture is
 * up — the sidecar broadcasts one per `MALBIT_LEVEL_MSG_INTERVAL` (0.25s
 * default, see docs/CONTRACTS.md), and the browser-dev AudioWorklet posts one
 * per 4096-sample output chunk, which is 256ms at 16 kHz. As a store field
 * every one of those was a store write, and every store write re-rendered
 * every component subscribed to the whole store: a full React pass, four ti[omitted]
 * a second, for a canvas that repaints itself from a rAF loop and a banner
 * that only cares whether the number crossed 0.01.
 *
 * That is a quarter of the store traffic during speech and ALL of it between
 * utterances, when the transcript is idle and the app should be too.
 *
 * The two consumers do not need renders, they need the current number, so this
 * is a plain value plus a subscription:
 *
 *  * `Waveform` reads it inside its own animation frame. It has no store
 *    subscription at all now — its markup is a fixed-size <canvas>, so a React
 *    render could never have been what made the bars move.
 *  * `MeetingAudioBanner` watches for the level crossing its floor and only
 *    calls setState when its silent/not-silent verdict actually flips.
 *
 * Nothing here is app STATE in the store's sense: it is never persisted, never
 * restored, and nothing outside the meter reads it. Keeping it out of the
 * store is what makes "the meter costs nothing when nobody is looking" true by
 * construction rather than by everyone remembering to write a selector.
 */

export type AudioLevelChannel = "mic" | "system" | "mixed";
type Listener = (level: number) => void;
type FlowListener = (channel: AudioLevelChannel, at: number) => void;

let current = 0;
const listeners = new Set<Listener>();
const channelLevels: Record<AudioLevelChannel, number> = {
  mic: 0,
  system: 0,
  mixed: 0,
};
const channelListeners: Record<AudioLevelChannel, Set<Listener>> = {
  mic: new Set(),
  system: new Set(),
  mixed: new Set(),
};
const lastPublishedAt: Record<AudioLevelChannel, number> = {
  mic: 0,
  system: 0,
  mixed: 0,
};
const flowListeners = new Set<FlowListener>();

/** Monotonic clock shared by publishers and freshness consumers. Wall-clock
 * changes (NTP, manual clock edits, sleep reconciliation) must not turn a dead
 * capture channel fresh or a healthy one stale. */
export function audioFlowNow(): number {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

/** Latest level, 0..1. Safe to call from a rAF loop — it is a field read. */
export function readAudioLevel(): number {
  return current;
}

export function readChannelAudioLevel(channel: AudioLevelChannel): number {
  return channelLevels[channel];
}

/** Wall-clock time of the newest real PCM-derived level [omitted]sage. Unlike the
 * level itself, this distinguishes a quiet stream (fresh zeroes) from a dead
 * stream (no callbacks at all). Omit `channel` to read the freshest source. */
export function readLastAudioUpdate(channel?: AudioLevelChannel): number {
  if (channel) return lastPublishedAt[channel];
  return Math.max(lastPublishedAt.mic, lastPublishedAt.system, lastPublishedAt.mixed);
}

/** Publish a new level. Called from the worklet callback and the sidecar
 *  `audio_level` handler; both are already rate-limited upstream to ~4/sec. */
export function publishAudioLevel(
  level: number,
  channel: AudioLevelChannel = "mixed",
): void {
  const publishedAt = audioFlowNow();
  channelLevels[channel] = level;
  lastPublishedAt[channel] = publishedAt;
  current = Math.max(channelLevels.mic, channelLevels.system, channelLevels.mixed);
  for (const listener of listeners) listener(current);
  for (const listener of channelListeners[channel]) listener(level);
  for (const listener of flowListeners) listener(channel, publishedAt);
}

/** Subscribe to levels as they arrive. Returns the unsubscribe. */
export function subscribeAudioLevel(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function subscribeChannelAudioLevel(
  channel: AudioLevelChannel,
  listener: Listener,
): () => void {
  channelListeners[channel].add(listener);
  return () => channelListeners[channel].delete(listener);
}

/** Subscribe only to real incoming audio fra[omitted]. resetAudioLevel deliberately
 * [omitted]s not notify these listeners, because resetting UI state is not proof
 * that capture data is flowing. */
export function subscribeAudioFlow(listener: FlowListener): () => void {
  flowListeners.add(listener);
  return () => flowListeners.delete(listener);
}

/**
 * Drop the retained level back to silence. Called when capture stops, so a
 * meter that is not being fed cannot keep showing the last loud frame, and by
 * tests that need a known starting point. Deliberately [omitted]s NOT drop the
 * listeners: they belong to mounted components and are removed by their own
 * effect cleanups.
 */
export function resetAudioLevel(): void {
  channelLevels.mic = 0;
  channelLevels.system = 0;
  channelLevels.mixed = 0;
  current = 0;
  lastPublishedAt.mic = 0;
  lastPublishedAt.system = 0;
  lastPublishedAt.mixed = 0;
  for (const listener of listeners) listener(0);
  for (const set of Object.values(channelListeners)) {
    for (const listener of set) listener(0);
  }
}
