// P1.003 — IME-aware debounced note saving.
//
// The hazard this exists for is specific to Korean (and Japanese/Chinese)
// input. While an IME is composing a syllable, the <textarea>'s value holds
// PARTIAL jamo: typing 한 passes through "ㅎ" then "하" then "한". A naive
// debounce fires on `input` events and would happily persist "하" as the
// user's note, or ship it to a projection, or — worse — save a half-formed
// syllable and then have the IME replace it, producing duplicated or dropped
// characters. English typing has no such intermediate state, which is exactly
// why this bug survives testing in English and appears the moment a Korean
// speaker uses the product.
//
// The rule is simple and absolute: never save while composition is active.
// A pending save is held until `compositionend`, then debounced normally.
//
// Kept as a pure state machine (no React, no timers, no DOM) so the behavior
// is testable directly, matching how the rest of src/lib is structured. The
// component owns the actual setTimeout and calls into this.

import { richNoteText, sameRichNote, type RichNote } from "./richNote";

let documentSequence = 0;
export interface EditorState {
  readonly documentKey: number;
  readonly richValue?: RichNote;
  readonly savedRichValue?: RichNote;
  readonly readOnly?: boolean;
  readonly saveBlocked?: boolean;
  /** Text last handed to us by the input element. */
  readonly value: string;
  /** Text most recently persisted, used to suppress no-op saves. */
  readonly savedValue: string;
  /** True between compositionstart and compositionend. */
  readonly composing: boolean;
  /** Monotonic ms timestamp of the last change that still needs saving. */
  readonly dirtySince: number | null;
}

export const DEFAULT_DEBOUNCE_MS = 600;

export function initialState(saved = "", rich?: unknown, readOnly = false): EditorState {
  let richValue: RichNote | undefined;
  if (rich !== undefined) {
    try {
      if (richNoteText(rich) !== saved) throw new Error("Mismatched plain text");
      richValue = JSON.parse(JSON.stringify(rich)) as RichNote;
    } catch { readOnly = true; }
  }
  return { documentKey: ++documentSequence, value: saved, savedValue: saved,
    richValue, savedRichValue: richValue, readOnly, composing: false, dirtySince: null };
}

/** The user typed, or the IME updated its in-progress composition. */
export function onInput(
  state: EditorState,
  value: string,
  now: number,
  richValue?: RichNote,
): EditorState {
  if (state.readOnly || (state.richValue && !richValue)) return state;
  let saveBlocked = false;
  if (richValue) {
    try { if (richNoteText(richValue) !== value) saveBlocked = true; }
    catch { saveBlocked = true; }
  }
  if (value === state.value && sameRichNote(richValue, state.richValue)) return state;
  return {
    ...state,
    value,
    richValue,
    saveBlocked,
    // A change during composition still marks us dirty — we simply refuse to
    // SAVE until composition ends. Losing the dirty flag here would mean a
    // composed syllable that is never followed by another keystroke never
    // gets saved at all.
    dirtySince: state.dirtySince ?? now,
  };
}

export function onCompositionStart(state: EditorState): EditorState {
  return { ...state, composing: true };
}

export function onCompositionEnd(
  state: EditorState,
  value: string,
  now: number,
  richValue?: RichNote,
): EditorState {
  // compositionend carries the final composed text, which may differ from the
  // last `input` value. Take it as authoritative.
  const next = onInput({ ...state, composing: false }, value, now, richValue);
  return { ...next, composing: false };
}

/**
 * Whether a save should run right now.
 *
 * Deliberately conservative: composing blocks the save unconditionally, and
 * an unchanged value never writes. `force` is for blur / stop-recording /
 * unmount, where waiting out the debounce would risk losing the text — but
 * even force will not write mid-composition, because the value at that
 * instant is not what the user means to have written.
 */
export function shouldSave(
  state: EditorState,
  now: number,
  debounceMs: number = DEFAULT_DEBOUNCE_MS,
  force = false,
): boolean {
  if (state.composing || state.readOnly || state.saveBlocked) return false;
  if (state.dirtySince === null) return false;
  if (!hasUnsavedChanges(state)) return false;
  if (force) return true;
  return now - state.dirtySince >= debounceMs;
}

/** Record that `value` was durably persisted. */
export function onSaved(state: EditorState, value: string, richValue?: RichNote): EditorState {
  // Only clear the dirty flag if nothing changed while the save was in
  // flight; otherwise the newer keystrokes would never be written.
  if (state.value !== value || !sameRichNote(state.richValue, richValue)) {
    return { ...state, savedValue: value, savedRichValue: richValue };
  }
  return { ...state, savedValue: value, savedRichValue: richValue, dirtySince: null };
}

/**
 * Record that a save FAILED (P1.006 — unsaved text is never silently lost).
 * The state stays dirty so the next tick retries, and `savedValue` is
 * untouched so we never believe text reached disk when it did not.
 */
export function onSaveFailed(state: EditorState, now: number): EditorState {
  return { ...state, dirtySince: state.dirtySince ?? now };
}

/** True when the editor holds text that is not yet on disk. */
export function hasUnsavedChanges(state: EditorState): boolean {
  return state.value !== state.savedValue || !sameRichNote(state.richValue, state.savedRichValue);
}
