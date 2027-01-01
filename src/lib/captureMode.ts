import type { HudMode } from "../types";

export type CaptureSource = "mic" | "system";

export interface DeclaredCapturePlan {
  mode: HudMode;
  sources: readonly CaptureSource[];
}

// 2026-08-23 (owner decision 37, executed): capture is ALWAYS dual. The
// three-mode selector is gone — in a conference room nothing plays on the
// system channel, in an online meeting the mic simply hears the room, so
// recording both is correct everywhere and the user never has to predict
// their meeting type (or discover mid-meeting that they predicted wrong).
// `HudMode` survives only as persisted-session metadata; every historical
// value now maps to the dual plan.
export function persistedDeclaredMode(
  _value: unknown,
  _declarationRecorded: boolean
): HudMode {
  return "meeting";
}

/**
 * The one capture plan: both sources, always.
 *
 * A helper launch only proves that a process/device path opened. It says
 * nothing about whether that source contains speech, so launch outcomes must
 * never be fed back into planning. If one source's helper cannot start
 * (e.g. a missing permission), the meeting still records with the other —
 * HUD.tsx degrades instead of refusing.
 */
export function capturePlanForDeclaredMode(_mode: HudMode): DeclaredCapturePlan {
  return { mode: "meeting", sources: ["mic", "system"] };
}
