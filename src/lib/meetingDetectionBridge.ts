import type { MeetingDetectionController } from "./meetingDetection";

// Only Settings subscribes. Deferred native-state recovery must not re-render
// the HUD/transcript tree merely to hand its optional control a controller.
export function createMeetingDetectionBridge() {
  let current: MeetingDetectionController | undefined;
  const listeners = new Set<() => void>();
  return {
    get: () => current,
    set: (controller: MeetingDetectionController) => {
      current = controller;
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
  };
}
export type MeetingDetectionBridge = ReturnType<typeof createMeetingDetectionBridge>;
