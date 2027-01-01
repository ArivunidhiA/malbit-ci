import { useEffect, useState } from "react";
import type { ComponentType } from "react";
import type { MeetingDetectionFeatureProps } from "./MeetingDetectionFeature";

// The optional detector gets a real idle/demand import boundary. Its single
// controller stays mounted afterwards, including when Settings closes.
export function DeferredMeetingDetection({ demand, ...props }: MeetingDetectionFeatureProps & { demand: boolean }) {
  const [Feature, setFeature] = useState<ComponentType<MeetingDetectionFeatureProps> | null>(null);
  useEffect(() => {
    if (Feature) return;
    let cancelled = false;
    const load = () => {
      void import("./MeetingDetectionFeature").then((module) => {
        if (!cancelled) setFeature(() => module.MeetingDetectionFeature);
      }).catch(() => { /* Optional chunk failure cannot interrupt recording. */ });
    };
    if (demand) load();
    const idle = !demand && typeof window.requestIdleCallback === "function"
      ? window.requestIdleCallback(load, { timeout: 1000 }) : undefined;
    const timer = !demand && idle === undefined ? window.setTimeout(load, 0) : undefined;
    return () => {
      cancelled = true;
      if (idle !== undefined) window.cancelIdleCallback(idle);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [demand, Feature]);
  return Feature ? <Feature {...props} /> : null;
}
