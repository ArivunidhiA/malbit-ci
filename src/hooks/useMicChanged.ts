import { useEffect, useState } from "react";
import { useAppStore } from "../stores/appStore";
import { listAudioInputs } from "../lib/audioDevices";
import { isWindows } from "../lib/tauriWindow";

const POLL_MS = 30_000;

/** Windows: true while the chosen microphone is not connected, so the system default records instead. */
export function useMicChanged(): boolean {
  const chosen = useAppStore((s) => s.settings.audioDeviceId);
  const [missing, setMissing] = useState(false);
  useEffect(() => {
    if (!isWindows()) return;
    if (!chosen) { setMissing(false); return; }
    let cancelled = false;
    const check = () => void listAudioInputs().then((inputs) => {
      if (!cancelled) setMissing(inputs.length > 0 && !inputs.some((d) => d.deviceId === chosen));
    });
    check();
    const id = setInterval(check, POLL_MS);
    return () => { cancelled = true; clearInterval(id); };
  }, [chosen]);
  return missing;
}
