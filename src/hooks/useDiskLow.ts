import { useEffect, useState } from "react";
import { storageStatus } from "../lib/services";
import { isWindows } from "../lib/tauriWindow";

const POLL_MS = 60_000;

/** Windows: true while free disk space is low or critical (checked once a minute). */
export function useDiskLow(): boolean {
  const [low, setLow] = useState(false);
  useEffect(() => {
    if (!isWindows()) return;
    let cancelled = false;
    const check = () => void storageStatus().then((s) => {
      if (!cancelled) setLow(s?.pressure === "low" || s?.pressure === "critical");
    }).catch(() => {});
    check();
    const id = setInterval(check, POLL_MS);
    return () => { cancelled = true; clearInterval(id); };
  }, []);
  return low;
}
