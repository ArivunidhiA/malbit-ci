import { useEffect } from "react";
import { useAppStore } from "../stores/appStore";
import { sidecarStatus, ollamaStatus } from "../lib/services";

// Low-frequency fallback poll of the Rust shell's process-status commands.
// The sidecar's `health` WS broadcast is authoritative while connected; this
// poll keeps the Ollama dot honest and detects a dead sidecar process even
// when the WebSocket is down. Wrappers return null when the commands aren't
// available (plain browser dev / not merged yet) — that renders as neutral
// "unknown" and costs one no-op interval, never an error.
// R3: the persistent recording-time engine banner promises detection within
// five seconds even when the WebSocket health transition is missed.
const POLL_INTERVAL_MS = 4_000;

export function useServiceHealth() {
  const setPolledHealth = useAppStore((s) => s.setPolledHealth);

  useEffect(() => {
    let alive = true;
    let inFlight = false;

    const poll = async () => {
      if (inFlight) return; // never stack slow probes
      inFlight = true;
      try {
        const [sidecar, ollama] = await Promise.all([sidecarStatus(), ollamaStatus()]);
        if (!alive) return;
        setPolledHealth({
          sidecar: sidecar ? sidecar.running : null,
          ollama: ollama ? ollama.running : null,
        });
      } finally {
        inFlight = false;
      }
    };

    poll();
    const timer = setInterval(poll, POLL_INTERVAL_MS);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [setPolledHealth]);
}
