import { useRef, useCallback, useEffect } from "react";
import { useAppStore } from "../stores/appStore";
import { micErrorMessage } from "../lib/micError";
import { resetAudioLevel } from "../lib/audioLevel";
export function useAudio(sendAudio: (data: ArrayBuffer) => void) {
  const captureGeneration = useRef(0);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const nodeRef = useRef<AudioWorkletNode | null>(null);
  const muteRef = useRef<GainNode | null>(null);
  // 2026-08-06 audit (L-4): per-action selectors. This hook is called from
  // HUD, the root of the tree, so a whole-store subscription here re-rendered
  // the ENTIRE HUD on every sidecar message — the single most expensive
  // instance of the selector-less pattern in the app. Actions are stable
  // references, so these three subscriptions never fire a render at all.
  const setRecording = useAppStore((s) => s.setRecording);
  const setMicError = useAppStore((s) => s.setMicError);

  const stopRecording = useCallback(() => {
    captureGeneration.current += 1;
    nodeRef.current?.port.close();
    nodeRef.current?.disconnect();
    muteRef.current?.disconnect();
    audioCtxRef.current?.close();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    nodeRef.current = null;
    muteRef.current = null;
    audioCtxRef.current = null;
    streamRef.current = null;
    setRecording(false);
    // The meter is not fed while capture is down; leaving the last frame's
    // level retained would freeze the bars mid-gesture.
    resetAudioLevel();
  }, [setRecording]);

  // Returns true once audio is live and streaming, false if access failed.
  // Pass a deviceId (Meeting mode) to capture a chosen system-audio input
  // (e.g. BlackHole) with mic DSP disabled; otherwise the default mic is used.
  const startRecording = useCallback(
    async (
      opts?: { deviceId?: string },
      beforeStreaming?: () => boolean,
    ): Promise<boolean> => {
    if (audioCtxRef.current || streamRef.current) return true;
    const generation = captureGeneration.current;
    const isCurrent = () => generation === captureGeneration.current;
    try {
      const { startBrowserCapture } = await import("../lib/browserCapture");
      // Stop/unmount during chunk loading must not start a new capture.
      if (!isCurrent()) return false;
      return await startBrowserCapture({
        streamRef, audioCtxRef, nodeRef, muteRef, setRecording, setMicError,
        sendAudio, stopRecording, isCurrent,
      }, opts, beforeStreaming);
    } catch (err) {
      if (!isCurrent()) return false;
      console.error("Failed to start recording:", err);
      setMicError(micErrorMessage(err));
      stopRecording();
      return false;
    }
    },
    [sendAudio, setRecording, setMicError, stopRecording]
  );

  // Stop recording (release mic + close the AudioContext) if the component
  // unmounts mid-recording, so we never leak the mic or a live graph.
  useEffect(() => stopRecording, [stopRecording]);

  return { startRecording, stopRecording };
}
