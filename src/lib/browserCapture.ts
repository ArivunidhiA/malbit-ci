import type { MutableRefObject } from "react";
import { micErrorMessage } from "./micError";
import type { NoticeKey } from "./notices";
import { publishAudioLevel } from "./audioLevel";
// Keep a blob URL: packaged WKWebView/CSP cannot load an inlined data URL.
import workletSrc from "../audio/recorder-worklet.js?raw";

interface CaptureResources {
  streamRef: MutableRefObject<MediaStream | null>;
  audioCtxRef: MutableRefObject<AudioContext | null>;
  nodeRef: MutableRefObject<AudioWorkletNode | null>;
  muteRef: MutableRefObject<GainNode | null>;
  setRecording: (value: boolean) => void;
  setMicError: (notice: NoticeKey | null) => void;
  sendAudio: (data: ArrayBuffer) => void;
  stopRecording: () => void;
  isCurrent: () => boolean;
}

export async function startBrowserCapture(
  { streamRef, audioCtxRef, nodeRef, muteRef, setRecording, setMicError,
    sendAudio, stopRecording, isCurrent }: CaptureResources,
  opts?: { deviceId?: string },
  beforeStreaming?: () => boolean,
): Promise<boolean> {
    // Guard against double-start: if we already hold a context/stream, don't
    // overwrite it (which would orphan the old graph and leak the mic).
    if (audioCtxRef.current || streamRef.current) {
      return true;
    }
    // Clear any stale banner from a previous failed attempt before retrying,
    // so a successful retry never leaves an old error visible.
    setMicError(null);
    try {
      const audioConstraints: MediaTrackConstraints = opts?.deviceId
        ? {
            deviceId: { exact: opts.deviceId },
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          }
        : {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          };
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: audioConstraints,
      });
      if (!isCurrent()) {
        // This late stream was never published to the shared owner. Stop only
        // its tracks: a newer Start may already own the shared refs.
        stream.getTracks().forEach((track) => track.stop());
        return false;
      }
      streamRef.current = stream;

      // Use the context's native rate; the worklet resamples to 16 kHz.
      const audioCtx = new AudioContext();
      audioCtxRef.current = audioCtx;
      const workletUrl = URL.createObjectURL(
        new Blob([workletSrc], { type: "text/javascript" })
      );
      try {
        await audioCtx.audioWorklet.addModule(workletUrl);
      } finally {
        URL.revokeObjectURL(workletUrl);
      }
      // Stop/unmount already released this attempt's published resources.
      // Do not rebuild its graph or touch a newer attempt's refs/state.
      if (!isCurrent()) return false;
      console.log("[audio] context sampleRate:", audioCtx.sampleRate);

      const source = audioCtx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(audioCtx, "recorder-processor");
      nodeRef.current = node;

      node.port.onmessage = (e) => {
        const { pcm, level } = e.data as { pcm: ArrayBuffer; level: number };
        publishAudioLevel(level);
        sendAudio(pcm);
      };

      // Pull the node through a muted gain so process() runs without feedback.
      const mute = audioCtx.createGain();
      mute.gain.value = 0;
      muteRef.current = mute;

      // The WebSocket is ordered, but only if Start is put on it before this
      // worklet can emit its first binary PCM frame. Browser-dev capture used
      // to connect the graph first and send Start only after this function
      // returned, so the beginning of a meeting could arrive while the
      // sidecar still had no session. Native helpers have their own handshake;
      // this callback gives the browser path the same command-before-audio
      // publication point without opening a ghost session before mic access.
      if (beforeStreaming && !beforeStreaming()) {
        stopRecording();
        return false;
      }
      source.connect(node);
      node.connect(mute);
      mute.connect(audioCtx.destination);

      setRecording(true);
      return true;
    } catch (err) {
      if (!isCurrent()) return false;
      console.error("Failed to start recording:", err);
      setMicError(micErrorMessage(err));
      // Tear down any half-built graph so a later retry starts clean.
      stopRecording();
      return false;
    }
}
