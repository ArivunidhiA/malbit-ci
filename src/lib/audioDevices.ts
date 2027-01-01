// Helpers for selecting a system-audio capture device in Meeting mode.
//
// getDisplayMedia audio does NOT work inside the Tauri macOS WebKit webview, so
// the reliable path is a virtual audio input device (BlackHole) selected via
// getUserMedia({ audio: { deviceId } }). These helpers degrade gracefully when
// the media APIs are unavailable (e.g. non-browser test env).

import { isTauri } from "./tauriWindow";

export interface AudioInput {
  deviceId: string;
  label: string;
}

function mediaDevices(): MediaDevices | null {
  if (typeof navigator === "undefined") return null;
  return navigator.mediaDevices ?? null;
}

// Browsers hide device labels until a getUserMedia permission grant. Never use
// that workaround in the packaged app: opening Settings while native capture
// is active must not create a second CoreAudio client and reconfigure the
// device underneath AVAudioEngine. Native Settings can still enumerate inputs;
// an unavailable label is safer than interrupting a meeting.
export async function unlockDeviceLabels(): Promise<void> {
  if (isTauri()) return;
  const md = mediaDevices();
  if (!md?.getUserMedia) return;
  try {
    const stream = await md.getUserMedia({ audio: true });
    stream.getTracks().forEach((t) => t.stop());
  } catch {
    /* permission denied or no device — labels just stay generic */
  }
}

export async function listAudioInputs(): Promise<AudioInput[]> {
  const md = mediaDevices();
  if (!md?.enumerateDevices) return [];
  try {
    const devices = await md.enumerateDevices();
    return devices
      .filter((d) => d.kind === "audioinput")
      .map((d) => ({ deviceId: d.deviceId, label: d.label }));
  } catch {
    return [];
  }
}

export function findBlackHoleDeviceId(devices: AudioInput[]): string | undefined {
  return devices.find((d) => /blackhole/i.test(d.label))?.deviceId;
}

// Quick, non-blocking attempt to capture system audio via getDisplayMedia.
// Returns true only if the returned stream actually carries an audio track
// (the expected WebKit outcome is none). Always stops whatever it acquired.
async function tryDisplayAudio(): Promise<boolean> {
  const md = mediaDevices() as
    | (MediaDevices & { getDisplayMedia?: (c: unknown) => Promise<MediaStream> })
    | null;
  if (!md?.getDisplayMedia) return false;
  try {
    const stream = await md.getDisplayMedia({ audio: true, video: true });
    const hasAudio = stream.getAudioTracks().length > 0;
    stream.getTracks().forEach((t) => t.stop());
    return hasAudio;
  } catch {
    return false;
  }
}

// Resolve the device id to record from in Meeting mode. Tries the built-in
// display-capture path first; if that yields no audio (WebKit), falls back to
// the user's chosen device, or an auto-detected BlackHole input.
export async function resolveMeetingDeviceId(
  preferred: string
): Promise<string | undefined> {
  // The display-capture attempt is only a probe; even if it "works" we still
  // record through getUserMedia for a uniform 16 kHz PCM pipeline, so a chosen
  // device wins when present.
  if (preferred) {
    await tryDisplayAudio();
    return preferred;
  }
  await tryDisplayAudio();
  const blackhole = findBlackHoleDeviceId(await listAudioInputs());
  return blackhole;
}
