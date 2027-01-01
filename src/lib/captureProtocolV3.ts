export const CAPTURE_PROTOCOL_V3_HEADER_BYTES = 80;
export const CAPTURE_PROTOCOL_V3_VERSION = 3;
export const CAPTURE_PROTOCOL_V3_OUTPUT_RATE = 16_000;

// Mirrored EXACTLY from sidecar/audio_protocol.py (KNOWN_FLAGS /
// MAX_FRAME_COUNT / MIN_NATIVE_SAMPLE_RATE / MAX_NATIVE_SAMPLE_RATE) and
// implementation/protocol/capture-protocol-v3.json, whose `version_policy`
// requires an unknown flag to be REJECTED. Python and the Swift codec both
// enforce these; until 2026-08-02 this TypeScript codec did not, so it would
// happily emit and accept an unknown flag bit, a frame longer than one second,
// and native rates the sidecar rejects at runtime — a decoder that accepts
// more than the producer may emit is how a "compatible" change ships broken.
export const CAPTURE_PROTOCOL_V3_KNOWN_FLAGS = 0b1111;
export const CAPTURE_PROTOCOL_V3_MAX_FRAME_COUNT = 16_000;
export const CAPTURE_PROTOCOL_V3_MIN_NATIVE_RATE = 8_000;
export const CAPTURE_PROTOCOL_V3_MAX_NATIVE_RATE = 384_000;

function assertDeclaredLimits(
  flags: number,
  frameCount: number,
  nativeSampleRate: number,
): void {
  if (!Number.isInteger(flags) || flags < 0 || (flags & ~CAPTURE_PROTOCOL_V3_KNOWN_FLAGS) !== 0) {
    throw new Error(`capture protocol-v3 unknown flag bits in ${flags}`);
  }
  if (frameCount > CAPTURE_PROTOCOL_V3_MAX_FRAME_COUNT) {
    throw new Error(
      `capture protocol-v3 frame_count ${frameCount} exceeds ${CAPTURE_PROTOCOL_V3_MAX_FRAME_COUNT}`,
    );
  }
  if (
    nativeSampleRate < CAPTURE_PROTOCOL_V3_MIN_NATIVE_RATE ||
    nativeSampleRate > CAPTURE_PROTOCOL_V3_MAX_NATIVE_RATE
  ) {
    throw new Error(
      `capture protocol-v3 native sample rate ${nativeSampleRate} is out of range`,
    );
  }
}

const MAGIC = new Uint8Array([0x4d, 0x42, 0x54, 0x33]);
const SOURCE_IDS = { mic: 1, system: 2 } as const;

export type CaptureSource = keyof typeof SOURCE_IDS;

export interface CaptureProtocolV3Envelope {
  source: CaptureSource;
  sessionId: string;
  streamEpoch: bigint;
  sequence: bigint;
  captureTime100ns: bigint;
  devicePosition: bigint;
  startSample: bigint;
  nativeSampleRate: number;
  outputSampleRate: number;
  frameCount: number;
  flags: number;
  pcm: Uint8Array;
}

function sourceName(sourceId: number): CaptureSource {
  if (sourceId === SOURCE_IDS.mic) return "mic";
  if (sourceId === SOURCE_IDS.system) return "system";
  throw new Error(`unsupported capture source id ${sourceId}`);
}

function uuidBytes(uuid: string): Uint8Array {
  const compact = uuid.replace(/-/g, "");
  if (!/^[0-9a-fA-F]{32}$/.test(compact)) {
    throw new Error("sessionId must be an RFC 4122 UUID");
  }
  return hexToBytes(compact);
}

function uuidString(bytes: Uint8Array): string {
  const compact = bytesToHex(bytes);
  return [
    compact.slice(0, 8),
    compact.slice(8, 12),
    compact.slice(12, 16),
    compact.slice(16, 20),
    compact.slice(20),
  ].join("-");
}

export function hexToBytes(hex: string): Uint8Array {
  if (hex.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(hex)) {
    throw new Error("invalid hexadecimal capture frame");
  }
  return Uint8Array.from(
    { length: hex.length / 2 },
    (_, index) => Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16),
  );
}

export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function packCaptureProtocolV3(
  envelope: Omit<CaptureProtocolV3Envelope, "outputSampleRate" | "frameCount">,
): Uint8Array {
  if (envelope.pcm.byteLength % 2 !== 0) {
    throw new Error("s16le PCM payload has an odd byte count");
  }
  const frameCount = envelope.pcm.byteLength / 2;
  assertDeclaredLimits(envelope.flags, frameCount, envelope.nativeSampleRate);
  const bytes = new Uint8Array(CAPTURE_PROTOCOL_V3_HEADER_BYTES + envelope.pcm.byteLength);
  const view = new DataView(bytes.buffer);
  bytes.set(MAGIC, 0);
  view.setUint8(4, CAPTURE_PROTOCOL_V3_VERSION);
  view.setUint8(5, SOURCE_IDS[envelope.source]);
  view.setUint16(6, CAPTURE_PROTOCOL_V3_HEADER_BYTES, true);
  bytes.set(uuidBytes(envelope.sessionId), 8);
  view.setBigUint64(24, envelope.streamEpoch, true);
  view.setBigUint64(32, envelope.sequence, true);
  view.setBigUint64(40, envelope.captureTime100ns, true);
  view.setBigUint64(48, envelope.devicePosition, true);
  view.setBigUint64(56, envelope.startSample, true);
  view.setUint32(64, envelope.nativeSampleRate, true);
  view.setUint32(68, CAPTURE_PROTOCOL_V3_OUTPUT_RATE, true);
  view.setUint32(72, frameCount, true);
  view.setUint32(76, envelope.flags, true);
  bytes.set(envelope.pcm, CAPTURE_PROTOCOL_V3_HEADER_BYTES);
  return bytes;
}

export function parseCaptureProtocolV3(bytes: Uint8Array): CaptureProtocolV3Envelope {
  if (bytes.byteLength < CAPTURE_PROTOCOL_V3_HEADER_BYTES) {
    throw new Error("capture protocol-v3 frame is shorter than its header");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (!MAGIC.every((byte, index) => bytes[index] === byte)) {
    throw new Error("invalid capture protocol-v3 magic");
  }
  if (view.getUint8(4) !== CAPTURE_PROTOCOL_V3_VERSION) {
    throw new Error("unsupported capture protocol version");
  }
  const headerBytes = view.getUint16(6, true);
  if (headerBytes !== CAPTURE_PROTOCOL_V3_HEADER_BYTES) {
    throw new Error("invalid capture protocol-v3 header length");
  }
  const frameCount = view.getUint32(72, true);
  if (bytes.byteLength !== headerBytes + frameCount * 2) {
    throw new Error("capture protocol-v3 frame_count does not match PCM payload");
  }
  const outputSampleRate = view.getUint32(68, true);
  if (outputSampleRate !== CAPTURE_PROTOCOL_V3_OUTPUT_RATE) {
    throw new Error("capture protocol-v3 output sample rate must be 16 kHz");
  }
  assertDeclaredLimits(view.getUint32(76, true), frameCount, view.getUint32(64, true));
  return {
    source: sourceName(view.getUint8(5)),
    sessionId: uuidString(bytes.slice(8, 24)),
    streamEpoch: view.getBigUint64(24, true),
    sequence: view.getBigUint64(32, true),
    captureTime100ns: view.getBigUint64(40, true),
    devicePosition: view.getBigUint64(48, true),
    startSample: view.getBigUint64(56, true),
    nativeSampleRate: view.getUint32(64, true),
    outputSampleRate,
    frameCount,
    flags: view.getUint32(76, true),
    pcm: bytes.slice(headerBytes),
  };
}
