import Foundation
import Darwin

let captureProtocolV3HeaderBytes = 80
let captureProtocolV3OutputSampleRate: UInt32 = 16_000
// Distinct from clean EOS: owned cancellation before any producer authority.
let captureProtocolV3ExitCancelledBeforeStart: Int32 = 24

// Native-helper readiness is a separate, stdout-only compatibility protocol
// between the Swift helper and the Rust supervisor.  Keep the capability name
// explicit: merely completing the WebSocket hello is not enough to start a
// meeting unless this binary also implements the append-before-send durable
// spool contract.  Old helpers emitted only source/session and therefore fail
// the supervisor's exact marker check instead of silently running without the
// recovery authority.
let captureHelperReadyCapability = CommandLine.arguments.contains("--owned-stop-pipe")
    ? "capture_v3_durable_spool_owned_stop_v1" : "capture_v3_durable_spool_v1"

/// Finite parent-owned control protocol. No PID lookup or signal authority.
/// Only one exact line is accepted; partial/oversized/foreign content cannot
/// turn into a clean capture termination.
final class CaptureOwnedStopInput {
    private var source: DispatchSourceRead?
    private var frame = [UInt8]()

    func install(onStop: @escaping () -> Void) throws {
        var info = stat()
        guard fstat(STDIN_FILENO, &info) == 0,
            (info.st_mode & S_IFMT) == S_IFIFO else {
            throw CaptureProtocolV3Error.invalid("owned stop stdin is not a pipe")
        }
        let flags = fcntl(STDIN_FILENO, F_GETFL)
        guard flags >= 0, fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK) == 0 else {
            throw CaptureProtocolV3Error.invalid("owned stop pipe is not nonblocking")
        }
        let reader = DispatchSource.makeReadSource(fileDescriptor: STDIN_FILENO, queue: .main)
        reader.setEventHandler { [self] in
            var buffer = [UInt8](repeating: 0, count: 6)
            let count = read(STDIN_FILENO, &buffer, buffer.count)
            if count < 0 && (errno == EAGAIN || errno == EINTR) { return }
            guard count > 0 else { exit(captureProtocolV3ExitSpoolFailed) }
            frame.append(contentsOf: buffer.prefix(count))
            let expected = Array("stop\n".utf8)
            guard frame.count <= expected.count,
                Array(expected.prefix(frame.count)) == frame else {
                exit(captureProtocolV3ExitSpoolFailed)
            }
            if frame == expected {
                reader.cancel()
                onStop()
            }
        }
        source = reader
        reader.resume()
    }
}

func captureHelperReadyMarker(
    source: String, sessionID: String, streamEpoch: UInt64
) -> String {
    "MALBIT_READY \(source) \(sessionID) \(streamEpoch) \(captureHelperReadyCapability)"
}

enum CaptureProtocolV3Error: Error, CustomStringConvertible {
    case invalid(String)

    var description: String {
        switch self {
        case .invalid(let reason): return reason
        }
    }
}

struct CaptureProtocolV3Envelope: Equatable {
    let source: String
    let sessionID: String
    let streamEpoch: UInt64
    let sequence: UInt64
    let captureTime100ns: UInt64
    let devicePosition: UInt64
    let startSample: UInt64
    let nativeSampleRate: UInt32
    let outputSampleRate: UInt32
    let frameCount: UInt32
    let flags: UInt32
    let pcm: Data
}

private let captureProtocolV3Magic = Data([0x4d, 0x42, 0x54, 0x33])
private let captureProtocolV3SourceIDs = ["mic": UInt8(1), "system": UInt8(2)]

// Declared wire limits, mirrored EXACTLY from sidecar/audio_protocol.py
// (KNOWN_FLAGS / MAX_FRAME_COUNT / MIN_NATIVE_SAMPLE_RATE /
// MAX_NATIVE_SAMPLE_RATE) and implementation/protocol/capture-protocol-v3.json
// (`binary_frame.known_flag_mask` = 15, `maximum_frame_count` = 16000,
// `native_sample_rate_minimum/maximum`).  The fixture's `version_policy`
// requires an unknown version/source/flag to be REJECTED; before 2026-08-02
// this Swift codec enforced only the version/source/output-rate half of that
// policy, so it would happily produce and accept frames the sidecar's
// authoritative parser rejects at runtime (`proto3 frame contains unknown
// flags` / `proto3 frame exceeds one second` / `proto3 native sample rate is
// outside declared limits`).  Enforcing the same limits on both sides turns
// that class of drift into a build/test failure instead of a mid-meeting
// dropped frame.
let captureProtocolV3FlagSilent: UInt32 = 1 << 0
let captureProtocolV3FlagTimestampError: UInt32 = 1 << 2
let captureProtocolV3FlagDeviceChanged: UInt32 = 1 << 3
let captureProtocolV3KnownFlags: UInt32 =
    captureProtocolV3FlagSilent | captureProtocolV3FlagDiscontinuity
    | captureProtocolV3FlagTimestampError | captureProtocolV3FlagDeviceChanged
let captureProtocolV3MaxFrameCount: UInt32 = 16_000  // one second at 16 kHz
let captureProtocolV3MinNativeSampleRate: UInt32 = 8_000
let captureProtocolV3MaxNativeSampleRate: UInt32 = 384_000

private func validateCaptureProtocolV3Limits(
    frameCount: UInt32, nativeSampleRate: UInt32, flags: UInt32
) throws {
    guard frameCount <= captureProtocolV3MaxFrameCount else {
        throw CaptureProtocolV3Error.invalid("capture frame exceeds one second")
    }
    guard
        captureProtocolV3MinNativeSampleRate...captureProtocolV3MaxNativeSampleRate
            ~= nativeSampleRate
    else {
        throw CaptureProtocolV3Error.invalid(
            "native sample rate is outside declared limits")
    }
    guard flags & ~captureProtocolV3KnownFlags == 0 else {
        throw CaptureProtocolV3Error.invalid("capture frame contains unknown flags")
    }
}

private func captureHexData(_ hex: String) throws -> Data {
    guard hex.count.isMultiple(of: 2) else {
        throw CaptureProtocolV3Error.invalid("hex value has an odd length")
    }
    var output = Data()
    output.reserveCapacity(hex.count / 2)
    var index = hex.startIndex
    while index < hex.endIndex {
        let next = hex.index(index, offsetBy: 2)
        guard let byte = UInt8(hex[index..<next], radix: 16) else {
            throw CaptureProtocolV3Error.invalid("hex value contains a non-hexadecimal byte")
        }
        output.append(byte)
        index = next
    }
    return output
}

func captureProtocolV3Hex(_ data: Data) -> String {
    data.map { String(format: "%02x", $0) }.joined()
}

private func captureUUIDBytes(_ value: String) throws -> Data {
    let compact = value.replacingOccurrences(of: "-", with: "")
    let bytes = try captureHexData(compact)
    guard bytes.count == 16, UUID(uuidString: value) != nil else {
        throw CaptureProtocolV3Error.invalid("session ID must be an RFC 4122 UUID")
    }
    return bytes
}

private func captureUUIDString(_ bytes: Data) throws -> String {
    guard bytes.count == 16 else {
        throw CaptureProtocolV3Error.invalid("session UUID must contain 16 bytes")
    }
    let compact = captureProtocolV3Hex(bytes)
    return [
        String(compact.prefix(8)),
        String(compact.dropFirst(8).prefix(4)),
        String(compact.dropFirst(12).prefix(4)),
        String(compact.dropFirst(16).prefix(4)),
        String(compact.dropFirst(20)),
    ].joined(separator: "-")
}

private func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
    var littleEndian = value.littleEndian
    withUnsafeBytes(of: &littleEndian) { data.append(contentsOf: $0) }
}

private func readLittleEndian<T: FixedWidthInteger>(
    _ type: T.Type,
    from data: Data,
    at offset: Int
) throws -> T {
    let width = MemoryLayout<T>.size
    guard offset >= 0, offset + width <= data.count else {
        throw CaptureProtocolV3Error.invalid("capture frame ended inside an integer field")
    }
    return data[offset..<(offset + width)].enumerated().reduce(T.zero) { value, element in
        value | (T(element.element) << T(element.offset * 8))
    }
}

func packCaptureProtocolV3(_ envelope: CaptureProtocolV3Envelope) throws -> Data {
    guard let sourceID = captureProtocolV3SourceIDs[envelope.source] else {
        throw CaptureProtocolV3Error.invalid("unsupported capture source \(envelope.source)")
    }
    guard envelope.pcm.count.isMultiple(of: 2) else {
        throw CaptureProtocolV3Error.invalid("s16le PCM payload has an odd byte count")
    }
    guard envelope.frameCount == UInt32(envelope.pcm.count / 2) else {
        throw CaptureProtocolV3Error.invalid("frame count does not match PCM payload")
    }
    guard envelope.outputSampleRate == captureProtocolV3OutputSampleRate else {
        throw CaptureProtocolV3Error.invalid("output sample rate must be 16 kHz")
    }
    try validateCaptureProtocolV3Limits(
        frameCount: envelope.frameCount,
        nativeSampleRate: envelope.nativeSampleRate,
        flags: envelope.flags)

    var frame = Data()
    frame.reserveCapacity(captureProtocolV3HeaderBytes + envelope.pcm.count)
    frame.append(captureProtocolV3Magic)
    frame.append(3)
    frame.append(sourceID)
    appendLittleEndian(UInt16(captureProtocolV3HeaderBytes), to: &frame)
    frame.append(try captureUUIDBytes(envelope.sessionID))
    for value in [
        envelope.streamEpoch,
        envelope.sequence,
        envelope.captureTime100ns,
        envelope.devicePosition,
        envelope.startSample,
    ] {
        appendLittleEndian(value, to: &frame)
    }
    for value in [
        envelope.nativeSampleRate,
        envelope.outputSampleRate,
        envelope.frameCount,
        envelope.flags,
    ] {
        appendLittleEndian(value, to: &frame)
    }
    frame.append(envelope.pcm)
    return frame
}

// MARK: - Capture session identity + hello/EOS message building
//
// Shared by mic_capture.swift and system_audio_capture.swift so both macOS
// helpers speak the exact same protocol-v3 hello/capture_started/audio_eos
// wire messages validated by sidecar/audio_protocol.py
// (validate_capture_hello / CaptureProtocolV3StateMachine) — mirroring
// native/windows-runtime/src/bin/audio_capture.rs's already-working
// implementation of the same contract.

// This literal is the wire-protocol's fixed clock-domain name (see
// implementation/protocol/capture-protocol-v3.json and docs/CONTRACTS.md) —
// despite the name, it is not Windows-specific: every protocol-v3 hello,
// macOS included, must send exactly this string, and the sidecar rejects
// any other value.
let captureProtocolV3ClockDomain = "wasapi-qpc-100ns"
let captureProtocolV3FlagDiscontinuity: UInt32 = 1 << 1

/// Protocol-v3 capture timestamp on Darwin, in 100 ns ticks.
///
/// `DispatchTime.uptimeNanoseconds` is backed by an uptime clock that pauses
/// while the Mac sleeps.  That made a laptop sleep disappear from the capture
/// timeline: the first frame after wake looked adjacent to the last frame
/// before sleep.  `CLOCK_MONOTONIC` on Darwin is continuous across system
/// sleep, so the existing `AudioTimeline` discontinuity logic can see and
/// ledger the real wall-clock hole.  Keep watchdogs on their uptime clocks;
/// this function is specifically the cross-helper wire timestamp.
func captureContinuousTime100ns() -> UInt64 {
    let nanoseconds = clock_gettime_nsec_np(CLOCK_MONOTONIC)
    precondition(nanoseconds != 0, "continuous capture clock is unavailable")
    return nanoseconds / 100
}

/// Project an exact Core Audio host timestamp into the existing continuous
/// protocol clock. Capture is sealed before sleep, so the epoch offset stays
/// fixed throughout an active producer's lifetime.
func captureHostTicksToNs(_ ticks: UInt64) -> UInt64 {
    var timebase = mach_timebase_info_data_t()
    mach_timebase_info(&timebase)
    return ticks / UInt64(timebase.denom) * UInt64(timebase.numer)
        + ticks % UInt64(timebase.denom) * UInt64(timebase.numer) / UInt64(timebase.denom)
}
func captureHostTime100ns(_ hostNs: UInt64) -> UInt64 {
    let absoluteNs = captureHostTicksToNs(mach_absolute_time())
    let continuousNs = clock_gettime_nsec_np(CLOCK_MONOTONIC)
    if continuousNs >= absoluteNs { return (hostNs + continuousNs - absoluteNs) / 100 }
    return hostNs / 100
}

/// Meaning of a sidecar `audio_frame_ack`.
///
/// A canonical acknowledgement says the frame reached canonical PCM.  The
/// two drop dispositions are still useful transport acknowledgements (the
/// helper must not die merely because the live session/epoch moved on), but
/// they are deliberately non-canonical and therefore force an unclean ledger
/// that helper-spool reconciliation must repair.
enum CaptureFrameAckDisposition: String {
    case canonical
    case staleSessionDrop = "stale_session_drop"
    case staleEpochDrop = "stale_epoch_drop"

    var isCanonical: Bool { self == .canonical }
}

/// Park a capture helper's main thread so it services BOTH the main dispatch
/// queue AND the main CFRunLoop.
///
/// Until 2026-08-14 both helpers ended `main()` with `dispatchMain()`, which
/// services only the main dispatch queue. `NSWorkspace.willSleepNotification`
/// reaches a process over a mach-port run-loop source, so under `dispatchMain`
/// the sleep observer both helpers register was registered and then never
/// invoked (verification finding M-32). Measured, not assumed: under
/// `dispatchMain()` a `Timer` scheduled on `RunLoop.main` never fires, and
/// under this function it does — which is the discriminating assertion in
/// `audiocap/capture_ws_client_test.swift`.
///
/// `RunLoop.main.run(mode:before:)` is used rather than a bare `RunLoop.main
/// .run()` so `shouldStop` stays reachable for the test, and the `!ran` branch
/// makes a source-less run loop sleep instead of spinning a core — a helper
/// must never trade a missed notification for a busy main thread. In practice
/// that branch is unreachable on the main thread: libdispatch's main-queue port
/// keeps the default mode non-empty, so the SIGTERM `DispatchSource` both
/// helpers install on `.main` is still serviced here exactly as it was under
/// `dispatchMain()` (measured; asserted by the same test).
func captureServiceMainThread(
    sliceSeconds: TimeInterval = 30,
    until shouldStop: () -> Bool = { false }
) {
    while !shouldStop() {
        let ran = RunLoop.main.run(
            mode: .default, before: Date(timeIntervalSinceNow: sliceSeconds))
        if !ran {
            Thread.sleep(forTimeInterval: min(sliceSeconds, 0.05))
        }
    }
}

/// Idempotence gate shared by SIGTERM and the macOS sleep notification.
/// Both arrive on the helper's main queue in normal operation, but the lock
/// also makes a near-simultaneous signal/notification race explicit.
final class CaptureShutdownGate {
    private let lock = NSLock()
    private var began = false

    func begin() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !began else { return false }
        began = true
        return true
    }
}

/// Lock-protected WebSocket liveness shared by delegate, writer, callback,
/// and shutdown queues. A plain Swift `Bool` read/written across those queues
/// is a data race even when the value is "only" a fail-closed guard.
final class CaptureConnectionOpenState {
    private let lock = NSLock()
    private var value = false

    var isOpen: Bool {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func setOpen(_ newValue: Bool) {
        lock.lock()
        value = newValue
        lock.unlock()
    }
}

// Fatal exit codes for the three failures the SHARED protocol defines, as
// opposed to each helper's own device/stream failures (no-input-device,
// no-display, stream-stopped, ...), which are legitimately helper-local and
// may keep differing.
//
// `fail()` prints "MALBIT_ERR <code> <reason>" as one machine-parsable line
// for the Rust supervisor (U8/U9), so the NUMBER is part of that contract,
// not decoration: one protocol condition must carry one code whichever helper
// died. Until 2026-08-02 it did not — mic used 17/18/19 where system used
// 16/17/18, so `MALBIT_ERR 18` meant "capture-hello-not-acknowledged" from
// mic and "capture-not-authorized" from system. Nothing decoded the number
// yet (the reason string disambiguated), which is exactly why it was worth
// fixing before something did.
//
// Defined here because both binaries compile the same protocol and WebSocket
// client sources; these are shared protocol facts and must not diverge.
let captureProtocolV3ExitInvalidSessionArgs: Int32 = 16
let captureProtocolV3ExitHelloNotAcknowledged: Int32 = 17
let captureProtocolV3ExitNotAuthorized: Int32 = 18
let captureProtocolV3ExitTransportFailed: Int32 = 19
let captureProtocolV3ExitRejected: Int32 = 20
let captureProtocolV3ExitStartedNotAcknowledged: Int32 = 21
// The helper could not preserve converted PCM in its append-before-send
// authority. Continuing would make the HUD claim recording while samples are
// unrecoverably missing, so every create/write/sync/seal/admission failure is
// terminal under one shared code in both macOS helpers.
let captureProtocolV3ExitSpoolFailed: Int32 = 22

// Helper-local spooling is serialized because append + checkpoint fsync must
// complete before a frame is eligible for network transport. A transient
// filesystem stall therefore consumes one callback-facing slot per 40 ms
// handoff. The former 50-slot window was exactly 2.0 seconds and turned an
// ordinary multi-second fsync stall into a fatal capture restart. 512 slots
// cover 20.48 seconds while bounding unspooled PCM to 655,360 bytes/channel.
// The gate stays nonblocking: exhausting this explicit bound is terminal,
// because silently shedding pre-spool audio would violate canonical authority.
let captureSpoolAdmissionSlotCount = 512

final class CaptureSpoolAdmissionGate {
    let slotCount: Int
    private let semaphore: DispatchSemaphore

    init(slotCount: Int = captureSpoolAdmissionSlotCount) {
        precondition(slotCount > 0)
        self.slotCount = slotCount
        self.semaphore = DispatchSemaphore(value: slotCount)
    }

    func tryAcquire() -> Bool {
        semaphore.wait(timeout: .now()) == .success
    }

    func release() {
        semaphore.signal()
    }
}

/// A data-flow clock, independent of audio energy. Silence advances it; only
/// missing progress stalls it. Helpers keep separate callback and emitted-PCM
/// instances so a live OS callback cannot hide a wedged converter/queue.
final class CaptureProgressClock {
    private let lock = NSLock()
    private var lastProgressUptimeNs: UInt64

    init(startedAt uptimeNs: UInt64) {
        lastProgressUptimeNs = uptimeNs
    }

    func noteProgress(at uptimeNs: UInt64) {
        lock.lock()
        lastProgressUptimeNs = uptimeNs
        lock.unlock()
    }

    func isStalled(at uptimeNs: UInt64, timeoutNs: UInt64) -> Bool {
        lock.lock()
        let last = lastProgressUptimeNs
        lock.unlock()
        return uptimeNs >= last && uptimeNs - last >= timeoutNs
    }
}

struct CaptureSessionArgs: Equatable {
    let sessionID: String
    let streamEpoch: UInt64
}

enum CaptureSessionArgsError: Error, CustomStringConvertible {
    case invalidSessionID(String)
    case invalidStreamEpoch(String)

    var description: String {
        switch self {
        case .invalidSessionID(let value): return "invalid --session-id '\(value)'"
        case .invalidStreamEpoch(let value): return "invalid --stream-epoch '\(value)'"
        }
    }
}

/// Parse the shared `--session-id`/`--stream-epoch` capture launch contract
/// (mirrors `native/windows-runtime/src/lib.rs::parse_capture_args`). A
/// missing session ID is tolerated (a fresh one is minted) so a manual/dev
/// invocation without the Tauri supervisor can still exercise the helper;
/// a PRESENT but malformed value always fails closed, since a wrong-shaped
/// session id would only be silently rejected later by the sidecar's hello
/// validation with a much less actionable error.
func parseCaptureSessionArgs(sessionID: String?, streamEpoch: String?) throws -> CaptureSessionArgs {
    let resolvedSessionID: String
    if let sessionID = sessionID {
        guard UUID(uuidString: sessionID) != nil else {
            throw CaptureSessionArgsError.invalidSessionID(sessionID)
        }
        resolvedSessionID = sessionID
    } else {
        resolvedSessionID = UUID().uuidString
    }
    var epoch: UInt64 = 0
    if let streamEpoch = streamEpoch {
        guard let parsed = UInt64(streamEpoch) else {
            throw CaptureSessionArgsError.invalidStreamEpoch(streamEpoch)
        }
        epoch = parsed
    }
    return CaptureSessionArgs(sessionID: resolvedSessionID, streamEpoch: epoch)
}

/// Initial protocol flags for a fresh capture-helper process. Mirrors
/// `native/windows-runtime/src/lib.rs::initial_capture_flags`: epoch zero is
/// the session's first helper; every later epoch is a supervisor-authorized
/// restart and therefore an unknowable gap from the previous process, so its
/// first authoritative frame must declare discontinuity even when the OS
/// capture API itself reports nothing unusual.
func initialCaptureFlags(streamEpoch: UInt64) -> UInt32 {
    streamEpoch == 0 ? 0 : captureProtocolV3FlagDiscontinuity
}

struct CaptureCapabilities {
    let backend: String
    let deviceID: String
    let loopback: Bool
}

private func captureJSONString(_ payload: [String: Any]) -> String {
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
          let text = String(data: data, encoding: .utf8) else {
        // Every payload built by this file is a fixed shape of JSON-safe
        // scalars; a serialization failure here would be a programming
        // error, not a runtime condition to recover from.
        fatalError("capture protocol-v3 message failed to serialize as JSON")
    }
    return text
}

func captureHelloV3(
    source: String, sessionID: String, streamEpoch: UInt64, capabilities: CaptureCapabilities
) -> String {
    captureJSONString([
        "type": "hello",
        "source": source,
        "proto": 3,
        "clock": captureProtocolV3ClockDomain,
        "pcm": "s16le",
        "sample_rate": Int(captureProtocolV3OutputSampleRate),
        "channels": 1,
        "session_id": sessionID,
        "stream_epoch": NSNumber(value: streamEpoch),
        "capabilities": [
            "backend": capabilities.backend,
            "device_id": capabilities.deviceID,
            "loopback": capabilities.loopback,
            "discontinuity_reporting": true,
            "timestamp_domain": captureProtocolV3ClockDomain,
        ],
    ])
}

func captureStartedV3(source: String, sessionID: String, streamEpoch: UInt64) -> String {
    captureJSONString([
        "type": "capture_started",
        "session_id": sessionID,
        "source": source,
        "stream_epoch": NSNumber(value: streamEpoch),
    ])
}

func audioEOSV3(
    source: String, sessionID: String, streamEpoch: UInt64, sequence: UInt64,
    finalSampleCount: UInt64, droppedChunks: UInt64, eosNonce: String? = nil
) -> String {
    var object: [String: Any] = [
        "type": "audio_eos",
        "session_id": sessionID,
        "source": source,
        "stream_epoch": NSNumber(value: streamEpoch),
        "sequence": NSNumber(value: sequence),
        "final_sample_count": NSNumber(value: finalSampleCount),
        "dropped_chunks": NSNumber(value: droppedChunks),
    ]
    if let nonce = eosNonce { object["eos_nonce"] = nonce }
    return captureJSONString(object)
}

/// Per-connection `stream_epoch`/`sequence`/`start_sample` bookkeeping,
/// mirrored from the Windows helper's `sequence`/`output_sample` locals in
/// `native/windows-runtime/src/bin/audio_capture.rs::run()`. One instance is
/// owned per WebSocket connection (one per `WSClient`), never shared.
final class CaptureSequenceTracker {
    let sessionID: String
    let streamEpoch: UInt64
    private(set) var sequence: UInt64 = 0
    private(set) var outputSample: UInt64 = 0
    /// End sample of the last envelope actually BUILT for transmission. It
    /// diverges from `outputSample` only when an explicit `startSample` is
    /// supplied (see `CaptureSendQueue`, where the capture cursor runs ahead
    /// of the transmitted stream because a bounded transport dropped a chunk).
    private(set) var emittedSampleEnd: UInt64 = 0
    private var pendingFlags: UInt32

    init(sessionID: String, streamEpoch: UInt64) {
        self.sessionID = sessionID
        self.streamEpoch = streamEpoch
        self.pendingFlags = initialCaptureFlags(streamEpoch: streamEpoch)
    }

    /// Force the NEXT built envelope to declare a discontinuity.
    ///
    /// Mirrors `native/windows-runtime/src/bin/audio_capture.rs`'s
    /// `if queue.push_latest(packet) { pending_flags |= FLAG_DISCONTINUITY }`:
    /// whenever audio is lost locally, the very next frame that does reach the
    /// sidecar must declare the gap, otherwise
    /// `audio_protocol.reconcile_frame_identity` rejects it outright
    /// ("capture protocol-v3 sequence/sample gap requires discontinuity") and
    /// the loss is recorded as an UNDECLARED fault (sealing the session
    /// `failed`) instead of a declared one.
    func markDiscontinuity() {
        pendingFlags |= captureProtocolV3FlagDiscontinuity
    }

    /// Give back the sequence/sample coordinates of an envelope that was built
    /// but could not be transmitted. The caller is responsible for recording
    /// the loss (`CaptureSendQueue` counts it and re-marks the discontinuity),
    /// so the sequence stays contiguous across everything actually sent.
    func rewindUnsentEnvelope(toSampleEnd sampleEnd: UInt64) {
        if sequence > 0 { sequence -= 1 }
        outputSample = sampleEnd
        emittedSampleEnd = sampleEnd
    }

    /// Builds the envelope for the NEXT frame and advances sequence/sample
    /// bookkeeping. `nativeSampleRate` is whatever the source format
    /// currently reports; `captureTime100ns` should be a monotonic 100ns-tick
    /// clock shared by every capture connection on this Mac (both helpers use
    /// `DispatchTime.now().uptimeNanoseconds / 100`, matching the comment on
    /// the old proto:2 header this replaces). Neither AVAudioEngine nor
    /// ScreenCaptureKit expose a hardware ring-buffer position analogous to
    /// WASAPI's `GetBuffer` device position, so `devicePosition` reuses the
    /// session-relative sample counter as a best-effort stand-in — it plays
    /// no role in continuity validation (only session/source/epoch/sequence
    /// do; see `implementation/protocol/capture-protocol-v3.json`).
    /// `startSample` defaults to this tracker's own contiguous cursor. A
    /// caller that owns the capture-order sample coordinate itself (see
    /// `CaptureSendQueue`) passes it explicitly so a locally dropped chunk
    /// leaves a REAL, observable session-relative gap rather than being
    /// silently compacted away.
    func nextEnvelope(
        source: String, pcm: Data, nativeSampleRate: UInt32, captureTime100ns: UInt64,
        startSample: UInt64? = nil, frameFlags: UInt32 = 0
    ) -> CaptureProtocolV3Envelope {
        let start = startSample ?? outputSample
        let envelope = CaptureProtocolV3Envelope(
            source: source, sessionID: sessionID, streamEpoch: streamEpoch,
            sequence: sequence, captureTime100ns: captureTime100ns,
            devicePosition: start, startSample: start,
            nativeSampleRate: nativeSampleRate, outputSampleRate: captureProtocolV3OutputSampleRate,
            frameCount: UInt32(pcm.count / 2), flags: pendingFlags | frameFlags, pcm: pcm
        )
        sequence += 1
        outputSample = start + UInt64(pcm.count / 2)
        emittedSampleEnd = outputSample
        pendingFlags = 0
        return envelope
    }

    /// The EOS message's `sequence` field must equal exactly this value: the
    /// sidecar's state machine requires `sequence == last_frame_sequence + 1`
    /// (or `0` if no frame was ever sent), which is precisely the next,
    /// not-yet-emitted counter value tracked above.
    var nextSequence: UInt64 { sequence }
    /// The EOS message's `final_sample_count` field must equal exactly this
    /// value: the end sample of the last frame actually EMITTED. The sidecar
    /// state machine compares it against `last_sample_end` of the last frame
    /// it received (audio_protocol.CaptureProtocolV3StateMachine.eos), so it
    /// must never include audio that was captured but never transmitted.
    var finalSampleCount: UInt64 { emittedSampleEnd }
}

// MARK: - CM.005 / M0.011 / E0aM.009: capture-helper span emitters
//
// The `capture_to_render` span (eval/harness/trace.py) asks whether ONE trace
// ID reaches a committed render.  Its first two stages can only be emitted
// here, in the process that owns the OS audio callback: `capture_callback`
// when a captured chunk is admitted, and `capture_frame_sent` when the frame
// that carries it is handed to the transport.
//
// The trace ID is DERIVED from the frame's own protocol-v3 identity
// (`session|source|stream_epoch|start_sample`, the four fields
// implementation/protocol/capture-protocol-v3.json declares authoritative),
// exactly like `capture_trace_id` in eval/harness/trace.py.  Deriving rather
// than minting means the sidecar and the validator can independently
// reproduce it, so a forged ID cannot be pasted onto a record.
//
// Cost when disabled — which is always, outside an eval run: the tracer is
// `nil`, so both call sites are one optional test.  Nothing is formatted,
// allocated, or written on the capture path.

/// Writes the capture helper's two span stages as trace records.
///
/// Created only for an explicit local evaluation output path.
final class CaptureSpanTracer {
    private let handle: FileHandle
    private let bootID: String
    private let processInstanceID: String
    private let sessionID: String
    private let source: String
    private let streamEpoch: UInt64
    private var sequence: UInt64 = 0

    init?(path: String, source: String, sessionID: String, streamEpoch: UInt64) {
        guard !path.isEmpty, UUID(uuidString: sessionID) != nil,
              source == "mic" || source == "system" else { return nil }
        let manager = FileManager.default
        let directory = (path as NSString).deletingLastPathComponent
        if !directory.isEmpty {
            try? manager.createDirectory(atPath: directory,
                                         withIntermediateDirectories: true)
        }
        if !manager.fileExists(atPath: path) {
            manager.createFile(atPath: path, contents: nil)
        }
        guard let handle = FileHandle(forWritingAtPath: path) else { return nil }
        handle.seekToEndOfFile()
        self.handle = handle
        self.bootID = CaptureSpanTracer.bootSessionUUID()
        self.processInstanceID = UUID().uuidString.lowercased()
        self.sessionID = sessionID
        self.source = source
        self.streamEpoch = streamEpoch
    }

    /// `kern.bootsessionuuid`, read the same way `eval/harness/trace.py` does.
    /// Names the missing measurement rather than inventing a stable identity.
    static func bootSessionUUID() -> String {
        var size = 0
        guard sysctlbyname("kern.bootsessionuuid", nil, &size, nil, 0) == 0,
              size > 0 else { return "unavailable:darwin" }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("kern.bootsessionuuid", &buffer, &size, nil, 0) == 0
        else { return "unavailable:darwin" }
        return String(cString: buffer)
    }

    /// The span's trace ID for one frame identity — the Swift twin of
    /// `eval.harness.trace.capture_trace_id`. Both sides must agree byte for
    /// byte or the sidecar's stages would land on a different span.
    static func traceID(
        sessionID: String, source: String, streamEpoch: UInt64, startSample: UInt64
    ) -> String {
        let payload = "\(sessionID.lowercased())|\(source)|\(streamEpoch)|\(startSample)"
        let digest = captureProtocolV3Hex(
            Data(captureSHA256(Array(payload.utf8))))
        return "cr1-" + String(digest.prefix(32))
    }

    func stage(_ stage: String, startSample: UInt64) {
        sequence += 1
        let traceID = CaptureSpanTracer.traceID(
            sessionID: sessionID, source: source,
            streamEpoch: streamEpoch, startSample: startSample)
        let record: [String: Any] = [
            "trace_schema_version": 1,
            "boot_id": bootID,
            "process_instance_id": processInstanceID,
            "process_sequence": NSNumber(value: sequence),
            "seq": NSNumber(value: sequence),
            "monotonic_ns": NSNumber(value: DispatchTime.now().uptimeNanoseconds),
            "records_lost_before": 0,
            "sampling": ["strategy": "all", "rate": 1],
            "event": "span_stage",
            "span": "capture_to_render",
            "span_schema_version": 1,
            "trace_id": traceID,
            "span_stage": stage,
            "process_role": "capture_helper",
            "capture_identity": [
                "session_id": sessionID,
                "source": source,
                "stream_epoch": NSNumber(value: streamEpoch),
                "start_sample": NSNumber(value: startSample),
            ],
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: record),
              var line = String(data: data, encoding: .utf8) else { return }
        line += "\n"
        if let bytes = line.data(using: .utf8) {
            handle.write(bytes)
        }
    }
}

/// Minimal SHA-256 (FIPS 180-4). Hand-rolled rather than pulled from CryptoKit
/// so the shared codec keeps compiling with only `-framework Foundation`, the
/// exact link line `capture_send_queue_test.swift` uses in build.sh.
func captureSHA256(_ message: [UInt8]) -> [UInt8] {
    let k: [UInt32] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]
    var h: [UInt32] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]
    var padded = message
    let bitLength = UInt64(message.count) * 8
    padded.append(0x80)
    while padded.count % 64 != 56 { padded.append(0) }
    for shift in stride(from: 56, through: 0, by: -8) {
        padded.append(UInt8(truncatingIfNeeded: bitLength >> UInt64(shift)))
    }
    var w = [UInt32](repeating: 0, count: 64)
    var offset = 0
    while offset < padded.count {
        for index in 0..<16 {
            let base = offset + index * 4
            w[index] = (UInt32(padded[base]) << 24) | (UInt32(padded[base + 1]) << 16)
                | (UInt32(padded[base + 2]) << 8) | UInt32(padded[base + 3])
        }
        for index in 16..<64 {
            let s0 = rotr(w[index - 15], 7) ^ rotr(w[index - 15], 18) ^ (w[index - 15] >> 3)
            let s1 = rotr(w[index - 2], 17) ^ rotr(w[index - 2], 19) ^ (w[index - 2] >> 10)
            w[index] = w[index - 16] &+ s0 &+ w[index - 7] &+ s1
        }
        var (a, b, c, d, e, f, g, hh) = (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7])
        for index in 0..<64 {
            let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
            let ch = (e & f) ^ (~e & g)
            let temp1 = hh &+ s1 &+ ch &+ k[index] &+ w[index]
            let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
            let maj = (a & b) ^ (a & c) ^ (b & c)
            let temp2 = s0 &+ maj
            hh = g; g = f; f = e; e = d &+ temp1
            d = c; c = b; b = a; a = temp1 &+ temp2
        }
        h[0] = h[0] &+ a; h[1] = h[1] &+ b; h[2] = h[2] &+ c; h[3] = h[3] &+ d
        h[4] = h[4] &+ e; h[5] = h[5] &+ f; h[6] = h[6] &+ g; h[7] = h[7] &+ hh
        offset += 64
    }
    var digest = [UInt8]()
    digest.reserveCapacity(32)
    for value in h {
        digest.append(UInt8(truncatingIfNeeded: value >> 24))
        digest.append(UInt8(truncatingIfNeeded: value >> 16))
        digest.append(UInt8(truncatingIfNeeded: value >> 8))
        digest.append(UInt8(truncatingIfNeeded: value))
    }
    return digest
}

private func rotr(_ value: UInt32, _ bits: UInt32) -> UInt32 {
    (value >> bits) | (value << (32 - bits))
}

/// Bounded, nonblocking, drop-oldest transport queue for ONE capture
/// connection — the macOS counterpart of `native/windows-runtime`'s
/// `BoundedQueue` + `push_latest` (`CM.002`/`CW.004`, `M1.005`, `M1.013`).
///
/// Why this type exists (2026-08-02): both macOS helpers previously bounded
/// their WebSocket writer by calling `exit(15)` the moment a slow socket
/// accumulated two seconds of audio, and by silently `return`ing on a pack
/// failure. Either outcome ENDED the recording — the helper died with no
/// `audio_eos`, so the whole remainder of a meeting was lost and the session
/// only sealed because of the orphan watchdog — and `audio_eos` hard-coded
/// `dropped_chunks: 0`, so a transport loss was invisible to the durability
/// layer. Windows never did this: it drops the oldest queued chunk, forces the
/// next transmitted frame to declare the discontinuity, and reports the exact
/// `dropped_chunks` at EOS. This type gives macOS the identical contract.
///
/// Concurrency: this type is deliberately plain (no locks, no dispatch) so it
/// is exhaustively unit-testable. Callers must confine it to one serial queue
/// (`WSClient.writerQueue` in both helpers).
///
/// Invariants, all asserted by `audiocap/capture_send_queue_test.swift`:
///  * `pendingAudioBytes <= maxPendingAudioBytes` after EVERY operation, for
///    any admission/consumption interleaving and any run length.
///  * admission never blocks and never fails — it sheds the oldest audio.
///  * transmitted `sequence` is contiguous from 0 (it is assigned at SEND
///    time, exactly like the Windows network thread), so loss shows up as a
///    `start_sample` gap plus an explicit discontinuity flag.
///  * every dropped chunk is counted and reported in `audio_eos`.
///  * the `audio_eos` `sequence`/`final_sample_count` always describe frames
///    actually transmitted, so the sidecar's strict EOS check accepts them.
final class CaptureSendQueue {
    enum Ready {
        case text(String)
        case binary(Data)
    }

    private enum Item {
        case control(String)
        case audio(pcm: Data, nativeSampleRate: UInt32, captureTime100ns: UInt64,
                   startSample: UInt64, frameFlags: UInt32)
        case eos
    }

    let source: String
    let sessionID: String
    let streamEpoch: UInt64
    let maxPendingAudioBytes: Int

    private let tracker: CaptureSequenceTracker
    private var items: [Item] = []
    private var head = 0
    private(set) var pendingAudioBytes = 0
    private(set) var droppedChunks: UInt64 = 0
    /// Frames that failed to pack (a programming/limit error, never expected
    /// in production) — counted as dropped chunks so they can never vanish.
    private(set) var packFailures: UInt64 = 0
    /// Nil until this queue hands THIS connection's EOS to its transport.
    private(set) var emittedEOSFinalCount: UInt64?
    private(set) var emittedEOSNonce: String?
    private var eosAdmitted = false
    private let requireEOSNonce: Bool
    /// Session-relative capture cursor: advances for EVERY captured sample,
    /// including samples that are later shed, which is precisely what makes
    /// the loss observable downstream.
    private(set) var captureCursor: UInt64 = 0
    /// CM.005 capture->render span emitter. `nil` in every normal run (and in
    /// every unit test), so the capture path costs one optional test.
    private let spanTracer: CaptureSpanTracer?

    init(
        source: String, sessionID: String, streamEpoch: UInt64,
        maxPendingAudioBytes: Int = 64_000,  // two seconds of 16 kHz mono s16le
        spanTracer: CaptureSpanTracer? = nil,
        requireEOSNonce: Bool = false
    ) {
        self.source = source
        self.sessionID = sessionID
        self.streamEpoch = streamEpoch
        self.maxPendingAudioBytes = maxPendingAudioBytes
        self.requireEOSNonce = requireEOSNonce
        self.tracker = CaptureSequenceTracker(sessionID: sessionID, streamEpoch: streamEpoch)
        self.spanTracer = spanTracer
    }

    var pendingItemCount: Int { items.count - head }
    var isEmpty: Bool { head == items.count }
    /// Number of frames handed to the transport so far (== the EOS `sequence`).
    var emittedSequence: UInt64 { tracker.nextSequence }
    /// End sample of the last frame handed to the transport (== the EOS
    /// `final_sample_count`).
    var emittedSampleEnd: UInt64 { tracker.finalSampleCount }

    /// Control frames (auth/hello/capture_started) are bounded by the protocol
    /// itself — a helper sends exactly three before audio — so they are never
    /// shed and never counted against the audio budget.
    func admit(control text: String) {
        compactIfNeeded()
        items.append(.control(text))
    }

    /// Insert the one ``capture_started`` barrier ahead of audio that the OS
    /// callback may already have delivered while ``engine.start()`` /
    /// ``startCapture()`` was returning.
    ///
    /// AVAudioEngine and ScreenCaptureKit are allowed to invoke their audio
    /// callbacks concurrently before their start call returns.  The helper
    /// cannot truthfully announce ``capture_started`` until that call has
    /// succeeded, so a few audio chunks can reach this queue first.  They must
    /// remain buffered behind the barrier: the sidecar deliberately rejects
    /// ``wait_ready -> audio``.  Existing pending control messages keep their
    /// order, while audio/EOS stay behind this newly admitted control frame.
    func admitCaptureStarted(control text: String) {
        compactIfNeeded()
        var index = head
        while index < items.count {
            switch items[index] {
            case .control:
                index += 1
            case .audio, .eos:
                items.insert(.control(text), at: index)
                return
            }
        }
        items.append(.control(text))
    }

    func canAdmitReplayFrame(byteCount: Int) -> Bool {
        !eosAdmitted && byteCount > 0 && byteCount <= maxPendingAudioBytes - pendingAudioBytes
    }

    /// Admit one captured 16 kHz mono s16le chunk. Never blocks; never grows
    /// the queue past `maxPendingAudioBytes`.
    func admit(pcm: Data, nativeSampleRate: UInt32, captureTime100ns: UInt64,
               frameFlags: UInt32 = 0) {
        let start = captureCursor
        captureCursor += UInt64(pcm.count / 2)
        // The OS audio callback really delivered this chunk. A chunk that is
        // shed below still gets this stage and never gets `capture_frame_sent`,
        // so lost audio leaves an OPEN span instead of vanishing.
        spanTracer?.stage("capture_callback", startSample: start)
        guard pcm.count <= maxPendingAudioBytes else {
            // A single chunk larger than the entire budget can never be
            // queued without violating the bound. Shed it explicitly.
            shed()
            return
        }
        while pendingAudioBytes + pcm.count > maxPendingAudioBytes {
            guard dropOldestQueuedAudio() else { break }
        }
        compactIfNeeded()
        items.append(.audio(pcm: pcm, nativeSampleRate: nativeSampleRate,
                            captureTime100ns: captureTime100ns, startSample: start,
                            frameFlags: frameFlags))
        pendingAudioBytes += pcm.count
    }

    func admitEOS() {
        guard !eosAdmitted else { return }
        eosAdmitted = true
        compactIfNeeded()
        items.append(.eos)
    }

    /// Pop the next message to transmit, assigning protocol identity at SEND
    /// time. Returns nil when nothing is queued.
    func next() -> Ready? {
        while head < items.count {
            let item = items[head]
            head += 1
            switch item {
            case .control(let text):
                return .text(text)
            case .eos:
                emittedEOSFinalCount = tracker.finalSampleCount
                emittedEOSNonce = requireEOSNonce ? UUID().uuidString.lowercased() : nil
                return .text(audioEOSV3(
                    source: source, sessionID: sessionID, streamEpoch: streamEpoch,
                    sequence: tracker.nextSequence,
                    finalSampleCount: tracker.finalSampleCount,
                    droppedChunks: droppedChunks, eosNonce: emittedEOSNonce))
            case .audio(let pcm, let nativeSampleRate, let captureTime100ns, let startSample, let frameFlags):
                pendingAudioBytes -= pcm.count
                let restoreSampleEnd = tracker.finalSampleCount
                let envelope = tracker.nextEnvelope(
                    source: source, pcm: pcm, nativeSampleRate: nativeSampleRate,
                    captureTime100ns: captureTime100ns, startSample: startSample,
                    frameFlags: frameFlags)
                guard let frame = try? packCaptureProtocolV3(envelope) else {
                    // Unreachable for a well-formed chunk, but it must never
                    // become a silent hole: give back the sequence/sample
                    // coordinates this envelope consumed and treat it exactly
                    // like a shed chunk (counted, and the next transmitted
                    // frame declares the gap).
                    packFailures += 1
                    tracker.rewindUnsentEnvelope(toSampleEnd: restoreSampleEnd)
                    shed()
                    continue
                }
                // This exact frame is now the transport's. `startSample` is the
                // same identity the sidecar will reconstruct from the wire.
                spanTracer?.stage("capture_frame_sent", startSample: startSample)
                return .binary(frame)
            }
        }
        compactIfNeeded()
        return nil
    }

    /// Drop everything still queued (helper shutdown after the EOS is acked).
    func reset() {
        items.removeAll(keepingCapacity: false)
        head = 0
        pendingAudioBytes = 0
        emittedEOSFinalCount = nil
        emittedEOSNonce = nil
        eosAdmitted = false
    }

    /// One authoritative chunk was lost locally. The capture cursor has
    /// already accounted for its samples, so the only bookkeeping left is to
    /// count it and force the next transmitted frame to declare the gap.
    private func shed() {
        droppedChunks += 1
        tracker.markDiscontinuity()
    }

    private func dropOldestQueuedAudio() -> Bool {
        var index = head
        while index < items.count {
            if case .audio(let pcm, _, _, _, _) = items[index] {
                items.remove(at: index)
                pendingAudioBytes -= pcm.count
                shed()
                return true
            }
            index += 1
        }
        return false
    }

    /// The consumed prefix is reclaimed lazily so an eight-hour run neither
    /// grows the backing array without bound nor pays O(n) per send.
    private func compactIfNeeded() {
        guard head > 0, head == items.count || head >= 64 else { return }
        items.removeFirst(head)
        head = 0
    }
}

func parseCaptureProtocolV3(_ incoming: Data) throws -> CaptureProtocolV3Envelope {
    // `Data` slices keep the ORIGINAL collection's indices, while every offset
    // below (and `readLittleEndian`) is written against a zero-based frame.
    // Re-base once so parsing a slice (e.g. one frame carved out of a larger
    // buffer) reads the same bytes as parsing a standalone frame instead of
    // silently reading from the wrong offsets.
    let frame = incoming.startIndex == 0 ? incoming : Data(incoming)
    guard frame.count >= captureProtocolV3HeaderBytes else {
        throw CaptureProtocolV3Error.invalid("capture frame is shorter than its header")
    }
    guard frame.prefix(4) == captureProtocolV3Magic else {
        throw CaptureProtocolV3Error.invalid("invalid capture protocol-v3 magic")
    }
    guard frame[4] == 3 else {
        throw CaptureProtocolV3Error.invalid("unsupported capture protocol version")
    }
    guard let source = captureProtocolV3SourceIDs.first(where: { $0.value == frame[5] })?.key else {
        throw CaptureProtocolV3Error.invalid("unsupported capture source ID")
    }
    let headerBytes = try readLittleEndian(UInt16.self, from: frame, at: 6)
    guard headerBytes == captureProtocolV3HeaderBytes else {
        throw CaptureProtocolV3Error.invalid("invalid capture protocol-v3 header length")
    }
    let frameCount = try readLittleEndian(UInt32.self, from: frame, at: 72)
    guard frame.count == Int(headerBytes) + Int(frameCount) * 2 else {
        throw CaptureProtocolV3Error.invalid("frame count does not match PCM payload")
    }
    let outputRate = try readLittleEndian(UInt32.self, from: frame, at: 68)
    guard outputRate == captureProtocolV3OutputSampleRate else {
        throw CaptureProtocolV3Error.invalid("output sample rate must be 16 kHz")
    }
    try validateCaptureProtocolV3Limits(
        frameCount: frameCount,
        nativeSampleRate: try readLittleEndian(UInt32.self, from: frame, at: 64),
        flags: try readLittleEndian(UInt32.self, from: frame, at: 76))
    return CaptureProtocolV3Envelope(
        source: source,
        sessionID: try captureUUIDString(frame[8..<24]),
        streamEpoch: try readLittleEndian(UInt64.self, from: frame, at: 24),
        sequence: try readLittleEndian(UInt64.self, from: frame, at: 32),
        captureTime100ns: try readLittleEndian(UInt64.self, from: frame, at: 40),
        devicePosition: try readLittleEndian(UInt64.self, from: frame, at: 48),
        startSample: try readLittleEndian(UInt64.self, from: frame, at: 56),
        nativeSampleRate: try readLittleEndian(UInt32.self, from: frame, at: 64),
        outputSampleRate: outputRate,
        frameCount: frameCount,
        flags: try readLittleEndian(UInt32.self, from: frame, at: 76),
        pcm: Data(frame[Int(headerBytes)...])
    )
}
