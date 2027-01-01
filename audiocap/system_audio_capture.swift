// Driverless macOS system-audio capture for Malbit.
//
// Captures system audio with Core Audio process taps on macOS 14.2+.
// The ScreenCaptureKit implementation below is retained only for older OSes. It resamples to 16 kHz mono Int16 and streams it to the
// existing sidecar over its WebSocket using capture-protocol-v3 (see
// capture_protocol_v3.swift and implementation/protocol/capture-protocol-v3.json):
// a versioned JSON hello carrying a session UUID/stream epoch/capabilities, an
// 80-byte binary frame header per chunk (session UUID, epoch, sequence,
// timestamps, flags), and a required audio_eos handshake on stop — the same
// contract native/windows-runtime/src/bin/audio_capture.rs already speaks.
//
// It is launched on demand by the Tauri shell ONLY when the user picks the
// "System audio (online meeting)" source, so the default in-room mic path is
// completely unaffected. The frontend still owns control (start/stop); this
// process only streams audio frames.
//
// Usage: MALBIT_SIDECAR_TOKEN=<token> system-audio-capture --port 8765 [--insecure]
//
// 100% local: the WebSocket target is hard-pinned to 127.0.0.1.

import Foundation
import AppKit
import AVFoundation
import CoreGraphics
import CoreMedia
import ScreenCaptureKit

// MARK: - args

func argValue(_ name: String) -> String? {
    let a = CommandLine.arguments
    if let i = a.firstIndex(of: name), i + 1 < a.count { return a[i + 1] }
    return nil
}
let port = argValue("--port") ?? "8765"
// 2026-07-26 (audit SEC-03): env var, not argv -- see mic_capture.swift.
// Bearer tokens are environment-only; command-line arguments are visible in
// process listings and are therefore not an accepted fallback.
let token = ProcessInfo.processInfo.environment["MALBIT_SIDECAR_TOKEN"] ?? ""
let insecure = CommandLine.arguments.contains("--insecure")

func log(_ s: String) { FileHandle.standardError.write(("[audiocap] " + s + "\n").data(using: .utf8)!) }

// U9 (meeting-upgrade-plan): every fatal exit prints one machine-parsable
// "MALBIT_ERR <code> <reason>" line so the Rust supervisor (U8) can capture it
// from stderr and the frontend can map it to an actionable message
// (src/lib/micError.ts) instead of a bare "failed to start" toast.
func fail(_ code: Int32, _ reason: String) -> Never {
    log("MALBIT_ERR \(code) \(reason)")
    exit(code)
}

// MARK: - WebSocket client
// Capture transport, durable spool admission and EOS sealing are shared with
// microphone capture in capture_ws_client.swift.

final class PCMFrameBatcher {
    static let handoffMilliseconds = 40
    static let handoffBytes = 16_000 * handoffMilliseconds / 1_000 * MemoryLayout<Int16>.size

    private var pending = Data()
    private(set) var callbackBlocks: UInt64 = 0
    private(set) var handoffFrames: UInt64 = 0

    func append(_ pcm: Data, emit: (Data) -> Void) {
        callbackBlocks += 1
        pending.append(pcm)
        while pending.count >= Self.handoffBytes {
            emit(Data(pending.prefix(Self.handoffBytes)))
            pending.removeFirst(Self.handoffBytes)
            handoffFrames += 1
        }
    }

    func flush(emit: (Data) -> Void) {
        if !pending.isEmpty {
            emit(pending)
            pending.removeAll(keepingCapacity: false)
            handoffFrames += 1
        }
    }

    var pendingMilliseconds: Double {
        Double(pending.count) * 1_000.0 / Double(16_000 * MemoryLayout<Int16>.size)
    }
}

// MARK: - audio capture (ScreenCaptureKit -> 16 kHz mono Int16)

final class LegacyCapturer: NSObject, SCStreamOutput, SCStreamDelegate {
    private let ws: WSClient
    private var stream: SCStream?
    private let lifecycleLock = NSLock()
    private var startupPending = false
    private var stopping = false
    private var stopCompletion: ((Bool) -> Void)?
    private var converter: AVAudioConverter?
    private var outFormat: AVAudioFormat!
    private let outQueue = DispatchQueue(label: "malbit.audiocap.audio")
    private let batcher = PCMFrameBatcher()
    // ScreenCaptureKit can remain nominally alive while silently ceasing to
    // deliver audio. Track both the OS callback and converted 16 kHz emission
    // so a live callback cannot mask a wedged converter/batcher.
    private var callbackProgress: CaptureProgressClock?
    private var emittedProgress: CaptureProgressClock?
    private var callbackWatchdog: DispatchSourceTimer?
    private static let callbackStallTimeoutNs: UInt64 = 5_000_000_000
    // Protocol-v3 frames carry the native sample rate per frame; stop()'s
    // final flush has no CMSampleBuffer in scope, so the last-seen rate from
    // the SCStreamOutput callback is kept here for that flush to reuse.
    private var lastNativeSampleRate: UInt32 = 16_000

    init(ws: WSClient) {
        self.ws = ws
        // 16 kHz mono Int16 interleaved — exactly what the sidecar expects.
        self.outFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)
        super.init()
    }

    func start() async {
        let mayStart = lifecycleLock.withLock {
            if stopping { return false }
            startupPending = true
            return true
        }
        guard mayStart else { return }
        // Item 98/31 (WP-C7), corrected by the item 8/98 red-team fix
        // (20 Aug 2026): this comment previously claimed macOS has "no
        // equivalent silent preflight for Screen Recording" on this
        // ScreenCaptureKit-based path. That was wrong -- screen_names.swift
        // (same target, same TCC service) has always called the public,
        // silent, no-prompt `CGPreflightScreenCaptureAccess()` successfully.
        // Exit code 14 ("system-audio-permission-preflight-denied") is still
        // reserved for WP-C6's future Core Audio tap path specifically
        // (kTCCServiceAudioCapture, a DIFFERENT TCC service than Screen
        // Recording's kTCCServiceScreenCapture) and is NOT emitted by this
        // file today.
        //
        // What changed here is narrower: the `catch` block below wraps THREE
        // calls (excludingDesktopWindows, addStreamOutput, startCapture())
        // behind one unconditional fail(4, "capture-start-failed") --
        // identical to the signature src-tauri/src/supervisor.rs's
        // is_permission_denial_capture_exit() now treats as an unconditional,
        // permanent, zero-retry permission denial. But not every failure in
        // that block IS a permission denial -- a display connecting/
        // disconnecting mid-startup or a WindowServer/replayd hiccup (both
        // realistic, especially with a meeting-room projector) can throw the
        // exact same way and would previously have self-healed inside the
        // ordinary 3-attempt crash-restart budget. The catch block now calls
        // `CGPreflightScreenCaptureAccess()` AFTER the failure to get a real,
        // current answer and only reports a permission denial when the
        // preflight confirms it; see the catch block for the distinct reason
        // string used otherwise. This deliberately does not move the
        // preflight BEFORE startCapture() to skip the attempt the way the
        // mic helper's preflight can -- that would change startup ordering
        // and is out of scope for this targeted fix.
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(
                false, onScreenWindowsOnly: false)
            let earlyStop: ((Bool) -> Void)? = lifecycleLock.withLock {
                guard stopping else { return nil }
                startupPending = false
                let completion = stopCompletion ?? { _ in }
                stopCompletion = nil
                return completion
            }
            if let completion = earlyStop {
                drainAndFlush(completion: completion)
                return
            }
            guard let display = content.displays.first else {
                fail(3, "no-display")
            }
            let filter = SCContentFilter(
                display: display, excludingApplications: [], exceptingWindows: [])
            let cfg = SCStreamConfiguration()
            cfg.capturesAudio = true
            cfg.sampleRate = 16000          // ask SCK for 16 kHz directly
            cfg.channelCount = 1            // mono
            cfg.excludesCurrentProcessAudio = true   // never capture our own output
            // Keep the (unused) video path tiny — audio is what we want.
            cfg.width = 2
            cfg.height = 2
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            let s = SCStream(filter: filter, configuration: cfg, delegate: self)
            try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: outQueue)
            try await s.startCapture()
            let pendingStop: ((Bool) -> Void)? = lifecycleLock.withLock {
                startupPending = false
                if stopping {
                    let completion = stopCompletion ?? { _ in }
                    stopCompletion = nil
                    return completion
                }
                // Begin the stall budget only after ScreenCaptureKit confirms the
                // capture started. Permission UI / OS startup may legitimately
                // keep startCapture() pending for more than five seconds; carrying
                // that pre-capture time into the watchdog would kill a newly-live
                // stream on its first timer tick.
                let startedAt = DispatchTime.now().uptimeNanoseconds
                callbackProgress = CaptureProgressClock(startedAt: startedAt)
                emittedProgress = CaptureProgressClock(startedAt: startedAt)
                self.stream = s
                // Only reachable after a genuinely successful startCapture(), and
                // (per main's startup ordering below) only after the sidecar
                // already authorized this session with capture_start — so this
                // is never speculative.
                ws.sendCaptureStarted()
                startCaptureWatchdog()
                log("system-audio capture started (16 kHz mono)")
                return nil
            }
            if let completion = pendingStop {
                stopStream(s, completion: completion)
                return
            }
        } catch {
            // Item 8/98 red-team fix (20 Aug 2026): disambiguate a real
            // permission denial from a transient SCK/WindowServer failure
            // using the same silent preflight screen_names.swift already
            // uses, instead of reporting every failure here as a denial.
            if CGPreflightScreenCaptureAccess() {
                // Permission IS granted, so whatever just threw was not a
                // permission problem. Use a reason string
                // is_permission_denial_capture_exit() does NOT match (it
                // only matches code 4 paired with the exact string
                // "capture-start-failed") so the supervisor falls through to
                // the normal 3-attempt crash-restart budget instead of
                // permanently dropping the channel.
                log("failed to start capture: \(error) — Screen Recording permission IS granted (confirmed via CGPreflightScreenCaptureAccess()), so this is a transient failure, not a permission denial")
                fail(4, "capture-start-failed-transient")
            } else {
                log("failed to start capture: \(error) — Screen Recording permission is NOT granted (confirmed via CGPreflightScreenCaptureAccess())")
                fail(4, "capture-start-failed")
            }
        }
    }

    // SCStreamOutput
    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .audio, sampleBuffer.isValid else { return }
        // Data-flow heartbeat, independent of energy: digital silence is still
        // proof that ScreenCaptureKit is delivering the session timeline.
        callbackProgress?.noteProgress(at: DispatchTime.now().uptimeNanoseconds)
        guard let fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc),
              let inFormat = AVAudioFormat(streamDescription: asbd) else { return }

        let frames = AVAudioFrameCount(CMSampleBufferGetNumSamples(sampleBuffer))
        if frames == 0 { return }
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: frames) else { return }
        inBuf.frameLength = frames
        let copyErr = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer, at: 0, frameCount: Int32(frames), into: inBuf.mutableAudioBufferList)
        if copyErr != noErr { return }

        // Build / reuse a converter from whatever SCK delivered -> 16k mono Int16.
        if converter == nil || converter?.inputFormat != inFormat {
            converter = AVAudioConverter(from: inFormat, to: outFormat)
            // U13 (meeting-upgrade-plan): default quality loses bandwidth on
            // non-integer downsample ratios (SCK is typically 48k -> our 16k).
            converter?.sampleRateConverterQuality = .max
            converter?.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering
        }
        guard let converter = converter else { return }

        let ratio = outFormat.sampleRate / inFormat.sampleRate
        let outCap = AVAudioFrameCount((Double(frames) * ratio).rounded(.up)) + 16
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCap) else { return }

        var supplied = false
        var convErr: NSError?
        converter.convert(to: outBuf, error: &convErr) { _, status in
            if supplied { status.pointee = .noDataNow; return nil }
            supplied = true
            status.pointee = .haveData
            return inBuf
        }
        if let convErr = convErr { log("convert err: \(convErr)"); return }
        guard outBuf.frameLength > 0,
              let ch = outBuf.int16ChannelData else { return }
        let n = Int(outBuf.frameLength)
        let data = Data(bytes: ch[0], count: n * MemoryLayout<Int16>.size)
        let nativeRate = UInt32(inFormat.sampleRate.rounded())
        lastNativeSampleRate = nativeRate
        batcher.append(data) { [weak self, ws] frame in
            self?.emittedProgress?.noteProgress(
                at: DispatchTime.now().uptimeNanoseconds)
            ws.sendCaptureFrame(pcm: frame, nativeSampleRate: nativeRate)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        log("stream stopped: \(error)")
        fail(5, "stream-stopped")
    }

    /// Exit codes 11/12 are deliberately NOT in the supervisor's environmental
    /// class (`is_environmental_capture_exit`, src-tauri/src/supervisor.rs), so
    /// each stall consumes one of `CAPTURE_MAX_RESTARTS` = 3 crash attempts.
    ///
    /// The consequence, which is worth stating plainly because it is harsher
    /// than "one supervised restart" (M-08 caveat, 2026-08-14): if whatever
    /// wedged ScreenCaptureKit PERSISTS — the strongest suspect is display
    /// sleep / screen lock, which can stop audio sample delivery while the
    /// stream stays nominally alive — then each fresh helper stalls again after
    /// five seconds, three restarts are spent in about twenty seconds, and the
    /// system-audio channel is then dead for the rest of the meeting (the
    /// supervisor clears `should_run` and emits `capture-failed`; the mic
    /// channel is unaffected). The budget only replenishes after ten
    /// consecutive healthy minutes, which a persistently wedged stream never
    /// reaches.
    ///
    /// This is a deliberate trade, not an oversight: reclassifying 11/12 as
    /// environmental would let a permanently wedged stream respawn twelve times
    /// an hour for the whole meeting, which is a hot loop that still captures
    /// no audio. Dying loudly after three attempts is the honest signal. The
    /// remaining unknown — whether display sleep actually produces this shape —
    /// is a physical-campaign item (M-11); the sleep seal path above covers
    /// SYSTEM sleep, not display sleep.
    private func startCaptureWatchdog() {
        callbackWatchdog?.cancel()
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + 1.0, repeating: 1.0)
        timer.setEventHandler { [weak self] in
            guard let self = self else { return }
            let now = DispatchTime.now().uptimeNanoseconds
            if self.callbackProgress?.isStalled(
                at: now, timeoutNs: Self.callbackStallTimeoutNs) == true {
                fail(11, "capture-callback-stalled")
            }
            if self.emittedProgress?.isStalled(
                at: now, timeoutNs: Self.callbackStallTimeoutNs) == true {
                fail(12, "capture-output-stalled")
            }
        }
        callbackWatchdog = timer
        timer.resume()
    }

    func stop(completion: @escaping (Bool) -> Void) {
        lifecycleLock.lock()
        stopping = true
        // A not-yet-resolved startCapture is still an owned producer, not an
        // absent stream. Its continuation will stop it before acknowledging.
        if startupPending {
            stopCompletion = completion
            lifecycleLock.unlock()
            return
        }
        let active = stream
        stream = nil
        lifecycleLock.unlock()
        callbackWatchdog?.cancel()
        callbackWatchdog = nil
        if let active = active {
            stopStream(active, completion: completion)
        } else {
            drainAndFlush(completion: completion)
        }
    }

    private func stopStream(_ active: SCStream, completion: @escaping (Bool) -> Void) {
        active.stopCapture { error in
            guard error == nil else { completion(false); return }
            // Only after producer shutdown do we drain its callback queue and
            // emit the final partial batch. EOS may follow that barrier, never
            // the earlier request to stop an asynchronous producer.
            self.drainAndFlush(completion: completion)
        }
    }

    private func drainAndFlush(completion: @escaping (Bool) -> Void) {
        outQueue.async {
            let nativeRate = self.lastNativeSampleRate
            self.batcher.flush { [ws = self.ws] frame in ws.sendCaptureFrame(pcm: frame, nativeSampleRate: nativeRate) }
            log("capture_metrics callback_blocks=\(self.batcher.callbackBlocks) handoff_frames=\(self.batcher.handoffFrames) pending_ms=\(self.batcher.pendingMilliseconds)")
            completion(true)
        }
    }
}

// MARK: - main
//
// @main + -parse-as-library (audiocap/build.sh) rather than implicit
// top-level-file execution: swiftc only allows the latter for a true
// single-file compilation, and this binary now also compiles the shared
// capture_protocol_v3.swift.
@main
struct SystemAudioCaptureMain {
    static func main() {
        // Protocol-v3 identity: the Rust supervisor mints one session UUID
        // per recording (src-tauri/src/lib.rs, shared with the frontend's
        // own `start` message) and a monotonically increasing stream epoch
        // per (re)start of this helper. Both are optional on the command
        // line so a manual/dev invocation still works (see
        // parseCaptureSessionArgs in capture_protocol_v3.swift).
        let captureSession: CaptureSessionArgs
        do {
            captureSession = try parseCaptureSessionArgs(
                sessionID: argValue("--session-id"), streamEpoch: argValue("--stream-epoch"))
        } catch {
            fail(captureProtocolV3ExitInvalidSessionArgs, "invalid-capture-session-args")
        }

        let ws = WSClient(
            port: port,
            token: token,
            queueLabel: "malbit.audiocap.websocket-writer",
            logger: log,
            fatalHandler: fail)
        // Capturer's init never touches ScreenCaptureKit (only start() does),
        // so it's created here — before the authorization wait below — so a
        // SIGTERM arriving during that wait is still handled gracefully
        // (cap.stop() before any stream exists is a safe no-op) instead of
        // falling through to the OS default (immediate, no-cleanup exit).
        let cap = Capturer(ws: ws)
        let shutdownGate = CaptureShutdownGate()
        var ownedStopRequested = false
        let shutdownCapture: (Int32?, String?) -> Void = { code, reason in
            guard shutdownGate.begin() else { return }
            if ownedStopRequested && ws.cancelBeforeAuthorizedStart() {
                exit(captureProtocolV3ExitCancelledBeforeStart)
            }
            if let code = code, let reason = reason {
                log("MALBIT_ERR \(code) \(reason)")
            }
            let producerTimeout = DispatchWorkItem {
                fail(captureProtocolV3ExitSpoolFailed, "capture-producer-stop-timeout")
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 3, execute: producerTimeout)
            cap.stop { stopped in
                DispatchQueue.main.async {
                    producerTimeout.cancel()
                    guard stopped else {
                        fail(captureProtocolV3ExitSpoolFailed, "capture-producer-stop-failed")
                    }
                    ws.sendCaptureEOS()
                    if !ws.awaitCleanEOS(timeoutSeconds: 3) {
                        fail(captureProtocolV3ExitSpoolFailed, "capture-tail-recovery-required")
                    }
                    ws.close()
                    exit(code ?? 0)
                }
            }
        }

        let ownedStop = CaptureOwnedStopInput()
        if CommandLine.arguments.contains("--owned-stop-pipe") {
            do { try ownedStop.install { ownedStopRequested = true; shutdownCapture(nil, nil) } }
            catch { fail(captureProtocolV3ExitSpoolFailed, "owned-stop-pipe-unavailable") }
        }
        ws.connect(
            source: "system", sessionID: captureSession.sessionID, streamEpoch: captureSession.streamEpoch,
            capabilities: CaptureCapabilities(
                backend: "macos-audio-tap", deviceID: "coreaudio:default-output", loopback: true),
            traceOutput: argValue("--trace-output"))
        defer { withExtendedLifetime(ownedStop) {} }

        // Graceful shutdown so the parent can stop us cleanly.
        signal(SIGTERM, SIG_IGN)
        let sigSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        sigSrc.setEventHandler {
            shutdownCapture(nil, nil)
        }
        sigSrc.resume()

        // ScreenCaptureKit's resumed stream state is intentionally not
        // trusted across sleep. Seal before sleep; the supervisor will launch
        // a new helper under the next stream epoch after wake.
        _ = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.willSleepNotification,
            object: nil,
            queue: .main
        ) { _ in
            shutdownCapture(10, "system-will-sleep")
        }

        // Mirrors the Windows helper: ScreenCaptureKit is never started
        // before the sidecar has both registered this connection (hello_ack)
        // and authorized this session to record (capture_start) — closing
        // the race where first packets could be captured/lost before the
        // durable session exists, or before every requested channel of a
        // dual (mic+system) session is known.
        guard ws.awaitHelloAck(timeoutSeconds: 30) else {
            fail(captureProtocolV3ExitHelloNotAcknowledged, "capture-hello-not-acknowledged")
        }
        guard ws.awaitCaptureStart(timeoutSeconds: 30) else {
            fail(captureProtocolV3ExitNotAuthorized, "capture-not-authorized")
        }

        // ScreenCaptureKit can hang on its first query after a fresh app
        // launch; a live-but-stuck helper is never restarted by the
        // supervisor, so exit and let it respawn under a new stream epoch.
        let startWatchdog = DispatchWorkItem {
            fail(captureProtocolV3ExitStartedNotAcknowledged, "capture-start-timeout")
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 30, execute: startWatchdog)
        Task {
            await cap.start()
            guard ws.awaitCaptureStartedAck(timeoutSeconds: 15) else {
                fail(
                    captureProtocolV3ExitStartedNotAcknowledged,
                    "capture-start-not-acknowledged")
            }
            startWatchdog.cancel()
        }

        // Keep the process alive servicing the main dispatch queue (SIGTERM
        // source, EOS/shutdown work) AND the main run loop. The run loop is
        // what actually delivers the sleep notification registered above;
        // `dispatchMain()`, which this replaced, services only the queue and
        // left that observer permanently inert (see captureServiceMainThread).
        captureServiceMainThread()
    }
}
