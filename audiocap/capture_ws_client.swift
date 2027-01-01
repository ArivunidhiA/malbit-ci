import Foundation
import CoreFoundation

/// The socket seam under ``WSClient``.
///
/// Production is ``CaptureURLSessionTransport``, a thin wrapper over exactly
/// the `URLSessionWebSocketTask` this client always used. It exists so
/// `audiocap/capture_ws_client_test.swift` can EXECUTE the parts that matter —
/// durable-append-before-transport-admit ordering, acknowledgement routing, EOS
/// sealing, fail-closed liveness — against an in-process double instead of
/// pinning them with a source-text grep. Until 2026-08-14 nothing compiled this
/// file into a test binary at all (verification finding M-35), which is exactly
/// the wrong risk profile for the one file both capture channels share.
protocol CaptureWebSocketTransport: AnyObject {
    /// Begin connecting. Mirrors `URLSessionWebSocketTask.resume()`.
    func start()
    /// Transmit one already-built protocol-v3 message.
    func send(_ message: CaptureSendQueue.Ready, completion: @escaping (Error?) -> Void)
    /// Deliver the next inbound message. `nil` text means a non-text frame
    /// arrived and should be ignored while draining continues.
    func receiveText(_ handler: @escaping (Result<String?, Error>) -> Void)
    /// Abort after a transport failure (`.internalServerError`).
    func cancelAfterFailure()
    /// Ordinary close on stop (`.goingAway`).
    func cancelGoingAway()
}

/// The production transport: a localhost-pinned `URLSessionWebSocketTask`.
final class CaptureURLSessionTransport: NSObject, CaptureWebSocketTransport, URLSessionDelegate {
    private var session: URLSession!
    private var task: URLSessionWebSocketTask!

    /// Hard-pinned to localhost. Origin is set so the sidecar's origin
    /// allowlist accepts this non-browser client; the auth token is the real
    /// gate. (Sidecar requires Origin in ALLOWED_ORIGINS when not insecure.)
    init?(port: String) {
        guard let url = URL(string: "ws://127.0.0.1:\(port)") else { return nil }
        super.init()
        var request = URLRequest(url: url)
        request.setValue("tauri://localhost", forHTTPHeaderField: "Origin")
        session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
        task = session.webSocketTask(with: request)
    }

    func start() { task.resume() }

    func send(_ ready: CaptureSendQueue.Ready, completion: @escaping (Error?) -> Void) {
        let message: URLSessionWebSocketTask.Message
        switch ready {
        case .text(let text): message = .string(text)
        case .binary(let data): message = .data(data)
        }
        task.send(message) { error in completion(error) }
    }

    func receiveText(_ handler: @escaping (Result<String?, Error>) -> Void) {
        task.receive { result in
            switch result {
            case .failure(let error): handler(.failure(error))
            case .success(let message):
                if case .string(let text) = message {
                    handler(.success(text))
                } else {
                    handler(.success(nil))
                }
            }
        }
    }

    func cancelAfterFailure() { task.cancel(with: .internalServerError, reason: nil) }
    func cancelGoingAway() { task.cancel(with: .goingAway, reason: nil) }
}

/// One implementation of Malbit's fail-closed macOS capture transport.
///
/// Both AVAudioEngine and ScreenCaptureKit helpers compile this exact source.
/// Source-specific capture stays in the thin helper entry points; durable
/// append-before-admit ordering, bounded transport, acknowledgements, EOS
/// sealing, and connection-state synchronization live here so the two
/// channels cannot silently drift apart.
final class WSClient: NSObject {
    private var transport: CaptureWebSocketTransport?
    private let transportFactory: (String) -> CaptureWebSocketTransport?
    private let spoolFactory: (String, String, UInt64) throws -> CaptureAudioSpool?
    private let port: String
    private let token: String
    private let logger: (String) -> Void
    private let fatalHandler: (Int32, String) -> Never
    private let openState = CaptureConnectionOpenState()
    private var open: Bool {
        get { openState.isOpen }
        set { openState.setOpen(newValue) }
    }
    private let writerQueue: DispatchQueue
    private var sendInFlight = false
    // ScreenCaptureKit may deliver audio before startCapture() returns.  Hold
    // those bounded chunks until capture_started has been admitted ahead of
    // them, preserving the protocol-v3 ready-before-audio ordering.
    private var captureStartedQueued = false
    // Bounded (two seconds of 16 kHz mono Int16), nonblocking, drop-oldest —
    // see CaptureSendQueue in capture_protocol_v3.swift. Only ever touched on
    // writerQueue. The native capture callback may never create an unbounded
    // tower of URLSession send completions, and an overrun sheds the oldest
    // chunk (counted, and declared to the sidecar as a real gap) instead of
    // killing the recording.
    private var sendQueue: CaptureSendQueue!
    // Keep the callback-facing handoff bounded while the serial writer makes
    // converted PCM authoritative on disk before transport admission.
    private let spoolAdmission = CaptureSpoolAdmissionGate()
    private var spool: CaptureAudioSpool?
    private var sqliteHWMSpoolBound = false
    private let transportFailureStarted = CaptureShutdownGate()
    private let transportExitStarted = CaptureShutdownGate()
    // Protocol-v3 identity for this connection (implementation/protocol/
    // capture-protocol-v3.json). Set once in connect(); read by
    // sendCaptureFrame/sendCaptureStarted/sendCaptureEOS and by the hello-ack/
    // capture_start/audio_eos_ack matching in handleControlMessage below.
    private(set) var source = ""
    private(set) var sessionID = ""
    private(set) var streamEpoch: UInt64 = 0
    private let helloAckSemaphore = DispatchSemaphore(value: 0)
    private let captureStartSemaphore = DispatchSemaphore(value: 0)
    private let captureStartedAckSemaphore = DispatchSemaphore(value: 0)
    private let eosAckSemaphore = DispatchSemaphore(value: 0)
    private let requireEOSNonce: Bool
    private let authorizationLock = NSLock()
    private var authorized = false
    private var producerStarted = false
    private var cancelledBeforeStart = false

    /// `transportFactory`/`spoolFactory` default to exactly what both helpers
    /// have always used (a localhost WebSocket task, and the
    /// `--spool-path` spool required whenever the supervisor
    /// passed `--session-id`). They are parameters only so the test binary can
    /// drive this class's real code without opening a socket, and so an
    /// injected fsync stall can be exercised through the real seam (M-09).
    init(
        port: String,
        token: String,
        queueLabel: String,
        logger: @escaping (String) -> Void,
        fatalHandler: @escaping (Int32, String) -> Never,
        requireEOSNonce: Bool = CommandLine.arguments.contains("--owned-stop-pipe"),
        transportFactory: @escaping (String) -> CaptureWebSocketTransport? = {
            CaptureURLSessionTransport(port: $0)
        },
        spoolFactory: @escaping (String, String, UInt64) throws -> CaptureAudioSpool? = {
            source, sessionID, streamEpoch in
            try CaptureAudioSpool.fromArguments(
                source: source, sessionID: sessionID, streamEpoch: streamEpoch,
                required: CommandLine.arguments.contains("--session-id"))
        }
    ) {
        self.port = port
        self.token = token
        self.writerQueue = DispatchQueue(label: queueLabel)
        self.logger = logger
        self.fatalHandler = fatalHandler
        self.requireEOSNonce = requireEOSNonce
        self.transportFactory = transportFactory
        self.spoolFactory = spoolFactory
        super.init()
    }

    private func log(_ message: String) { logger(message) }
    private func fail(_ code: Int32, _ reason: String) -> Never {
        fatalHandler(code, reason)
    }

    private func finishTransportFailure() {
        guard transportExitStarted.begin() else { return }
        open = false
        transport?.cancelAfterFailure()
        fail(captureProtocolV3ExitTransportFailed, "capture-transport-failed")
    }

    /// Run on writerQueue so the spool and transport counters share one
    /// boundary. A stuck writer cannot prevent the supervisor seeing exit.
    private func sealTransportFailure() {
        if sqliteHWMSpoolBound, let queue = sendQueue {
            do {
                try spool?.seal(
                    networkEmittedSequence: queue.emittedSequence,
                    networkEmittedSampleEnd: queue.emittedSampleEnd,
                    networkDroppedChunks: queue.droppedChunks,
                    cleanEOS: false)
            } catch {
                log("capture spool transport failure seal failed: \(error)")
            }
        }
        // Publishing closed earlier would let another producer exit before
        // the serial writer finishes publishing the recovery evidence.
        finishTransportFailure()
    }

    private func beginTransportFailure() {
        guard transportFailureStarted.begin() else { return }
        // Use the same budget as the helpers' graceful EOS wait.
        DispatchQueue.global().asyncAfter(deadline: .now() + 3) {
            self.finishTransportFailure()
        }
        writerQueue.async { self.sealTransportFailure() }
    }

    // U2 (meeting-upgrade-plan): identifies this connection as the "system"
    // audio source so the sidecar can tell it apart from a simultaneous "mic"
    // connection during dual-stream meeting capture (U1/U3). "proto":3
    // (capture-protocol-v3) declares the full session-identified hello/
    // binary-frame/audio_eos contract — see capture_protocol_v3.swift.
    func connect(
        source: String, sessionID: String, streamEpoch: UInt64,
        capabilities: CaptureCapabilities, traceOutput: String? = nil
    ) {
        guard let transport = transportFactory(port) else { self.log("bad url"); exit(2) }
        self.transport = transport
        self.source = source
        self.sessionID = sessionID
        self.streamEpoch = streamEpoch
        let spanTracer = traceOutput.flatMap { path in
            CaptureSpanTracer(path: path, source: source,
                              sessionID: sessionID, streamEpoch: streamEpoch)
        }
        self.sendQueue = CaptureSendQueue(
            source: source, sessionID: sessionID, streamEpoch: streamEpoch,
            spanTracer: spanTracer, requireEOSNonce: requireEOSNonce)
        do {
            self.spool = try spoolFactory(source, sessionID, streamEpoch)
        } catch {
            self.log("capture spool initialization failed: \(error)")
            self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
        }
        transport.start()
        open = true
        // Auth must be the FIRST message (the sidecar reads it in _authenticate
        // when not insecure; in insecure mode it is an ignored no-op command).
        send(text: "{\"type\":\"auth\",\"token\":\"\(token)\"}")
        let hello = captureHelloV3(source: source, sessionID: sessionID,
            streamEpoch: streamEpoch, capabilities: capabilities)
        send(text: hello)
        drain() // keep receiving so the socket stays healthy / detects close
        self.log("connected to ws://127.0.0.1:\(port) (source=\(source) session=\(sessionID) epoch=\(streamEpoch))")
    }

    /// Blocks the calling thread (only ever the synchronous main-thread
    /// startup/shutdown path below, never a WebSocket delegate callback)
    /// until the sidecar acknowledges this connection's hello.
    func awaitHelloAck(timeoutSeconds: Double) -> Bool {
        awaitStartupSignal(helloAckSemaphore, timeoutSeconds: timeoutSeconds)
    }

    /// Blocks until the sidecar authorizes this session to begin emitting
    /// captured audio (`capture_start`) — mirrors the Windows helper waiting
    /// on its `capture_armed` flag before calling `IAudioClient::Start`.
    func awaitCaptureStart(timeoutSeconds: Double) -> Bool {
        awaitStartupSignal(captureStartSemaphore, timeoutSeconds: timeoutSeconds)
    }

    func awaitCaptureStartedAck(timeoutSeconds: Double) -> Bool {
        awaitStartupSignal(captureStartedAckSemaphore, timeoutSeconds: timeoutSeconds)
    }

    private func awaitStartupSignal(_ semaphore: DispatchSemaphore, timeoutSeconds: Double) -> Bool {
        let deadline = DispatchTime.now() + timeoutSeconds
        while semaphore.wait(timeout: .now()) != .success {
            if DispatchTime.now() >= deadline { return false }
            // An owned Stop/abort must remain serviceable while authorization
            // is pending, before either audio device has been opened.
            if Thread.isMainThread {
                if !RunLoop.main.run(mode: .default, before: Date(timeIntervalSinceNow: 0.005)) {
                    Thread.sleep(forTimeInterval: 0.005)
                }
            } else {
                Thread.sleep(forTimeInterval: 0.005)
            }
        }
        return true
    }

    /// Blocks until the sidecar acknowledges the durable `audio_eos` this
    /// helper sent on stop, up to the protocol's documented
    /// `eos.stop_contract.fault_timeout_ms` (3000 ms).
    func awaitEOSAck(timeoutSeconds: Double) -> Bool {
        eosAckSemaphore.wait(timeout: .now() + timeoutSeconds) == .success
    }

    /// An EOS acknowledgement alone is not proof that the canonical tail was
    /// acknowledged. Preserve the spool on timeout/anomaly and require recovery
    /// rather than letting either helper report a clean successful termination.
    func awaitCleanEOS(timeoutSeconds: Double) -> Bool {
        guard awaitEOSAck(timeoutSeconds: timeoutSeconds) else {
            log("MALBIT_WARN 5 audio-eos-not-acknowledged")
            sealUncleanIfNeeded()
            return false
        }
        return writerQueue.sync { self.spool?.cleanEOSSealed == true }
    }

    func send(text: String) {
        writerQueue.async {
            self.sendQueue?.admit(control: text)
            self.sendNext()
        }
    }

    private func sendNext() {
        guard !sendInFlight, let queue = sendQueue, let transport = transport,
              let ready = queue.next()
        else { return }
        sendInFlight = true
        transport.send(ready) { error in
            if let error = error {
                self.log("websocket send failed: \(error)")
                self.beginTransportFailure()
                return
            }
            self.writerQueue.async {
                self.sendInFlight = false
                self.sendNext()
            }
        }
    }

    // The file timer is the only producer on a replay connection. Its next
    // admission is ordered after this check on the same serial writer queue.
    func canAdmitReplayFrame(byteCount: Int) -> Bool {
        writerQueue.sync {
            sendQueue?.canAdmitReplayFrame(byteCount: byteCount) == true
        }
    }

    // U7/protocol-v3: every binary audio frame carries the full 80-byte
    // capture-protocol-v3 header (session UUID, stream epoch, sequence,
    // capture time, flags — see capture_protocol_v3.swift) instead of the old
    // ad-hoc 8-byte host-time prefix. `captureContinuousTime100ns()` uses
    // Darwin CLOCK_MONOTONIC, which is system-wide and continues across sleep,
    // so both helpers stay alignable and a laptop sleep remains a visible gap.
    func sendCaptureFrame(pcm: Data, nativeSampleRate: UInt32,
                          captureTime100ns: UInt64? = nil, frameFlags: UInt32 = 0) {
        guard open else {
            self.fail(captureProtocolV3ExitTransportFailed, "capture-transport-failed")
        }
        guard spoolAdmission.tryAcquire() else {
            self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-prewrite-overflow")
        }
        let captureTime = captureTime100ns ?? captureContinuousTime100ns()
        writerQueue.async {
            defer { self.spoolAdmission.release() }
            guard let queue = self.sendQueue else {
                self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
            }
            do {
                _ = try self.spool?.append(
                    pcm: pcm, nativeSampleRate: nativeSampleRate,
                    captureTime100ns: captureTime,
                    startSample: queue.captureCursor)
            } catch {
                self.log("capture spool append failed: \(error)")
                self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
            }
            queue.admit(
                pcm: pcm, nativeSampleRate: nativeSampleRate, captureTime100ns: captureTime,
                frameFlags: frameFlags)
            if self.captureStartedQueued {
                self.sendNext()
            }
        }
    }

    /// Sent once, after ScreenCaptureKit has actually started (i.e. only
    /// after the sidecar's `capture_start` authorization arrived AND
    /// `SCStream.startCapture()` succeeded) — never speculatively.
    func sendCaptureStarted() {
        authorizationLock.withLock { producerStarted = true }
        let message = captureStartedV3(
            source: source, sessionID: sessionID, streamEpoch: streamEpoch)
        writerQueue.async {
            guard !self.captureStartedQueued else { return }
            self.sendQueue?.admitCaptureStarted(control: message)
            self.captureStartedQueued = true
            self.sendNext()
        }
    }

    /// Only the helper's explicit owned stop callback may use this disposition.
    /// Serialize against accepting capture_start, then prove no captured/spooled
    /// samples or started producer. It never seals a ledger or signals EOS ACK.
    func cancelBeforeAuthorizedStart() -> Bool {
        authorizationLock.withLock {
            guard !authorized, !producerStarted else { return false }
            let empty = writerQueue.sync {
                guard let queue = self.sendQueue else { return false }
                return !self.captureStartedQueued && queue.captureCursor == 0
                    && queue.emittedSequence == 0 && queue.pendingAudioBytes == 0
                    && (self.spool?.byteCount ?? 0) == 0 && (self.spool?.frameCount ?? 0) == 0
            }
            if empty { cancelledBeforeStart = true }
            return empty
        }
    }

    private func acceptCaptureAuthorization() -> Bool {
        authorizationLock.withLock {
            guard !cancelledBeforeStart else { return false }
            authorized = true
            return true
        }
    }

    /// Sent once, on stop. The queue builds it at TRANSMIT time, after every
    /// queued audio frame, so `sequence`/`final_sample_count` describe exactly
    /// what the sidecar received and `dropped_chunks` is the real count (a
    /// nonzero value is what makes a transport loss a durable session fault
    /// rather than a log line — see M1.013).
    func sendCaptureEOS() {
        writerQueue.async {
            guard let queue = self.sendQueue else { return }
            do {
                try self.spool?.synchronizeAtEOS()
            } catch {
                self.log("capture spool EOS synchronization failed: \(error)")
                self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
            }
            queue.admitEOS()
            self.sendNext()
        }
    }

    func sealUncleanIfNeeded() {
        writerQueue.sync {
            guard let queue = self.sendQueue else { return }
            do {
                try self.spool?.seal(
                    networkEmittedSequence: queue.emittedSequence,
                    networkEmittedSampleEnd: queue.emittedSampleEnd,
                    networkDroppedChunks: queue.droppedChunks,
                    cleanEOS: false)
            } catch {
                self.log("capture spool unclean seal failed: \(error)")
                self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
            }
        }
    }

    private func handleControlMessage(_ text: String) {
        guard let data = text.data(using: .utf8),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let type = object["type"] as? String
        else { return }
        switch type {
        case "capture_hello_ack":
            guard object["session_id"] as? String == sessionID,
                  object["source"] as? String == source
            else { return }
            // The machine-parsable marker mirrors the Windows helper's
            // MALBIT_READY line (native/windows-runtime/src/bin/audio_capture.rs).
            // Write directly: stdout is a pipe owned by the Rust readiness
            // gate, so buffered `print` could hide the marker until process
            // exit and turn every healthy start into a five-second timeout.
            FileHandle.standardOutput.write(
                Data((captureHelperReadyMarker(
                    source: source, sessionID: sessionID, streamEpoch: streamEpoch
                ) + "\n").utf8))
            helloAckSemaphore.signal()
        case "capture_start":
            guard object["session_id"] as? String == sessionID else { return }
            if acceptCaptureAuthorization() { captureStartSemaphore.signal() }
        case "capture_started_ack":
            guard object["session_id"] as? String == sessionID,
                  object["source"] as? String == source,
                  (object["stream_epoch"] as? NSNumber)?.uint64Value == streamEpoch
            else { return }
            if let value = object["sqlite_hwm_owner"] {
                guard let owner = value as? [String: String],
                      Set(owner.keys) == ["recorder_incarnation", "lease_incarnation"],
                      let recorder = owner["recorder_incarnation"],
                      let lease = owner["lease_incarnation"]
                else { self.fail(captureProtocolV3ExitSpoolFailed, "sqlite-hwm-owner-invalid") }
                do {
                    try writerQueue.sync {
                        if let spool = self.spool {
                            try spool.bindSQLiteHWMOwner(recorder: recorder, lease: lease)
                            self.sqliteHWMSpoolBound = true
                        }
                    }
                } catch { self.fail(captureProtocolV3ExitSpoolFailed, "sqlite-hwm-owner-mismatch") }
            }
            captureStartedAckSemaphore.signal()
        case "audio_frame_ack":
            guard object["session_id"] as? String == sessionID,
                  object["source"] as? String == source,
                  (object["stream_epoch"] as? NSNumber)?.uint64Value == streamEpoch,
                  let sequence = (object["sequence"] as? NSNumber)?.uint64Value,
                  let sampleEnd = (object["sample_end"] as? NSNumber)?.uint64Value,
                  let disposition = CaptureFrameAckDisposition(
                    rawValue: object["disposition"] as? String ?? "canonical")
            else { return }
            writerQueue.async {
                do {
                    try self.spool?.acknowledge(
                        throughSequence: sequence, throughSampleEnd: sampleEnd,
                        disposition: disposition)
                } catch {
                    self.log("capture spool acknowledgement failed: \(error)")
                    self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
                }
            }
        case "audio_eos_ack":
            let expectedKeys: Set<String> = requireEOSNonce
                ? ["type", "session_id", "source", "final_sample_count", "eos_nonce"]
                : ["type", "session_id", "source", "final_sample_count"]
            guard Set(object.keys) == expectedKeys else { return }
            guard object["session_id"] as? String == sessionID,
                  object["source"] as? String == source,
                  let number = object["final_sample_count"] as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID(),
                  let finalCount = UInt64(number.stringValue)
            else { return }
            writerQueue.async {
                // An unsolicited zero-count ACK before Stop must neither seal
                // the ledger nor pre-signal a later graceful shutdown.
                guard let emittedEOS = self.sendQueue?.emittedEOSFinalCount else { return }
                if self.requireEOSNonce {
                    guard let nonce = self.sendQueue?.emittedEOSNonce,
                        object["eos_nonce"] as? String == nonce else { return }
                }
                guard let queue = self.sendQueue,
                      finalCount == emittedEOS,
                      finalCount == queue.emittedSampleEnd
                else {
                    self.fail(captureProtocolV3ExitRejected, "capture-protocol-rejected")
                }
                do {
                    try self.spool?.seal(
                        networkEmittedSequence: queue.emittedSequence,
                        networkEmittedSampleEnd: queue.emittedSampleEnd,
                        networkDroppedChunks: queue.droppedChunks,
                        cleanEOS: true)
                } catch {
                    self.log("capture spool ledger seal failed: \(error)")
                    self.fail(captureProtocolV3ExitSpoolFailed, "capture-spool-failed")
                }
                self.eosAckSemaphore.signal()
            }
        case "error":
            self.log("sidecar rejected a protocol-v3 message: \(text)")
            let code = object["code"] as? String ?? ""
            if [
                "capture_hello_invalid_session_id",
                "capture_protocol_invalid_transition",
                "protocol_audio_eos_rejected",
                "protocol_audio_eos_invalid_final_sample_count",
                "protocol_audio_eos_invalid_dropped_chunks",
            ].contains(code) {
                self.fail(captureProtocolV3ExitRejected, "capture-protocol-rejected")
            }
        default:
            break
        }
    }

    private func drain() {
        transport?.receiveText { [weak self] result in
            guard let self = self else { return }
            switch result {
            case .failure(let err):
                self.log("ws closed: \(err)")
                self.beginTransportFailure()
            case .success(let text):
                if let text = text {
                    self.handleControlMessage(text)
                }
                self.drain()
            }
        }
    }

    func close() {
        writerQueue.async {
            if let queue = self.sendQueue, queue.droppedChunks > 0 {
                self.log("MALBIT_WARN 6 capture-transport-dropped \(queue.droppedChunks)")
            }
            self.sendQueue?.reset()
            self.transport?.cancelGoingAway()
            self.open = false
        }
    }
}
