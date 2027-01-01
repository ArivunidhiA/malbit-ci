import Foundation
import AppKit
import CryptoKit

// Executable coverage for the ONE WebSocket/spool client both macOS capture
// helpers compile (audiocap/capture_ws_client.swift).
//
// Why this binary exists (2026-08-14, verification findings M-35/M-09/M-32):
// the shared client was extracted so a bug could not drift between the mic and
// system channels — but that also means a bug there takes out BOTH channels at
// once, and nothing compiled the file into a test at all. Its ordering,
// acknowledgement, and fail-closed behaviour were pinned only by Python source
// greps. Everything below drives the REAL `WSClient` through its real
// `CaptureAudioSpool`, real `CaptureSendQueue`, and real writer queue, with an
// in-process transport double in place of the localhost socket.
//
// No capture device, no network socket, no model: this is pure computation plus
// a temporary directory.

private let testSessionID = "123e4567-e89b-12d3-a456-426614174000"

private enum ClientTestFailure: Error, CustomStringConvertible {
    case failed(String)
    var description: String {
        switch self { case .failed(let reason): return reason }
    }
}

/// The message is an autoclosure too: several conditions below are `waitUntil`
/// calls, and a message evaluated eagerly would report the state BEFORE the
/// wait rather than the state that actually failed.
private func expect(
    _ condition: @autoclosure () -> Bool, _ message: @autoclosure () -> String
) throws {
    if !condition() { throw ClientTestFailure.failed(message()) }
}

private func waitUntil(
    _ predicate: () -> Bool, timeout: TimeInterval = 20
) -> Bool {
    let deadline = Date(timeIntervalSinceNow: timeout)
    while Date() < deadline {
        if predicate() { return true }
        Thread.sleep(forTimeInterval: 0.005)
    }
    return predicate()
}

private final class TestFlag {
    private let lock = NSLock()
    private var value = false
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
    func set() { lock.lock(); value = true; lock.unlock() }
}

/// Captures the helper's terminal `fail(code, reason)` instead of exiting, so a
/// fail-closed path can be ASSERTED rather than inferred. The failing thread is
/// parked forever, which is the closest in-process stand-in for `exit()`:
/// nothing after the fatal call runs on that thread.
private final class FatalRecorder {
    private let lock = NSLock()
    private var value: (code: Int32, reason: String)?

    var recorded: (code: Int32, reason: String)? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func fail(_ code: Int32, _ reason: String) -> Never {
        lock.lock()
        if value == nil { value = (code, reason) }
        lock.unlock()
        while true { Thread.sleep(forTimeInterval: 3_600) }
    }
}

/// In-process stand-in for the localhost WebSocket task.
///
/// `send` records the message together with the number of bytes ALREADY durable
/// in the capture spool at the instant the frame reached the transport — the
/// direct measurement of `sendCaptureFrame`'s append-before-admit contract.
private final class FakeTransport: CaptureWebSocketTransport {
    struct BinaryObservation {
        let envelope: CaptureProtocolV3Envelope
        let durableBytesAtSend: Int
    }

    private let lock = NSLock()
    private var receiveHandler: ((Result<String?, Error>) -> Void)?
    private var texts: [String] = []
    private var binaries: [BinaryObservation] = []
    private var started = false
    private var goingAway = false
    private var afterFailure = false
    private var failBinary = false
    /// Byte length of the authoritative spool PCM file, sampled synchronously
    /// inside `send`.
    var durableBytes: () -> Int = { -1 }

    var sentTexts: [String] { lock.lock(); defer { lock.unlock() }; return texts }
    var sentBinaries: [BinaryObservation] {
        lock.lock(); defer { lock.unlock() }; return binaries
    }
    var isStarted: Bool { lock.lock(); defer { lock.unlock() }; return started }
    var isGoingAway: Bool { lock.lock(); defer { lock.unlock() }; return goingAway }
    var cancelledAfterFailure: Bool {
        lock.lock(); defer { lock.unlock() }; return afterFailure
    }

    func start() { lock.lock(); started = true; lock.unlock() }

    func failNextBinarySend() { lock.lock(); failBinary = true; lock.unlock() }

    func send(_ message: CaptureSendQueue.Ready, completion: @escaping (Error?) -> Void) {
        switch message {
        case .text(let text):
            lock.lock()
            texts.append(text)
            lock.unlock()
        case .binary(let data):
            let durable = durableBytes()
            if let envelope = try? parseCaptureProtocolV3(data) {
                lock.lock()
                binaries.append(
                    BinaryObservation(envelope: envelope, durableBytesAtSend: durable))
                let fail = failBinary
                failBinary = false
                lock.unlock()
                if fail {
                    completion(NSError(domain: "test.capture.transport", code: 1))
                    return
                }
            } else {
                lock.lock()
                texts.append("UNPARSEABLE_BINARY_FRAME")
                lock.unlock()
            }
        }
        completion(nil)
    }

    func receiveText(_ handler: @escaping (Result<String?, Error>) -> Void) {
        lock.lock()
        receiveHandler = handler
        lock.unlock()
    }

    func cancelAfterFailure() { lock.lock(); afterFailure = true; lock.unlock() }
    func cancelGoingAway() { lock.lock(); goingAway = true; lock.unlock() }

    /// Deliver one sidecar control message to the client's drain loop.
    func deliver(_ text: String) {
        deliverResult(.success(text))
    }

    func failReceive() {
        deliverResult(.failure(NSError(domain: "test.capture.transport", code: 2)))
    }

    private func deliverResult(_ result: Result<String?, Error>) {
        lock.lock()
        let handler = receiveHandler
        receiveHandler = nil
        lock.unlock()
        handler?(result)
    }
}

private func withTemporaryClientRoot(_ body: (URL) throws -> Void) throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
        "malbit-capture-ws-client-test-\(UUID().uuidString)", isDirectory: true)
    let directory = root.appendingPathComponent(testSessionID, isDirectory: true)
        .appendingPathComponent("helper-spool", isDirectory: true)
    try FileManager.default.createDirectory(
        at: directory, withIntermediateDirectories: true,
        attributes: [.posixPermissions: 0o700])
    defer { try? FileManager.default.removeItem(at: root) }
    try body(directory)
}

private func fileByteCount(_ url: URL) -> Int {
    (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int)
        .flatMap { $0 } ?? -1
}

private let testCapabilities = CaptureCapabilities(
    backend: "test", deviceID: "test", loopback: false)

private func frameAckJSON(
    source: String, streamEpoch: UInt64, sequence: UInt64, sampleEnd: UInt64,
    disposition: String = "canonical"
) -> String {
    """
    {"type":"audio_frame_ack","session_id":"\(testSessionID)","source":"\(source)",\
    "stream_epoch":\(streamEpoch),"sequence":\(sequence),"sample_end":\(sampleEnd),\
    "disposition":"\(disposition)"}
    """
}

/// One fully wired client over a real spool and a fake socket.
private struct ClientHarness {
    let client: WSClient
    let transport: FakeTransport
    let recorder: FatalRecorder
    let spool: CaptureAudioSpool
    let pcmURL: URL

    static func make(
        directory: URL,
        source: String,
        streamEpoch: UInt64,
        requireEOSNonce: Bool = false,
        announceStarted: Bool = true,
        faultInjector: ((CaptureSpoolFaultPoint) throws -> Void)? = nil
    ) throws -> ClientHarness {
        let pcmURL = directory.appendingPathComponent(
            "\(source)-epoch-\(streamEpoch).pcm")
        let spool = try CaptureAudioSpool(
            path: pcmURL.path, source: source, sessionID: testSessionID,
            streamEpoch: streamEpoch, faultInjector: faultInjector)
        let transport = FakeTransport()
        transport.durableBytes = { fileByteCount(pcmURL) }
        let recorder = FatalRecorder()
        let client = WSClient(
            port: "0",
            token: "test-token",
            queueLabel: "malbit.test.capture-ws-writer-\(source)-\(streamEpoch)",
            logger: { _ in },
            fatalHandler: recorder.fail,
            requireEOSNonce: requireEOSNonce,
            transportFactory: { _ in transport },
            spoolFactory: { _, _, _ in spool })
        client.connect(
            source: source, sessionID: testSessionID, streamEpoch: streamEpoch,
            capabilities: testCapabilities)
        if announceStarted { client.sendCaptureStarted() }
        return ClientHarness(
            client: client, transport: transport, recorder: recorder,
            spool: spool, pcmURL: pcmURL)
    }

    /// Assert the append-before-admit ordering for every frame the transport
    /// saw: the frame's own samples were already in the authoritative PCM file
    /// when it was handed to the socket, and sequences are contiguous from 0.
    func verifyDurableBeforeAdmit() throws {
        let observed = transport.sentBinaries
        for (index, observation) in observed.enumerated() {
            let envelope = observation.envelope
            let requiredBytes =
                Int(envelope.startSample + UInt64(envelope.frameCount)) * 2
            try expect(
                observation.durableBytesAtSend >= requiredBytes,
                "frame \(envelope.sequence) reached the transport with only "
                + "\(observation.durableBytesAtSend) durable bytes, needed "
                + "\(requiredBytes) — append-before-admit was violated")
            try expect(envelope.sequence == UInt64(index),
                       "transmitted sequence is not contiguous from zero")
            try expect(envelope.sessionID == testSessionID,
                       "transmitted frame lost its session identity")
        }
    }
}

// MARK: - M-35: the durable ordering seam, executed

private func testDurableAppendPrecedesTransportAdmission() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(
            directory: directory, source: "mic", streamEpoch: 0)
        let frame = Data(repeating: 0x11, count: 1_280) // 640 samples = 40 ms
        let routeChange = captureProtocolV3FlagDeviceChanged | captureProtocolV3FlagDiscontinuity
        for index in 0..<40 {
            harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 48_000,
                captureTime100ns: 123_000 + UInt64(index) * 400_000,
                frameFlags: index == 21 ? routeChange : 0)
        }
        try expect(
            waitUntil { harness.transport.sentBinaries.count == 40 },
            "the shared client did not transmit every admitted frame "
            + "(saw \(harness.transport.sentBinaries.count))")
        try expect(harness.recorder.recorded == nil,
                   "a clean 40-frame run failed: "
                   + "\(String(describing: harness.recorder.recorded))")
        try harness.verifyDurableBeforeAdmit()
        for (index, observation) in harness.transport.sentBinaries.enumerated() {
            try expect(observation.envelope.captureTime100ns == 123_000 + UInt64(index) * 400_000,
                       "hardware timestamp was replaced at transport admission")
            try expect(observation.envelope.flags == (index == 21 ? routeChange : 0),
                       "the route boundary moved to a different audio frame")
            try expect(observation.envelope.startSample == UInt64(index) * 640,
                       "the route boundary changed the raw audio sample coordinates")
        }
        try expect(fileByteCount(harness.pcmURL) == 40 * 1_280,
                   "the authoritative spool did not receive every frame")
        // The capture_started barrier really preceded the first audio frame.
        let texts = harness.transport.sentTexts
        try expect(texts.count == 3, "expected auth + hello + capture_started")
        try expect(texts[2].contains("\"type\":\"capture_started\""),
                   "capture_started was not the last control frame before audio")
    }
}

private func testConcurrentProducersKeepTheSpoolAuthoritative() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(
            directory: directory, source: "system", streamEpoch: 1)
        let frame = Data(repeating: 0x22, count: 1_280)
        // Eight producers is not the real capture shape (one callback thread),
        // but it is the shape a device-reconfiguration overlap can create, and
        // any lost serialization shows up as a non-contiguous spool coordinate
        // (`append` rejects a startSample that is not exactly sampleCount).
        //
        // 400 frames is 512,000 bytes against a 64,000-byte transport bound, so
        // the bounded queue MUST shed here. That is the designed split this
        // asserts: the spool is complete and authoritative, the transport is
        // lossy-but-declared.
        DispatchQueue.concurrentPerform(iterations: 8) { _ in
            for _ in 0..<50 {
                harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 16_000)
            }
        }
        try expect(
            waitUntil { harness.spool.frameCount == 400 },
            "concurrent producers lost frames (spool "
            + "\(harness.spool.frameCount), transport "
            + "\(harness.transport.sentBinaries.count), fatal "
            + "\(String(describing: harness.recorder.recorded)))")
        try expect(harness.recorder.recorded == nil,
                   "concurrent producers tripped a fatal: "
                   + "\(String(describing: harness.recorder.recorded))")
        try harness.verifyDurableBeforeAdmit()
        try expect(harness.spool.sampleCount == 400 * 640,
                   "the spool lost concurrently produced samples")
        try expect(fileByteCount(harness.pcmURL) == 400 * 1_280,
                   "authoritative PCM byte count drifted under concurrency")
        let transmitted = harness.transport.sentBinaries
        try expect(transmitted.count < 400,
                   "the 64,000-byte transport bound did not shed under a "
                   + "512,000-byte burst — the bound is not being enforced")
        try expect(
            transmitted.contains {
                $0.envelope.flags & captureProtocolV3FlagDiscontinuity != 0
            },
            "transport shedding under concurrency was never declared as a "
            + "discontinuity — the loss would be invisible to the sidecar")
    }
}

// MARK: - M-35: acknowledgement routing and EOS sealing, executed

private func testAcknowledgedStopSealsTheLedgerClean() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(
            directory: directory, source: "mic", streamEpoch: 2)
        let frame = Data(repeating: 0x33, count: 1_280)
        for _ in 0..<5 {
            harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 16_000)
        }
        try expect(waitUntil { harness.transport.sentBinaries.count == 5 },
                   "frames did not reach the transport")
        for sequence in UInt64(0)..<5 {
            harness.transport.deliver(frameAckJSON(
                source: "mic", streamEpoch: 2, sequence: sequence,
                sampleEnd: (sequence + 1) * 640))
        }
        harness.client.sendCaptureEOS()
        try expect(
            waitUntil {
                harness.transport.sentTexts.contains {
                    $0.contains("\"type\":\"audio_eos\"")
                }
            },
            "the client never transmitted audio_eos")
        harness.transport.deliver(
            """
            {"type":"audio_eos_ack","session_id":"\(testSessionID)","source":"mic",\
            "final_sample_count":\(5 * 640)}
            """)
        try expect(harness.client.awaitCleanEOS(timeoutSeconds: 5),
                   "the client never observed its audio_eos_ack")
        try expect(harness.recorder.recorded == nil,
                   "a fully acknowledged stop failed: "
                   + "\(String(describing: harness.recorder.recorded))")
        let ledger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: harness.spool.ledgerURL)) as? [String: Any]
        try expect(ledger?["clean_eos"] as? Bool == true,
                   "a fully acknowledged stop did not seal clean")
        try expect((ledger?["durable_sample_count"] as? NSNumber)?.uint64Value
                    == UInt64(5 * 640),
                   "the sealed ledger lost durable samples")
    }
}

// MARK: - M-34 residual, executed through the real seam

private func testMissingFinalAckRequiresRecoveryAndSealsUnclean() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(
            directory: directory, source: "system", streamEpoch: 3)
        let frame = Data(repeating: 0x44, count: 1_280)
        for _ in 0..<4 {
            harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 16_000)
        }
        try expect(waitUntil { harness.transport.sentBinaries.count == 4 },
                   "frames did not reach the transport")
        // The sidecar acknowledged frames 0..2 and never acknowledged the LAST
        // frame before the user pressed Stop. Until 2026-08-14 this exact shape
        // threw inside seal(cleanEOS:) and the audio_eos_ack path converted the
        // throw into fail(22) — a capture-failure surface on a normal Stop.
        for sequence in UInt64(0)..<3 {
            harness.transport.deliver(frameAckJSON(
                source: "system", streamEpoch: 3, sequence: sequence,
                sampleEnd: (sequence + 1) * 640))
        }
        harness.client.sendCaptureEOS()
        try expect(
            waitUntil {
                harness.transport.sentTexts.contains {
                    $0.contains("\"type\":\"audio_eos\"")
                }
            },
            "the client never transmitted audio_eos")
        harness.transport.deliver(
            """
            {"type":"audio_eos_ack","session_id":"\(testSessionID)","source":"system",\
            "final_sample_count":\(4 * 640)}
            """)
        try expect(!harness.client.awaitCleanEOS(timeoutSeconds: 5),
                   "a missing final frame ack reported clean graceful finish")
        try expect(harness.recorder.recorded == nil,
                   "a missing final ack still killed the helper: "
                   + "\(String(describing: harness.recorder.recorded))")
        let ledger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: harness.spool.ledgerURL)) as? [String: Any]
        try expect(ledger?["clean_eos"] as? Bool == false,
                   "an unacknowledged tail was sealed as canonically clean")
        try expect((ledger?["network_ack_anomalies"] as? [[String: Any]])?.count == 1,
                   "the unacknowledged tail left no ledger evidence")
        try expect((ledger?["durable_sample_count"] as? NSNumber)?.uint64Value
                    == UInt64(4 * 640),
                   "the unacknowledged tail cost durable samples")
        try expect(fileByteCount(harness.pcmURL) == 4 * 1_280,
                   "the unacknowledged tail changed the authoritative PCM")
    }
}

private func testSQLiteHWMStartedAckBindsSealedIndex() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 0)
        let recorder = "11111111-2222-3333-4444-555555555555"
        let lease = "22222222-3333-4444-5555-666666666666"
        harness.transport.deliver(
            """
            {"type":"capture_started_ack","session_id":"\(testSessionID)","source":"mic",\
            "stream_epoch":0,"sqlite_hwm_owner":{"recorder_incarnation":"\(recorder)",\
            "lease_incarnation":"\(lease)"}}
            """
        )
        try expect(harness.client.awaitCaptureStartedAck(timeoutSeconds: 1),
                   "owner-bound started ACK was not accepted")
        harness.client.sendCaptureFrame(pcm: Data(repeating: 0x22, count: 1_280),
                                        nativeSampleRate: 16_000)
        try expect(waitUntil { harness.transport.sentBinaries.count == 1 },
                   "owner-bound frame did not reach transport")
        harness.client.sealUncleanIfNeeded()
        let ledger = try JSONSerialization.jsonObject(with: Data(contentsOf: harness.spool.ledgerURL))
            as? [String: Any]
        let index = try Data(contentsOf: harness.spool.indexURL)
        let digest = SHA256.hash(data: index).map { String(format: "%02x", $0) }.joined()
        try expect(ledger?["sqlite_hwm_owner"] as? [String: String] == [
            "recorder_incarnation": recorder, "lease_incarnation": lease, "index_sha256": digest,
        ], "SQLite helper seal does not bind the admitted owner and exact index")
        try expect(ledger?["clean_eos"] as? Bool == false, "helper forged a clean EOS")
    }
}

private func testSQLiteHWMTransportFailureSealsBeforeFatal(
    sendFailure: Bool, failSeal: Bool = false, stallSeal: Bool = false
) throws {
    try withTemporaryClientRoot { directory in
        let sealEntered = DispatchSemaphore(value: 0)
        let releaseSeal = DispatchSemaphore(value: 0)
        defer { releaseSeal.signal() }
        let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 0) { point in
            if point == .writeLedger {
                if stallSeal {
                    sealEntered.signal()
                    releaseSeal.wait()
                }
                if failSeal || stallSeal { throw ClientTestFailure.failed("ledger fault") }
            }
        }
        let recorder = "11111111-2222-3333-4444-555555555555"
        let lease = "22222222-3333-4444-5555-666666666666"
        harness.transport.deliver(
            """
            {"type":"capture_started_ack","session_id":"\(testSessionID)","source":"mic",\
            "stream_epoch":0,"sqlite_hwm_owner":{"recorder_incarnation":"\(recorder)",\
            "lease_incarnation":"\(lease)"}}
            """)
        try expect(harness.client.awaitCaptureStartedAck(timeoutSeconds: 1), "owner ACK missing")
        let first = Data(repeating: 0x11, count: 1_280)
        let second = Data(repeating: 0x22, count: 1_280)
        harness.client.sendCaptureFrame(pcm: first, nativeSampleRate: 16_000)
        try expect(waitUntil { harness.transport.sentBinaries.count == 1 }, "first frame missing")
        harness.transport.deliver(frameAckJSON(source: "mic", streamEpoch: 0,
                                               sequence: 0, sampleEnd: 640))
        if sendFailure { harness.transport.failNextBinarySend() }
        harness.client.sendCaptureFrame(pcm: second, nativeSampleRate: 16_000)
        try expect(waitUntil { harness.transport.sentBinaries.count == 2 }, "second frame missing")
        if !sendFailure {
            DispatchQueue.global().async { harness.transport.failReceive() }
        }
        if stallSeal {
            try expect(sealEntered.wait(timeout: .now() + 2) == .success, "seal never reached the stall")
        }
        try expect(waitUntil({ harness.recorder.recorded != nil }, timeout: stallSeal ? 5 : 2),
                   "fatal exit missing")
        try expect(harness.recorder.recorded?.code == captureProtocolV3ExitTransportFailed
                    && harness.recorder.recorded?.reason == "capture-transport-failed",
                   "transport exit status changed")
        let pcm = try Data(contentsOf: harness.pcmURL)
        try expect(pcm == first + second, "failure altered spooled PCM")
        if failSeal || stallSeal {
            try expect(!FileManager.default.fileExists(atPath: harness.spool.ledgerURL.path),
                       "failed ledger write exposed incomplete authority")
            return
        }
        try expect(FileManager.default.fileExists(atPath: harness.spool.ledgerURL.path),
                   "transport failure reached fatal exit before publishing the owner ledger")
        let ledger = try JSONSerialization.jsonObject(with: Data(contentsOf: harness.spool.ledgerURL))
            as? [String: Any]
        let index = try Data(contentsOf: harness.spool.indexURL)
        let digest = SHA256.hash(data: index).map { String(format: "%02x", $0) }.joined()
        try expect(ledger?["sqlite_hwm_owner"] as? [String: String] == [
            "recorder_incarnation": recorder, "lease_incarnation": lease, "index_sha256": digest,
        ], "failure seal lost exact owner or index")
        try expect(ledger?["clean_eos"] as? Bool == false, "failure forged clean EOS")
        try expect((ledger?["network_acknowledged_sequence"] as? NSNumber)?.uint64Value == 0,
                   "failure changed acknowledged sequence")
        try expect((ledger?["network_emitted_sequence"] as? NSNumber)?.uint64Value == 2,
                   "failure lost attempted transport sequence")
    }
}

// Focused graceful-finish fixtures: tiny synthetic PCM, injected socket only.
private func testGracefulFinishTimeoutCannotReportClean() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 7)
        harness.client.sendCaptureFrame(pcm: Data(repeating: 0x77, count: 8), nativeSampleRate: 16_000)
        try expect(waitUntil { harness.transport.sentBinaries.count == 1 }, "synthetic frame absent")
        harness.client.sendCaptureEOS()
        try expect(!harness.client.awaitCleanEOS(timeoutSeconds: 0.01), "EOS timeout reported clean")
        let ledger = try JSONSerialization.jsonObject(with: Data(contentsOf: harness.spool.ledgerURL)) as? [String: Any]
        try expect(ledger?["clean_eos"] as? Bool == false, "timeout ledger must be unclean")
        try expect(fileByteCount(harness.pcmURL) == 8, "timeout changed retained PCM")
    }
}

private func testGracefulFinishSealFailureNeverAcknowledgesClean() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 8,
            faultInjector: { point in
                if point == .writeLedger { throw CaptureSpoolError.injected("finish ledger") }
            })
        harness.client.sendCaptureEOS()
        try expect(waitUntil { harness.transport.sentTexts.contains { $0.contains("\"type\":\"audio_eos\"") } }, "EOS absent")
        harness.transport.deliver("{\"type\":\"audio_eos_ack\",\"session_id\":\"\(testSessionID)\",\"source\":\"mic\",\"final_sample_count\":0}")
        try expect(waitUntil { harness.recorder.recorded != nil }, "seal fault not reported")
        try expect(harness.recorder.recorded?.code == captureProtocolV3ExitSpoolFailed, "wrong seal fault outcome")
        try expect(!harness.client.awaitEOSAck(timeoutSeconds: 0.01), "failed seal acknowledged")
        try expect(!harness.spool.cleanEOSSealed, "failed seal marked clean")
    }
}

private func testPrematureEOSAckCannotSealOrPreSignalStop() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 9)
        harness.transport.deliver("{\"type\":\"audio_eos_ack\",\"session_id\":\"\(testSessionID)\",\"source\":\"mic\",\"final_sample_count\":0}")
        // close is enqueued after the actual ACK handler on the same writer
        // queue. Its injected transport effect is a deterministic drain barrier,
        // not an arbitrary delay that could pass before the handler ran.
        harness.client.close()
        try expect(waitUntil({ harness.transport.isGoingAway }, timeout: 1), "writer drain barrier absent")
        try expect(!harness.client.awaitEOSAck(timeoutSeconds: 0.01), "premature ACK pre-signaled Stop")
        try expect(!harness.spool.cleanEOSSealed, "premature ACK sealed clean without emitted EOS")
    }
}

private func testOwnedStopEOSNonceCorrelation() throws {
    var previousNonce: String?
    for bytes in [0, 8] {
        try withTemporaryClientRoot { directory in
            let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 10,
                requireEOSNonce: true)
            if bytes > 0 {
                harness.client.sendCaptureFrame(pcm: Data(repeating: 0x11, count: bytes), nativeSampleRate: 16_000)
                try expect(waitUntil({ harness.transport.sentBinaries.count == 1 }, timeout: 1), "nonce fixture frame absent")
                harness.transport.deliver("{\"type\":\"audio_frame_ack\",\"session_id\":\"\(testSessionID)\",\"source\":\"mic\",\"stream_epoch\":10,\"sequence\":0,\"sample_end\":4}")
            }
            harness.client.sendCaptureEOS()
            try expect(waitUntil({ harness.transport.sentTexts.contains { $0.contains("\"type\":\"audio_eos\"") } }, timeout: 1), "nonce EOS absent")
            let raw = harness.transport.sentTexts.first { $0.contains("\"type\":\"audio_eos\"") }!
            let eos = try JSONSerialization.jsonObject(with: Data(raw.utf8)) as! [String: Any]
            guard let nonce = eos["eos_nonce"] as? String else { throw ClientTestFailure.failed("owned EOS omitted nonce") }
            try expect(UUID(uuidString: nonce)?.uuidString.lowercased() == nonce, "nonce is not canonical UUID")
            try expect(nonce != previousNonce, "nonce reused across connections")
            previousNonce = nonce
            let ack: [String: Any] = ["type": "audio_eos_ack", "session_id": testSessionID,
                "source": "mic", "final_sample_count": bytes / 2, "eos_nonce": nonce]
            harness.transport.deliver(String(data: try JSONSerialization.data(withJSONObject: ack), encoding: .utf8)!)
            try expect(harness.client.awaitCleanEOS(timeoutSeconds: 1), "correlated EOS did not seal")
            try expect(harness.spool.cleanEOSSealed, "correlated EOS missing clean ledger")
        }
    }
    for mutation in ["missing", "wrong", "replayed", "boolean_count", "fractional_count", "unknown_field"] {
        try withTemporaryClientRoot { directory in
            let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 11,
                requireEOSNonce: true)
            harness.client.sendCaptureEOS()
            try expect(waitUntil({ harness.transport.sentTexts.contains { $0.contains("\"type\":\"audio_eos\"") } }, timeout: 1), "negative nonce EOS absent")
            let raw = harness.transport.sentTexts.first { $0.contains("\"type\":\"audio_eos\"") }!
            let eos = try JSONSerialization.jsonObject(with: Data(raw.utf8)) as! [String: Any]
            var ack: [String: Any] = ["type": "audio_eos_ack", "session_id": testSessionID,
                "source": "mic", "final_sample_count": 0, "eos_nonce": eos["eos_nonce"]!]
            switch mutation {
            case "missing": ack.removeValue(forKey: "eos_nonce")
            case "wrong": ack["eos_nonce"] = "malformed"
            case "replayed": ack["eos_nonce"] = previousNonce!
            case "boolean_count": ack["final_sample_count"] = false
            case "unknown_field": ack["unknown_authority"] = 1
            default: ack["final_sample_count"] = 0.5
            }
            harness.transport.deliver(String(data: try JSONSerialization.data(withJSONObject: ack), encoding: .utf8)!)
            harness.client.close()
            try expect(waitUntil({ harness.transport.isGoingAway }, timeout: 1), "negative ACK drain barrier absent")
            try expect(!harness.client.awaitEOSAck(timeoutSeconds: 0.01), "invalid/replayed ACK signaled clean Stop")
            try expect(!harness.spool.cleanEOSSealed, "invalid/replayed ACK sealed ledger")
        }
    }
}

private func testOwnedStopPrestartRetirementIsNotCleanEOS() throws {
    for state in ["empty", "authorized", "started", "nonempty"] {
        try withTemporaryClientRoot { directory in
            let harness = try ClientHarness.make(directory: directory, source: "mic", streamEpoch: 12,
                requireEOSNonce: true, announceStarted: state == "started")
            if state == "authorized" {
                harness.transport.deliver("{\"type\":\"capture_start\",\"session_id\":\"\(testSessionID)\"}")
                try expect(harness.client.awaitCaptureStart(timeoutSeconds: 1), "authorization fixture absent")
            }
            if state == "nonempty" {
                harness.client.sendCaptureFrame(pcm: Data(repeating: 0x33, count: 4), nativeSampleRate: 16_000)
            }
            try expect(harness.client.cancelBeforeAuthorizedStart() == (state == "empty"),
                "prestart retirement admitted active/nonempty state or refused empty cancellation")
            if state == "empty" {
                harness.transport.deliver("{\"type\":\"capture_start\",\"session_id\":\"\(testSessionID)\"}")
                try expect(!harness.client.awaitCaptureStart(timeoutSeconds: 0.01), "authorization raced past cancellation")
            }
            try expect(!harness.spool.cleanEOSSealed, "prestart disposition claimed clean EOS")
            try expect(!harness.client.awaitEOSAck(timeoutSeconds: 0.01), "prestart disposition signaled EOS ACK")
            try expect(!harness.transport.sentTexts.contains { $0.contains("\"type\":\"audio_eos\"") }, "prestart disposition fabricated EOS")
        }
    }
}

// MARK: - M-35: the cross-queue open flag, executed

private func testAClosedTransportFailsClosedBeforeSpooling() throws {
    try withTemporaryClientRoot { directory in
        let harness = try ClientHarness.make(
            directory: directory, source: "mic", streamEpoch: 5)
        let frame = Data(repeating: 0x55, count: 1_280)
        harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 16_000)
        try expect(waitUntil { harness.transport.sentBinaries.count == 1 },
                   "the first frame did not reach the transport")
        harness.client.close()
        try expect(waitUntil { harness.transport.isGoingAway },
                   "close() never reached the transport")
        // `open` is cleared on the writer queue immediately after the cancel;
        // give that same block time to retire before probing the guard.
        Thread.sleep(forTimeInterval: 0.2)

        let durableBefore = fileByteCount(harness.pcmURL)
        let attempted = TestFlag()
        let thread = Thread {
            attempted.set()
            harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 16_000)
        }
        thread.start()
        try expect(waitUntil { attempted.isSet }, "probe thread never ran")
        try expect(
            waitUntil { harness.recorder.recorded != nil },
            "a send on a closed transport was accepted instead of failing closed")
        let fatal = harness.recorder.recorded!
        try expect(fatal.code == captureProtocolV3ExitTransportFailed
                    && fatal.reason == "capture-transport-failed",
                   "closed-transport send failed with the wrong contract: \(fatal)")
        // Fail-closed means it never reached the spool either.
        Thread.sleep(forTimeInterval: 0.1)
        try expect(fileByteCount(harness.pcmURL) == durableBefore,
                   "a frame rejected by the open guard still mutated the spool")
    }
}

// MARK: - M-09 caveat: the fsync stall, driven through the real client

/// The 10 s end of M-09's preregistered 1.5–10 s disk-stall window, driven
/// through `WSClient.sendCaptureFrame` — the actual assembled producer/gate/
/// writer triangle — instead of a re-implementation of it. A real 40 ms
/// producer keeps calling the client while the first spool checkpoint spends
/// ten seconds inside fsync.
private func testTenSecondFsyncStallNeverExhaustsTheRealClientAdmission() throws {
    try withTemporaryClientRoot { directory in
        let stateLock = NSLock()
        var delayedCheckpoint = false
        var stallActive = false
        var producedAtStallStart = 0
        var producedAtStallEnd = 0
        var produced = 0
        let frameCount = 320
        let delayPerSyncSeconds = 5.0

        let harness = try ClientHarness.make(
            directory: directory, source: "system", streamEpoch: 6,
            faultInjector: { point in
                if point == .syncPCM {
                    stateLock.lock()
                    let shouldDelay = !delayedCheckpoint
                    if shouldDelay {
                        delayedCheckpoint = true
                        stallActive = true
                        producedAtStallStart = produced
                    }
                    stateLock.unlock()
                    if shouldDelay { Thread.sleep(forTimeInterval: delayPerSyncSeconds) }
                } else if point == .syncIndex {
                    stateLock.lock()
                    let shouldDelay = stallActive
                    stateLock.unlock()
                    if shouldDelay {
                        Thread.sleep(forTimeInterval: delayPerSyncSeconds)
                        stateLock.lock()
                        producedAtStallEnd = produced
                        stallActive = false
                        stateLock.unlock()
                    }
                }
            })
        let frame = Data(repeating: 0x66, count: 1_280) // 640 samples = 40 ms
        for _ in 0..<frameCount {
            harness.client.sendCaptureFrame(pcm: frame, nativeSampleRate: 16_000)
            stateLock.lock()
            produced += 1
            stateLock.unlock()
            Thread.sleep(forTimeInterval: 0.04)
        }
        try expect(
            waitUntil({ harness.spool.frameCount == UInt64(frameCount) }, timeout: 60),
            "the real client did not drain every frame to the spool "
            + "(saw \(harness.spool.frameCount))")

        stateLock.lock()
        let sawStall = delayedCheckpoint
        let admittedDuringStall = producedAtStallEnd - producedAtStallStart
        stateLock.unlock()
        try expect(sawStall, "the checkpoint delay seam was never exercised")
        try expect(admittedDuringStall >= Int(10.0 / 0.04 * 0.8),
                   "the 40 ms producer did not keep calling the client during "
                   + "the ten-second fsync stall (only \(admittedDuringStall))")
        // The whole point: a ten-second disk stall must not become fail(22).
        try expect(harness.recorder.recorded == nil,
                   "a ten-second fsync stall killed the helper: "
                   + "\(String(describing: harness.recorder.recorded))")
        try expect(harness.spool.sampleCount == UInt64(frameCount * 640),
                   "the fsync stall cost canonical samples")
        try expect(fileByteCount(harness.pcmURL) == frameCount * 1_280,
                   "the fsync stall changed the authoritative PCM byte count")
        // The bounded transport queue is ALLOWED to shed while the writer is
        // wedged — that is what keeps the callback alive — but the shed must be
        // declared, never silent, and it must never touch the spool above.
        let transmitted = harness.transport.sentBinaries
        try expect(transmitted.count <= frameCount,
                   "the transport invented frames")
        for (index, observation) in transmitted.enumerated() {
            try expect(observation.envelope.sequence == UInt64(index),
                       "transport sequence is not contiguous across a stall")
            let requiredBytes = Int(
                observation.envelope.startSample
                    + UInt64(observation.envelope.frameCount)) * 2
            try expect(observation.durableBytesAtSend >= requiredBytes,
                       "a frame outran its durable write during the stall")
        }
        if transmitted.count < frameCount {
            let gaps = transmitted.filter {
                $0.envelope.flags & captureProtocolV3FlagDiscontinuity != 0
            }
            try expect(!gaps.isEmpty,
                       "transport shedding during the stall was never declared "
                       + "as a discontinuity")
        }
    }
}

// MARK: - M-32: the helper main-thread park actually services run-loop sources

/// `NSWorkspace.willSleepNotification` reaches a process over a mach-port
/// run-loop source. Under the `dispatchMain()` this replaced, a `Timer` on
/// `RunLoop.main` never fires (measured) — which is why the sleep observer both
/// helpers register was inert. This asserts the park services a real main
/// run-loop source AND the main dispatch queue AND the observer block.
private func testHelperMainThreadParkServicesRunLoopAndMainQueue() throws {
    let timerFired = TestFlag()
    let mainQueueRan = TestFlag()
    let sleepObserverRan = TestFlag()

    let timer = Timer(timeInterval: 0.05, repeats: false) { _ in timerFired.set() }
    RunLoop.main.add(timer, forMode: .default)
    DispatchQueue.main.async { mainQueueRan.set() }
    let observer = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.willSleepNotification, object: nil, queue: .main
    ) { _ in sleepObserverRan.set() }
    defer { NSWorkspace.shared.notificationCenter.removeObserver(observer) }
    DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) {
        NSWorkspace.shared.notificationCenter.post(
            name: NSWorkspace.willSleepNotification, object: nil)
    }

    let deadline = Date(timeIntervalSinceNow: 10)
    captureServiceMainThread(sliceSeconds: 0.02) {
        (timerFired.isSet && mainQueueRan.isSet && sleepObserverRan.isSet)
            || Date() >= deadline
    }
    try expect(timerFired.isSet,
               "the helper main-thread park never serviced a main RUN LOOP "
               + "source — the sleep observer would be inert again")
    try expect(mainQueueRan.isSet,
               "the helper main-thread park stopped servicing the main "
               + "dispatch queue (SIGTERM shutdown runs there)")
    try expect(sleepObserverRan.isSet,
               "the sleep observer block never ran on the parked main thread")
}

@main
struct CaptureWSClientTests {
    static func main() throws {
        if CommandLine.arguments.contains("--sqlite-hwm-spool-contract") {
            try testSQLiteHWMStartedAckBindsSealedIndex()
            try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: true)
            try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: false)
            try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: false, failSeal: true)
            try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: false, stallSeal: true)
            print("SQLite HWM owner-bound spool contract passed")
            return
        }
        if CommandLine.arguments.contains("--owned-stop-prestart-contract") {
            try testOwnedStopPrestartRetirementIsNotCleanEOS()
            print("owned Stop prestart retirement contract passed")
            return
        }
        if CommandLine.arguments.contains("--owned-stop-nonce-contract") {
            try testPrematureEOSAckCannotSealOrPreSignalStop()
            try testOwnedStopEOSNonceCorrelation()
            print("owned Stop nonce correlation contract passed")
            return
        }
        if CommandLine.arguments.contains("--owned-stop-ack-contract") {
            try testPrematureEOSAckCannotSealOrPreSignalStop()
            print("premature EOS ACK contract passed")
            return
        }
        if CommandLine.arguments.contains("--graceful-finish-contract") {
            try testAcknowledgedStopSealsTheLedgerClean()
            try testMissingFinalAckRequiresRecoveryAndSealsUnclean()
            try testGracefulFinishTimeoutCannotReportClean()
            try testGracefulFinishSealFailureNeverAcknowledgesClean()
            print("capture graceful finish contract passed")
            return
        }
        try testDurableAppendPrecedesTransportAdmission()
        try testConcurrentProducersKeepTheSpoolAuthoritative()
        try testSQLiteHWMStartedAckBindsSealedIndex()
        try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: true)
        try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: false)
        try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: false, failSeal: true)
        try testSQLiteHWMTransportFailureSealsBeforeFatal(sendFailure: false, stallSeal: true)
        try testAcknowledgedStopSealsTheLedgerClean()
        try testMissingFinalAckRequiresRecoveryAndSealsUnclean()
        try testGracefulFinishTimeoutCannotReportClean()
        try testGracefulFinishSealFailureNeverAcknowledgesClean()
        try testAClosedTransportFailsClosedBeforeSpooling()
        try testTenSecondFsyncStallNeverExhaustsTheRealClientAdmission()
        // Parks the main thread; must stay last.
        try testHelperMainThreadParkServicesRunLoopAndMainQueue()
        print("capture ws client tests passed")
    }
}
