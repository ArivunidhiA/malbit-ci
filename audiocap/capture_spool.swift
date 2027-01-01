import Foundation
import CryptoKit
import Darwin

let captureSpoolPathOption = "--spool-path"
let captureSpoolIndexRecordBytes: UInt16 = 48
private let captureSpoolIndexMagic = Data([0x4d, 0x53, 0x46, 0x31]) // MSF1
private let captureSpoolSyncSamples: UInt64 = 16_000

enum CaptureSpoolError: Error, CustomStringConvertible {
    case invalid(String)
    case io(String, Int32)
    case injected(String)

    var description: String {
        switch self {
        case .invalid(let reason): return reason
        case .io(let operation, let code): return "\(operation) failed (errno=\(code))"
        case .injected(let operation): return "injected \(operation) failure"
        }
    }
}

enum CaptureSpoolFaultPoint: String {
    case createPCM
    case createIndex
    case writePCM
    case writeIndex
    case syncPCM
    case syncIndex
    case writeLedger
    case renameLedger
}

struct CaptureSpoolRecord: Equatable {
    let recordIndex: UInt64
    let startSample: UInt64
    let captureTime100ns: UInt64
    let nativeSampleRate: UInt32
    let frameCount: UInt32
    let pcmOffset: UInt64
}

/// One place where the acknowledgement ledger did not line up with the frames
/// this helper actually emitted.
///
/// The two fields are always ordered `expectedSequence <= observedSequence`
/// and `priorSampleEnd <= observedSampleEnd`, which is what
/// `sidecar/helper_spool.py::_validate_network_ack_anomalies` enforces:
///   * MID-STREAM forward jump — `expected` is the next sequence this spool
///     expected to see acknowledged, `observed` is the newer sequence the
///     sidecar actually acknowledged, so the pair brackets the skipped acks.
///   * AT SEAL, a SHORT final acknowledgement — `expected` is how far the ack
///     ledger reached, `observed` is the sequence the transport really emitted
///     through, so the pair brackets the acks that never arrived before stop.
/// Either way the bracket is the uncertainty, and any anomaly at all forces
/// `clean_eos=false` so the ledger can never overstate canonical PCM.
struct CaptureAcknowledgementAnomaly: Equatable {
    let expectedSequence: UInt64
    let observedSequence: UInt64
    let priorSampleEnd: UInt64
    let observedSampleEnd: UInt64
    let disposition: CaptureFrameAckDisposition
}

private func spoolAppendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
    var little = value.littleEndian
    withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
}

private func spoolWriteAll(
    _ descriptor: Int32,
    _ data: Data,
    operation: String
) throws {
    try data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return }
        var offset = 0
        while offset < raw.count {
            let written = Darwin.write(
                descriptor, base.advanced(by: offset), raw.count - offset)
            if written < 0 {
                if errno == EINTR { continue }
                throw CaptureSpoolError.io(operation, errno)
            }
            if written == 0 {
                throw CaptureSpoolError.invalid("\(operation) made no progress")
            }
            offset += written
        }
    }
}

private func spoolOpenExclusive(_ path: String, operation: String) throws -> Int32 {
    let descriptor = Darwin.open(
        path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o600)
    guard descriptor >= 0 else { throw CaptureSpoolError.io(operation, errno) }
    return descriptor
}

private func spoolSync(_ descriptor: Int32, operation: String) throws {
    while Darwin.fsync(descriptor) != 0 {
        if errno == EINTR { continue }
        throw CaptureSpoolError.io(operation, errno)
    }
}

private func spoolSyncDirectory(_ path: URL) throws {
    let descriptor = Darwin.open(path.path, O_RDONLY | O_CLOEXEC)
    guard descriptor >= 0 else {
        throw CaptureSpoolError.io("open spool directory", errno)
    }
    defer { Darwin.close(descriptor) }
    try spoolSync(descriptor, operation: "sync spool directory")
}

/// Append-only, helper-local authority for converted 16 kHz mono s16le PCM.
///
/// One instance belongs to one immutable session/source/epoch and is confined
/// to the helper's serial WebSocket writer queue. ``append`` completes before
/// the corresponding chunk may enter ``CaptureSendQueue``. The OS callback
/// never calls this object directly.
final class CaptureAudioSpool {
    let pcmURL: URL
    let indexURL: URL
    let ledgerURL: URL
    let source: String
    let sessionID: String
    let streamEpoch: UInt64

    private var pcmDescriptor: Int32 = -1
    private var indexDescriptor: Int32 = -1
    private var hasher = SHA256()
    private var indexHasher = SHA256()
    private var sqliteHWMOwner: (recorder: String, lease: String)?
    private var checkpoints: [[String: Any]] = []
    private var samplesSinceSync: UInt64 = 0
    private(set) var sampleCount: UInt64 = 0
    private(set) var byteCount: UInt64 = 0
    private(set) var frameCount: UInt64 = 0
    private(set) var firstCaptureTime100ns: UInt64?
    private(set) var lastCaptureTime100ns: UInt64?
    private(set) var acknowledgedSequence: UInt64?
    private(set) var acknowledgedSampleEnd: UInt64 = 0
    private(set) var acknowledgementAnomalies: [CaptureAcknowledgementAnomaly] = []
    /// Set by ``seal`` when the emitted stream was never acknowledged through
    /// its final frame. Forces an unclean ledger on its own, because the
    /// sample-range half of that shortfall has no legal anomaly encoding.
    private(set) var unacknowledgedTailAtSeal = false
    /// True only after a canonically clean ledger was successfully published.
    private(set) var cleanEOSSealed = false
    private var sealed = false
    private let faultInjector: ((CaptureSpoolFaultPoint) throws -> Void)?
    private let writer: (Int32, Data, String) throws -> Void

    init(
        path: String,
        source: String,
        sessionID: String,
        streamEpoch: UInt64,
        faultInjector: ((CaptureSpoolFaultPoint) throws -> Void)? = nil,
        writer: ((Int32, Data, String) throws -> Void)? = nil
    ) throws {
        guard source == "mic" || source == "system" else {
            throw CaptureSpoolError.invalid("invalid capture spool source")
        }
        guard UUID(uuidString: sessionID) != nil else {
            throw CaptureSpoolError.invalid("invalid capture spool session ID")
        }
        let url = URL(fileURLWithPath: path).standardizedFileURL
        let expectedName = "\(source)-epoch-\(streamEpoch).pcm"
        guard url.lastPathComponent == expectedName,
              url.deletingLastPathComponent().lastPathComponent == "helper-spool",
              url.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
                == sessionID
        else {
            throw CaptureSpoolError.invalid("capture spool path is not session-confined")
        }
        var parentInfo = stat()
        guard lstat(url.deletingLastPathComponent().path, &parentInfo) == 0,
              (parentInfo.st_mode & S_IFMT) == S_IFDIR
        else {
            throw CaptureSpoolError.invalid("capture spool directory is missing or unsafe")
        }

        self.pcmURL = url
        self.indexURL = URL(fileURLWithPath: path + ".frames")
        self.ledgerURL = URL(fileURLWithPath: path + ".ledger.json")
        self.source = source
        self.sessionID = sessionID
        self.streamEpoch = streamEpoch
        self.faultInjector = faultInjector
        self.writer = writer ?? spoolWriteAll

        try faultInjector?(.createPCM)
        pcmDescriptor = try spoolOpenExclusive(url.path, operation: "create PCM spool")
        do {
            try faultInjector?(.createIndex)
            indexDescriptor = try spoolOpenExclusive(
                indexURL.path, operation: "create frame-index spool")
            try spoolSyncDirectory(url.deletingLastPathComponent())
        } catch {
            Darwin.close(pcmDescriptor)
            pcmDescriptor = -1
            throw error
        }
    }

    deinit {
        if pcmDescriptor >= 0 { Darwin.close(pcmDescriptor) }
        if indexDescriptor >= 0 { Darwin.close(indexDescriptor) }
    }

    static func fromArguments(
        source: String,
        sessionID: String,
        streamEpoch: UInt64,
        required: Bool,
        arguments: [String] = CommandLine.arguments
    ) throws -> CaptureAudioSpool? {
        guard let option = arguments.firstIndex(of: captureSpoolPathOption),
              arguments.indices.contains(option + 1),
              !arguments[option + 1].isEmpty
        else {
            if required {
                throw CaptureSpoolError.invalid("capture spool path is required")
            }
            return nil
        }
        return try CaptureAudioSpool(
            path: arguments[option + 1], source: source, sessionID: sessionID,
            streamEpoch: streamEpoch)
    }

    /// Persist one complete converted chunk. PCM is written first; its fixed
    /// metadata record is appended only after the PCM write succeeds. A crash
    /// between the two leaves an explicit unindexed PCM tail for recovery.
    func bindSQLiteHWMOwner(recorder: String, lease: String) throws {
        guard !sealed,
              UUID(uuidString: recorder)?.uuidString.lowercased() == recorder,
              UUID(uuidString: lease)?.uuidString.lowercased() == lease,
              sqliteHWMOwner.map({ $0.recorder == recorder && $0.lease == lease }) ?? true
        else { throw CaptureSpoolError.invalid("invalid SQLite HWM spool owner") }
        sqliteHWMOwner = (recorder, lease)
    }

    func append(
        pcm: Data,
        nativeSampleRate: UInt32,
        captureTime100ns: UInt64,
        startSample: UInt64
    ) throws -> CaptureSpoolRecord {
        guard !sealed else { throw CaptureSpoolError.invalid("capture spool is sealed") }
        guard !pcm.isEmpty, pcm.count.isMultiple(of: 2) else {
            throw CaptureSpoolError.invalid("capture spool requires non-empty s16le PCM")
        }
        let samples = UInt64(pcm.count / 2)
        guard samples <= UInt64(captureProtocolV3MaxFrameCount),
              captureProtocolV3MinNativeSampleRate...captureProtocolV3MaxNativeSampleRate
                ~= nativeSampleRate
        else {
            throw CaptureSpoolError.invalid("capture spool frame is outside protocol limits")
        }
        guard startSample == sampleCount else {
            throw CaptureSpoolError.invalid("capture spool sample coordinate is not contiguous")
        }

        let record = CaptureSpoolRecord(
            recordIndex: frameCount,
            startSample: startSample,
            captureTime100ns: captureTime100ns,
            nativeSampleRate: nativeSampleRate,
            frameCount: UInt32(samples),
            pcmOffset: byteCount)

        var index = Data()
        index.reserveCapacity(Int(captureSpoolIndexRecordBytes))
        index.append(captureSpoolIndexMagic)
        spoolAppendLE(UInt16(1), to: &index)
        spoolAppendLE(captureSpoolIndexRecordBytes, to: &index)
        spoolAppendLE(record.recordIndex, to: &index)
        spoolAppendLE(record.startSample, to: &index)
        spoolAppendLE(record.captureTime100ns, to: &index)
        spoolAppendLE(record.nativeSampleRate, to: &index)
        spoolAppendLE(record.frameCount, to: &index)
        spoolAppendLE(record.pcmOffset, to: &index)
        guard index.count == Int(captureSpoolIndexRecordBytes) else {
            throw CaptureSpoolError.invalid("capture spool index record size drifted")
        }
        try faultInjector?(.writePCM)
        try writer(pcmDescriptor, pcm, "append PCM spool")
        try faultInjector?(.writeIndex)
        try writer(indexDescriptor, index, "append frame-index spool")

        hasher.update(data: pcm)
        indexHasher.update(data: index)
        byteCount += UInt64(pcm.count)
        sampleCount += samples
        frameCount += 1
        samplesSinceSync += samples
        firstCaptureTime100ns = firstCaptureTime100ns ?? captureTime100ns
        lastCaptureTime100ns = captureTime100ns
        if samplesSinceSync >= captureSpoolSyncSamples {
            try synchronizeCheckpoint()
        }
        return record
    }

    func synchronizeAtEOS() throws {
        guard !sealed else { return }
        try synchronizeCheckpoint(force: true)
    }

    func acknowledge(
        throughSequence: UInt64,
        throughSampleEnd: UInt64,
        disposition: CaptureFrameAckDisposition = .canonical
    ) throws {
        guard throughSampleEnd >= acknowledgedSampleEnd,
              throughSampleEnd <= sampleCount
        else {
            throw CaptureSpoolError.invalid("capture acknowledgement sample range regressed")
        }

        let expectedSequence: UInt64
        if let prior = acknowledgedSequence {
            guard prior < UInt64.max else {
                throw CaptureSpoolError.invalid("capture acknowledgement sequence exhausted")
            }
            expectedSequence = prior + 1
            guard throughSequence >= expectedSequence else {
                throw CaptureSpoolError.invalid(
                    "capture acknowledgement sequence replayed or regressed")
            }
        } else {
            expectedSequence = 0
        }

        // A forward jump means one or more acknowledgements were skipped.
        // Accept the newer transport observation so a single lost/skipped ack
        // cannot execute the helper, but retain an explicit anomaly.  A
        // legitimate stale-session/epoch drop is likewise non-canonical even
        // when its sequence is contiguous. Either case prevents `clean_eos`
        // below, so the highest observed ack never overstates canonical PCM.
        let anomalous = throughSequence > expectedSequence || !disposition.isCanonical
        if anomalous {
            acknowledgementAnomalies.append(CaptureAcknowledgementAnomaly(
                expectedSequence: expectedSequence,
                observedSequence: throughSequence,
                priorSampleEnd: acknowledgedSampleEnd,
                observedSampleEnd: throughSampleEnd,
                disposition: disposition))
        }
        acknowledgedSequence = throughSequence
        acknowledgedSampleEnd = throughSampleEnd
    }

    func seal(
        networkEmittedSequence: UInt64,
        networkEmittedSampleEnd: UInt64,
        networkDroppedChunks: UInt64,
        cleanEOS: Bool
    ) throws {
        guard !sealed else { return }
        guard networkEmittedSampleEnd <= sampleCount else {
            throw CaptureSpoolError.invalid("network sample range exceeds capture spool")
        }
        if cleanEOS, networkEmittedSequence > 0 {
            // A SHORT final acknowledgement — the sidecar never acked the last
            // frame(s) before stop — must be exactly as survivable here as a
            // skipped ack is mid-stream (see `acknowledge` above). Before this,
            // one missed ack at seal time threw, and the audio_eos_ack path in
            // capture_ws_client.swift turned that throw into fail(22): a normal
            // Stop surfaced as a capture failure even though every sample was
            // durable. It is ledgered as an anomaly instead, which forces
            // `clean_eos=false` below, so nothing that did not reach canonical
            // PCM is ever reported as acknowledged.
            let acknowledgedThrough = acknowledgedSequence.map { $0 + 1 } ?? 0
            // The opposite direction stays fatal: an acknowledgement that runs
            // PAST what this helper emitted is the sidecar claiming a canonical
            // write that never happened, which no ledger may absorb.
            guard acknowledgedThrough <= networkEmittedSequence,
                  acknowledgedSampleEnd <= networkEmittedSampleEnd
            else {
                throw CaptureSpoolError.invalid(
                    "capture acknowledgement exceeds the emitted audio frames")
            }
            if acknowledgedThrough < networkEmittedSequence {
                acknowledgementAnomalies.append(CaptureAcknowledgementAnomaly(
                    expectedSequence: acknowledgedThrough,
                    observedSequence: networkEmittedSequence,
                    priorSampleEnd: acknowledgedSampleEnd,
                    observedSampleEnd: networkEmittedSampleEnd,
                    disposition: .canonical))
            }
            // A short acknowledged SAMPLE range with a complete sequence has no
            // legal anomaly encoding (the validator rejects an anomaly whose
            // sequence bracket is empty), but it is still an unacknowledged
            // tail. Record it as unclean directly; the ledger already carries
            // both `network_acknowledged_sample_end` and
            // `network_emitted_sample_end` as the machine-readable evidence.
            unacknowledgedTailAtSeal =
                acknowledgedThrough != networkEmittedSequence
                || acknowledgedSampleEnd != networkEmittedSampleEnd
        }
        let canonicallyCleanEOS =
            cleanEOS && acknowledgementAnomalies.isEmpty && !unacknowledgedTailAtSeal
        try synchronizeCheckpoint(force: true)
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        var payload: [String: Any] = [
            "schema_version": 1,
            "session_id": sessionID,
            "source": source,
            "stream_epoch": NSNumber(value: streamEpoch),
            "format": ["pcm": "s16le", "sample_rate": 16_000, "channels": 1],
            "durable_sample_count": NSNumber(value: sampleCount),
            "durable_byte_count": NSNumber(value: byteCount),
            "frame_count": NSNumber(value: frameCount),
            "first_capture_time_100ns": firstCaptureTime100ns.map(NSNumber.init(value:))
                ?? NSNull(),
            "last_capture_time_100ns": lastCaptureTime100ns.map(NSNumber.init(value:))
                ?? NSNull(),
            "checkpoints": checkpoints,
            "network_emitted_sequence": NSNumber(value: networkEmittedSequence),
            "network_emitted_sample_end": NSNumber(value: networkEmittedSampleEnd),
            "network_dropped_chunks": NSNumber(value: networkDroppedChunks),
            "network_acknowledged_sequence": acknowledgedSequence.map(NSNumber.init(value:))
                ?? NSNull(),
            "network_acknowledged_sample_end": NSNumber(value: acknowledgedSampleEnd),
            "network_ack_anomalies": acknowledgementAnomalies.map { anomaly in
                [
                    "expected_sequence": NSNumber(value: anomaly.expectedSequence),
                    "observed_sequence": NSNumber(value: anomaly.observedSequence),
                    "prior_sample_end": NSNumber(value: anomaly.priorSampleEnd),
                    "observed_sample_end": NSNumber(value: anomaly.observedSampleEnd),
                    "disposition": anomaly.disposition.rawValue,
                ] as [String: Any]
            },
            "clean_eos": canonicallyCleanEOS,
            "sha256": digest,
        ]
        if let owner = sqliteHWMOwner {
            payload["sqlite_hwm_owner"] = [
                "recorder_incarnation": owner.recorder,
                "lease_incarnation": owner.lease,
                "index_sha256": indexHasher.finalize().map { String(format: "%02x", $0) }.joined(),
            ]
        }
        let body = try JSONSerialization.data(
            withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
        let temporary = ledgerURL.deletingLastPathComponent().appendingPathComponent(
            ".\(ledgerURL.lastPathComponent).\(UUID().uuidString).tmp")
        try faultInjector?(.writeLedger)
        let descriptor = try spoolOpenExclusive(
            temporary.path, operation: "create capture spool ledger")
        do {
            try writer(descriptor, body, "write capture spool ledger")
            try writer(descriptor, Data([0x0a]), "finish capture spool ledger")
            try spoolSync(descriptor, operation: "sync capture spool ledger")
        } catch {
            Darwin.close(descriptor)
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
        Darwin.close(descriptor)
        guard !FileManager.default.fileExists(atPath: ledgerURL.path) else {
            try? FileManager.default.removeItem(at: temporary)
            throw CaptureSpoolError.invalid("capture spool ledger already exists")
        }
        do {
            try faultInjector?(.renameLedger)
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
        // Hard-link publication is the POSIX no-replace primitive available on
        // the deployment floor: unlike rename(2), it can never overwrite an
        // existing epoch ledger between an existence check and publication.
        guard Darwin.link(temporary.path, ledgerURL.path) == 0 else {
            let code = errno
            try? FileManager.default.removeItem(at: temporary)
            throw CaptureSpoolError.io("seal capture spool ledger", code)
        }
        guard Darwin.unlink(temporary.path) == 0 else {
            throw CaptureSpoolError.io("remove capture spool ledger temporary", errno)
        }
        try spoolSyncDirectory(ledgerURL.deletingLastPathComponent())
        sealed = true
        cleanEOSSealed = canonicallyCleanEOS
    }

    private func synchronizeCheckpoint(force: Bool = false) throws {
        guard force || samplesSinceSync >= captureSpoolSyncSamples else { return }
        try faultInjector?(.syncPCM)
        try spoolSync(pcmDescriptor, operation: "sync PCM spool")
        try faultInjector?(.syncIndex)
        try spoolSync(indexDescriptor, operation: "sync frame-index spool")
        let checkpoint: [String: Any] = [
            "durable_sample_count": NSNumber(value: sampleCount),
            "durable_byte_count": NSNumber(value: byteCount),
            "frame_count": NSNumber(value: frameCount),
            "capture_time_100ns": lastCaptureTime100ns.map(NSNumber.init(value:))
                ?? NSNull(),
        ]
        checkpoints.append(checkpoint)
        samplesSinceSync = 0
    }
}
