import Foundation
import CryptoKit
import Darwin

private let testSessionID = "123e4567-e89b-12d3-a456-426614174000"

private enum SpoolTestFailure: Error {
    case failed(String)
}

private func expect(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    if !condition() { throw SpoolTestFailure.failed(message) }
}

private func expectThrow(_ operation: () throws -> Void, contains needle: String) throws {
    do {
        try operation()
        throw SpoolTestFailure.failed("expected failure containing \(needle)")
    } catch let error as SpoolTestFailure {
        throw error
    } catch {
        try expect(String(describing: error).contains(needle),
                   "unexpected error: \(error)")
    }
}

private func writeAllForTest(_ descriptor: Int32, _ data: Data, _ operation: String) throws {
    try data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return }
        var offset = 0
        while offset < raw.count {
            let count = Darwin.write(descriptor, base.advanced(by: offset), raw.count - offset)
            if count < 0 { throw CaptureSpoolError.io(operation, errno) }
            if count == 0 { throw CaptureSpoolError.invalid("test writer stalled") }
            offset += count
        }
    }
}

private func withTemporarySpoolRoot(_ body: (URL) throws -> Void) throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(
        "malbit-capture-spool-test-\(UUID().uuidString)", isDirectory: true)
    let directory = root.appendingPathComponent(testSessionID, isDirectory: true)
        .appendingPathComponent("helper-spool", isDirectory: true)
    try FileManager.default.createDirectory(
        at: directory, withIntermediateDirectories: true,
        attributes: [.posixPermissions: 0o700])
    defer { try? FileManager.default.removeItem(at: root) }
    try body(directory)
}

private func pcm(_ values: [Int16]) -> Data {
    var data = Data()
    data.reserveCapacity(values.count * 2)
    for value in values {
        var little = value.littleEndian
        Swift.withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
    }
    return data
}

// MARK: - Cross-language fixture writer (M-64)

private let fixtureCases: [(name: String, sessionID: String)] = [
    ("clean_epoch", "11111111-1111-4111-8111-111111111111"),
    ("torn_tail", "22222222-2222-4222-8222-222222222222"),
    ("transport_gap", "33333333-3333-4333-8333-333333333333"),
    ("cross_epoch", "44444444-4444-4444-8444-444444444444"),
]

private func fixtureHex(_ data: Data) -> String {
    data.map { String(format: "%02x", $0) }.joined()
}

private func fixtureSHA256(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func fixtureFileEnvelope(_ path: URL) throws -> [String: Any] {
    let data = try Data(contentsOf: path)
    return [
        "path": path.lastPathComponent,
        "encoding": "hex",
        "byte_count": NSNumber(value: data.count),
        "sha256": fixtureSHA256(data),
        "bytes": fixtureHex(data),
    ]
}

private func appendFixtureChunks(
    _ chunks: [[Int16]],
    to spool: CaptureAudioSpool,
    captureTimeBase: UInt64
) throws {
    var startSample: UInt64 = 0
    for (index, values) in chunks.enumerated() {
        let payload = pcm(values)
        _ = try spool.append(
            pcm: payload,
            nativeSampleRate: 16_000,
            captureTime100ns: captureTimeBase + UInt64(index) * 400_000,
            startSample: startSample)
        startSample += UInt64(values.count)
    }
}

private func sealFixtureClean(_ spool: CaptureAudioSpool) throws {
    for index in UInt64(0)..<spool.frameCount {
        let sampleEnd = (index + 1) * 2
        try spool.acknowledge(
            throughSequence: index,
            throughSampleEnd: min(sampleEnd, spool.sampleCount))
    }
    try spool.seal(
        networkEmittedSequence: spool.frameCount,
        networkEmittedSampleEnd: spool.sampleCount,
        networkDroppedChunks: 0,
        cleanEOS: true)
}

private func writeSwiftSpoolFixture(
    name: String,
    sessionID: String,
    scratchRoot: URL,
    outputRoot: URL
) throws {
    let session = scratchRoot.appendingPathComponent(sessionID, isDirectory: true)
    let spoolDirectory = session.appendingPathComponent("helper-spool", isDirectory: true)
    try FileManager.default.createDirectory(
        at: spoolDirectory,
        withIntermediateDirectories: true,
        attributes: [.posixPermissions: 0o700])

    switch name {
    case "clean_epoch":
        let path = spoolDirectory.appendingPathComponent("mic-epoch-0.pcm")
        let spool = try CaptureAudioSpool(
            path: path.path, source: "mic", sessionID: sessionID, streamEpoch: 0)
        try appendFixtureChunks([[1, 2], [3, 4], [5, 6]], to: spool, captureTimeBase: 1_000_000)
        try sealFixtureClean(spool)

    case "torn_tail":
        let path = spoolDirectory.appendingPathComponent("mic-epoch-0.pcm")
        do {
            let spool = try CaptureAudioSpool(
                path: path.path, source: "mic", sessionID: sessionID, streamEpoch: 0)
            try appendFixtureChunks([[7, 8]], to: spool, captureTimeBase: 2_000_000)
            try spool.synchronizeAtEOS()
            // Intentionally no ledger: this represents a process dying after
            // an unindexed byte reaches PCM but before the next MSF1 record.
        }
        guard let handle = FileHandle(forWritingAtPath: path.path) else {
            throw SpoolTestFailure.failed("could not reopen torn-tail fixture")
        }
        try handle.seekToEnd()
        try handle.write(contentsOf: Data([0xff]))
        try handle.close()

    case "transport_gap":
        let path = spoolDirectory.appendingPathComponent("mic-epoch-0.pcm")
        let spool = try CaptureAudioSpool(
            path: path.path, source: "mic", sessionID: sessionID, streamEpoch: 0)
        try appendFixtureChunks([[10, 11], [12, 13], [14, 15]], to: spool, captureTimeBase: 3_000_000)
        try spool.acknowledge(throughSequence: 0, throughSampleEnd: 2)
        try spool.acknowledge(throughSequence: 2, throughSampleEnd: 6)
        try spool.seal(
            networkEmittedSequence: 3,
            networkEmittedSampleEnd: 6,
            networkDroppedChunks: 1,
            cleanEOS: true)

    case "cross_epoch":
        let firstPath = spoolDirectory.appendingPathComponent("system-epoch-4.pcm")
        let first = try CaptureAudioSpool(
            path: firstPath.path, source: "system", sessionID: sessionID, streamEpoch: 4)
        try appendFixtureChunks([[21, 22]], to: first, captureTimeBase: 4_000_000)
        try sealFixtureClean(first)

        let secondPath = spoolDirectory.appendingPathComponent("system-epoch-5.pcm")
        let second = try CaptureAudioSpool(
            path: secondPath.path, source: "system", sessionID: sessionID, streamEpoch: 5)
        // Epoch five begins exactly after epoch four's two 16 kHz samples
        // (1,250 capture-clock ticks), proving a restart can concatenate
        // without an invented gap or overlap.
        try appendFixtureChunks([[23, 24], [25, 26]], to: second, captureTimeBase: 4_001_250)
        try sealFixtureClean(second)

    default:
        throw SpoolTestFailure.failed("unknown fixture case: \(name)")
    }

    let files = try FileManager.default.contentsOfDirectory(
        at: spoolDirectory,
        includingPropertiesForKeys: nil,
        options: [.skipsHiddenFiles])
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
    let envelope: [String: Any] = [
        "schema_version": 1,
        "generator": "audiocap/CaptureAudioSpool",
        "case": name,
        "session_id": sessionID,
        "files": try files.map(fixtureFileEnvelope),
    ]
    let encoded = try JSONSerialization.data(
        withJSONObject: envelope,
        options: [.prettyPrinted, .sortedKeys]) + Data([0x0a])
    try encoded.write(
        to: outputRoot.appendingPathComponent("\(name).json"),
        options: .withoutOverwriting)
}

private func writeSwiftSpoolFixtures(to outputRoot: URL) throws {
    let manager = FileManager.default
    if manager.fileExists(atPath: outputRoot.path) {
        let existing = try manager.contentsOfDirectory(atPath: outputRoot.path)
        try expect(existing.isEmpty, "fixture output directory must be empty")
    } else {
        try manager.createDirectory(at: outputRoot, withIntermediateDirectories: true)
    }
    let scratch = manager.temporaryDirectory.appendingPathComponent(
        "malbit-swift-spool-fixtures-\(UUID().uuidString)", isDirectory: true)
    try manager.createDirectory(at: scratch, withIntermediateDirectories: true)
    defer { try? manager.removeItem(at: scratch) }

    for fixture in fixtureCases {
        try writeSwiftSpoolFixture(
            name: fixture.name,
            sessionID: fixture.sessionID,
            scratchRoot: scratch,
            outputRoot: outputRoot)
    }
    let manifest: [String: Any] = [
        "schema_version": 1,
        "generator": "audiocap/capture_spool_test.swift --write-fixtures",
        "encoding": "hex (decoded bytes are the exact Swift-writer output)",
        "cases": fixtureCases.map { ["name": $0.name, "session_id": $0.sessionID] },
    ]
    let encoded = try JSONSerialization.data(
        withJSONObject: manifest,
        options: [.prettyPrinted, .sortedKeys]) + Data([0x0a])
    try encoded.write(
        to: outputRoot.appendingPathComponent("manifest.json"),
        options: .withoutOverwriting)
}

private func testTransportStallPreservesEverySpoolSample() throws {
    try withTemporarySpoolRoot { directory in
        let path = directory.appendingPathComponent("mic-epoch-0.pcm")
        let spool = try CaptureAudioSpool(
            path: path.path, source: "mic", sessionID: testSessionID,
            streamEpoch: 0)
        let queue = CaptureSendQueue(
            source: "mic", sessionID: testSessionID, streamEpoch: 0,
            maxPendingAudioBytes: 4)
        let chunks = [pcm([1, 2]), pcm([3, 4]), pcm([5, 6])]
        for (index, chunk) in chunks.enumerated() {
            _ = try spool.append(
                pcm: chunk, nativeSampleRate: 48_000,
                captureTime100ns: UInt64(100 + index),
                startSample: queue.captureCursor)
            // The file is already append-visible before transport admission.
            let appended = try Data(contentsOf: path)
            try expect(
                appended.count == (index + 1) * chunk.count,
                "PCM was not appended before queue admission")
            queue.admit(
                pcm: chunk, nativeSampleRate: 48_000,
                captureTime100ns: UInt64(100 + index))
        }
        try expect(queue.pendingAudioBytes == 4, "transport queue exceeded its bound")
        try expect(queue.droppedChunks == 2, "stall did not exercise transport shedding")
        guard case .binary = queue.next() else {
            throw SpoolTestFailure.failed("expected surviving transport frame")
        }
        try spool.acknowledge(
            throughSequence: 0, throughSampleEnd: queue.emittedSampleEnd)
        queue.admitEOS()
        guard case .text(let eos) = queue.next() else {
            throw SpoolTestFailure.failed("expected EOS")
        }
        try expect(eos.contains("\"dropped_chunks\":2"), "EOS hid transport drops")
        try spool.seal(
            networkEmittedSequence: queue.emittedSequence,
            networkEmittedSampleEnd: queue.emittedSampleEnd,
            networkDroppedChunks: queue.droppedChunks, cleanEOS: true)

        let expected = chunks.reduce(into: Data()) { $0.append($1) }
        let authoritative = try Data(contentsOf: path)
        try expect(authoritative == expected,
                   "transport shedding changed the authoritative spool")
        let ledger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: spool.ledgerURL)) as? [String: Any]
        try expect((ledger?["durable_sample_count"] as? NSNumber)?.uint64Value == 6,
                   "ledger sample count drifted")
        try expect((ledger?["network_dropped_chunks"] as? NSNumber)?.uint64Value == 2,
                   "ledger lost transport-drop evidence")
        try expect(ledger?["clean_eos"] as? Bool == true, "ledger did not seal clean")
    }
}

/// M-09: exercise the same callback-facing admission gate, serial writer
/// queue, fault-injector points, and CaptureAudioSpool.append order used by
/// WSClient.sendCaptureFrame. A real 40 ms producer keeps running while the
/// first checkpoint spends a combined 1.5 s in PCM/index fsync latency.
private func runCheckpointLatencyScenario(
    totalDelaySeconds: Double,
    frameCount: Int,
    streamEpoch: UInt64
) throws {
    try withTemporarySpoolRoot { directory in
        let path = directory.appendingPathComponent(
            "system-epoch-\(streamEpoch).pcm")
        let stateLock = NSLock()
        var produced = 0
        var admissionFailures = 0
        var appendErrors: [String] = []
        var delayedCheckpoint = false
        var stallActive = false
        var producedAtStallStart = 0
        var producedAtStallEnd = 0
        // Bounded diagnostics: writer-confined counters, existing-lock
        // stall snapshots, and the producer's 100 enqueue times.
        var appendAttempts = 0
        var firstCheckpointFrame = 0
        var firstCheckpointBacklog = 0
        var stallStartNs: UInt64 = 0
        var stallEndNs: UInt64 = 0
        var enqueueOffsetsNs: [UInt64] = []
        var iterationWorkElapsedNs: [UInt64] = []
        var timerExpirationCounts: [UInt] = []
        let delayPerSyncSeconds = totalDelaySeconds / 2.0

        let spool = try CaptureAudioSpool(
            path: path.path, source: "system", sessionID: testSessionID,
            streamEpoch: streamEpoch,
            faultInjector: { point in
                if point == .syncPCM {
                    stateLock.lock()
                    let shouldDelay = !delayedCheckpoint
                    if shouldDelay {
                        delayedCheckpoint = true
                        stallActive = true
                        producedAtStallStart = produced
                        firstCheckpointFrame = appendAttempts
                        firstCheckpointBacklog = produced - appendAttempts + 1
                        stallStartNs = DispatchTime.now().uptimeNanoseconds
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
                        stallEndNs = DispatchTime.now().uptimeNanoseconds
                        stallActive = false
                        stateLock.unlock()
                    }
                }
            })
        let admission = CaptureSpoolAdmissionGate()
        let writerQueue = DispatchQueue(label: "malbit.test.spool-writer")
        let writes = DispatchGroup()
        let frame = Data(repeating: 0x2a, count: 1_280) // 640 samples = 40 ms
        let producerStartNs = DispatchTime.now().uptimeNanoseconds
        // Use a periodic callback so a late wake does not shift every
        // subsequent deadline. Count one callback per actual delivery, even
        // if Dispatch reports several timer expirations together.
        let producerQueue = DispatchQueue(label: "malbit.test.spool-producer")
        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: producerQueue)
        let producerFinished = DispatchSemaphore(value: 0)
        timer.schedule(deadline: .now(), repeating: .milliseconds(40), leeway: .nanoseconds(0))
        timer.setCancelHandler { producerFinished.signal() }
        timer.setEventHandler { [weak timer] in
            guard let timer else { return }
            let index = enqueueOffsetsNs.count
            timerExpirationCounts.append(timer.data)
            let iterationStartNs = DispatchTime.now().uptimeNanoseconds
            enqueueOffsetsNs.append(DispatchTime.now().uptimeNanoseconds - producerStartNs)
            if admission.tryAcquire() {
                stateLock.lock()
                produced += 1
                stateLock.unlock()
                writes.enter()
                writerQueue.async {
                    defer {
                        admission.release()
                        writes.leave()
                    }
                    do {
                        appendAttempts += 1
                        _ = try spool.append(
                            pcm: frame,
                            nativeSampleRate: 16_000,
                            captureTime100ns: UInt64(index) * 400_000,
                            startSample: spool.sampleCount)
                    } catch {
                        stateLock.lock()
                        appendErrors.append(String(describing: error))
                        stateLock.unlock()
                    }
                }
            } else {
                stateLock.lock()
                admissionFailures += 1
                stateLock.unlock()
            }
            let workEndNs = DispatchTime.now().uptimeNanoseconds
            iterationWorkElapsedNs.append(workEndNs - iterationStartNs)
            if index + 1 == frameCount { timer.cancel() }
        }
        timer.activate()
        let producerCompleted = producerFinished.wait(timeout: .now() + 15) == .success
        if !producerCompleted {
            timer.cancel()
            producerQueue.sync {}
        }
        let producerEndNs = DispatchTime.now().uptimeNanoseconds
        guard writes.wait(timeout: .now() + totalDelaySeconds + 10) == .success else {
            throw SpoolTestFailure.failed("delayed checkpoint writer did not drain")
        }
        try expect(producerCompleted, "40 ms producer did not finish")
        try spool.synchronizeAtEOS()

        stateLock.lock()
        let failures = admissionFailures
        let errors = appendErrors
        let admittedDuringStall = producedAtStallEnd - producedAtStallStart
        stateLock.unlock()
        let diagnostic: [String: Any] = [
            "schema": "malbit.native-spool-cadence-diagnostic.v1",
            "produced_start": producedAtStallStart,
            "produced_end": producedAtStallEnd,
            "produced_total": produced,
            "first_checkpoint_frame": firstCheckpointFrame,
            "first_checkpoint_backlog": firstCheckpointBacklog,
            "stall_start_monotonic_ns": stallStartNs,
            "stall_end_monotonic_ns": stallEndNs,
            "producer_start_monotonic_ns": producerStartNs,
            "producer_end_monotonic_ns": producerEndNs,
            "producer_elapsed_ns": producerEndNs - producerStartNs,
            "enqueue_offsets_ns": enqueueOffsetsNs,
            "iteration_work_elapsed_ns": iterationWorkElapsedNs,
            "timer_expiration_counts": timerExpirationCounts,
            "append_attempt_count": appendAttempts,
            "append_error_count": errors.count,
            "admission_failure_count": failures,
        ]
        // Direct descriptor output survives the throwing assertion without
        // violating the legacy suite's empty-stderr success contract.
        FileHandle.standardOutput.write(try JSONSerialization.data(
            withJSONObject: diagnostic, options: [.sortedKeys]) + Data([0x0a]))
        try expect(delayedCheckpoint, "checkpoint delay seam was not exercised")
        let expectedDuringStall = Int(totalDelaySeconds / 0.04 * 0.8)
        try expect(admittedDuringStall >= expectedDuringStall,
                   "40 ms callback did not continue during delayed fsync")
        try expect(failures == 0,
                   "\(totalDelaySeconds) s fsync latency exhausted admission "
                   + "(exit 22 class)")
        try expect(errors.isEmpty, "delayed checkpoint failed append: \(errors)")
        try expect(spool.frameCount == UInt64(frameCount),
                   "delayed checkpoint lost a frame")
        try expect(spool.sampleCount == UInt64(frameCount * 640),
                   "delayed checkpoint lost canonical samples")
        let durablePCM = try Data(contentsOf: path)
        try expect(durablePCM.count == frameCount * frame.count,
                   "delayed checkpoint changed authoritative PCM")
    }
}

private func testCheckpointLatencySurvivesRealCadenceAdmission() throws {
    // The SHORT end of M-09's preregistered 1.5–10 second disk-stall window, at
    // the primitive level: CaptureAudioSpool + CaptureSpoolAdmissionGate alone.
    //
    // 2026-08-14: the ten-second end used to run here too, against this file's
    // re-implementation of the producer/gate/writer triangle. It now lives in
    // `audiocap/capture_ws_client_test.swift`
    // (testTenSecondFsyncStallNeverExhaustsTheRealClientAdmission), where it
    // drives the REAL `WSClient.sendCaptureFrame` seam that ships — which is
    // what the verification pass asked for and is strictly stronger evidence
    // than a second copy of the triangle. Duplicating a ten-second sleep in
    // this pre-build gate would add wall time and no signal.
    try runCheckpointLatencyScenario(
        totalDelaySeconds: 1.5, frameCount: 100, streamEpoch: 14)
}

private func testRequiredSpoolArgumentFailsBeforeCaptureStartup() throws {
    try expectThrow({
        _ = try CaptureAudioSpool.fromArguments(
            source: "mic",
            sessionID: testSessionID,
            streamEpoch: 0,
            required: true,
            arguments: [])
    }, contains: "capture spool path is required")
    let optional = try CaptureAudioSpool.fromArguments(
        source: "system",
        sessionID: testSessionID,
        streamEpoch: 0,
        required: false,
        arguments: [])
    try expect(optional == nil, "an absent optional spool path must stay disabled")
    try withTemporarySpoolRoot { directory in
        let path = directory.appendingPathComponent("mic-epoch-0.pcm").path
        let spool = try CaptureAudioSpool.fromArguments(
            source: "mic", sessionID: testSessionID, streamEpoch: 0,
            required: true, arguments: ["--spool-path", path])
        try expect(spool != nil && FileManager.default.fileExists(atPath: path),
                   "the explicit spool path must open the session-confined file")
    }
}

private func testThreeRestartEpochsRemainIndependent() throws {
    try withTemporarySpoolRoot { directory in
        for epoch in UInt64(0)...2 {
            let path = directory.appendingPathComponent("system-epoch-\(epoch).pcm")
            let spool = try CaptureAudioSpool(
                path: path.path, source: "system", sessionID: testSessionID,
                streamEpoch: epoch)
            let payload = pcm([Int16(epoch + 1), Int16(epoch + 11)])
            _ = try spool.append(
                pcm: payload, nativeSampleRate: 16_000,
                captureTime100ns: 1_000 + epoch * 1_000, startSample: 0)
            try spool.acknowledge(throughSequence: 0, throughSampleEnd: 2)
            try spool.seal(
                networkEmittedSequence: 1, networkEmittedSampleEnd: 2,
                networkDroppedChunks: 0, cleanEOS: true)
            let stored = try Data(contentsOf: path)
            try expect(stored == payload,
                       "restart epoch payload changed")
        }
        let names = try Set(FileManager.default.contentsOfDirectory(atPath: directory.path))
        try expect(names.filter { $0.hasSuffix(".pcm") }.count == 3,
                   "restart epochs were not isolated")
        try expectThrow({
            _ = try CaptureAudioSpool(
                path: directory.appendingPathComponent("system-epoch-1.pcm").path,
                source: "system", sessionID: testSessionID, streamEpoch: 1)
        }, contains: "errno=17")
    }
}

private func testForwardAndNoncanonicalAcknowledgementsStayRecoverable() throws {
    try withTemporarySpoolRoot { directory in
        let gapPath = directory.appendingPathComponent("mic-epoch-12.pcm")
        let gapSpool = try CaptureAudioSpool(
            path: gapPath.path, source: "mic", sessionID: testSessionID,
            streamEpoch: 12)
        for index in UInt64(0)..<3 {
            _ = try gapSpool.append(
                pcm: pcm([Int16(index), Int16(index + 1)]),
                nativeSampleRate: 48_000,
                captureTime100ns: 100 + index,
                startSample: index * 2)
        }
        try gapSpool.acknowledge(throughSequence: 0, throughSampleEnd: 2)
        // Sequence 1's ack was skipped. Sequence 2 must remain survivable,
        // but the ledger must retain the uncertainty rather than claiming a
        // contiguous canonical range through sample six.
        try gapSpool.acknowledge(throughSequence: 2, throughSampleEnd: 6)
        try expect(gapSpool.acknowledgementAnomalies.count == 1,
                   "forward acknowledgement was not ledgered")
        try expect(
            gapSpool.acknowledgementAnomalies[0] == CaptureAcknowledgementAnomaly(
                expectedSequence: 1,
                observedSequence: 2,
                priorSampleEnd: 2,
                observedSampleEnd: 6,
                disposition: .canonical),
            "forward acknowledgement anomaly lost its exact bounds")
        try gapSpool.seal(
            networkEmittedSequence: 3,
            networkEmittedSampleEnd: 6,
            networkDroppedChunks: 0,
            cleanEOS: true)
        let gapLedger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: gapSpool.ledgerURL)) as? [String: Any]
        try expect(gapLedger?["clean_eos"] as? Bool == false,
                   "a forward ack gap overstated canonical durability")
        try expect((gapLedger?["network_ack_anomalies"] as? [[String: Any]])?.count == 1,
                   "forward ack gap was absent from the immutable ledger")

        let stalePath = directory.appendingPathComponent("system-epoch-13.pcm")
        let staleSpool = try CaptureAudioSpool(
            path: stalePath.path, source: "system", sessionID: testSessionID,
            streamEpoch: 13)
        _ = try staleSpool.append(
            pcm: pcm([7, 8]), nativeSampleRate: 16_000,
            captureTime100ns: 500, startSample: 0)
        try staleSpool.acknowledge(
            throughSequence: 0,
            throughSampleEnd: 2,
            disposition: .staleSessionDrop)
        try staleSpool.seal(
            networkEmittedSequence: 1,
            networkEmittedSampleEnd: 2,
            networkDroppedChunks: 0,
            cleanEOS: true)
        let staleLedger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: staleSpool.ledgerURL)) as? [String: Any]
        try expect(staleLedger?["clean_eos"] as? Bool == false,
                   "a stale-session drop was represented as canonical PCM")

        try expectThrow({
            try staleSpool.acknowledge(throughSequence: 0, throughSampleEnd: 2)
        }, contains: "replayed or regressed")
    }
}

/// M-34 residual: the ack for the LAST frame never arrived before stop. The
/// ledger must record the unacknowledged tail and seal unclean; it must NOT
/// throw, because `WSClient`'s audio_eos_ack path turns a throw here into
/// fail(22) on an otherwise normal Stop with every sample durable.
private func testShortFinalAcknowledgementSealsUncleanInsteadOfFailing() throws {
    try withTemporarySpoolRoot { directory in
        let path = directory.appendingPathComponent("mic-epoch-16.pcm")
        let spool = try CaptureAudioSpool(
            path: path.path, source: "mic", sessionID: testSessionID,
            streamEpoch: 16)
        for index in UInt64(0)..<3 {
            _ = try spool.append(
                pcm: pcm([Int16(index), Int16(index + 1)]),
                nativeSampleRate: 16_000,
                captureTime100ns: 900 + index,
                startSample: index * 2)
        }
        // Frames 0 and 1 were acknowledged; frame 2's ack never arrived.
        try spool.acknowledge(throughSequence: 0, throughSampleEnd: 2)
        try spool.acknowledge(throughSequence: 1, throughSampleEnd: 4)
        try spool.seal(
            networkEmittedSequence: 3,
            networkEmittedSampleEnd: 6,
            networkDroppedChunks: 0,
            cleanEOS: true)
        try expect(spool.unacknowledgedTailAtSeal,
                   "a missing final ack was not recorded at seal")
        let ledger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: spool.ledgerURL)) as? [String: Any]
        try expect(ledger?["clean_eos"] as? Bool == false,
                   "a missing final ack was sealed as canonically clean")
        let anomalies = ledger?["network_ack_anomalies"] as? [[String: Any]]
        try expect(anomalies?.count == 1,
                   "the unacknowledged tail was absent from the ledger")
        try expect(
            (anomalies?[0]["expected_sequence"] as? NSNumber)?.uint64Value == 2
                && (anomalies?[0]["observed_sequence"] as? NSNumber)?.uint64Value == 3
                && (anomalies?[0]["prior_sample_end"] as? NSNumber)?.uint64Value == 4
                && (anomalies?[0]["observed_sample_end"] as? NSNumber)?.uint64Value == 6,
            "the unacknowledged tail lost its exact bounds")
        // Every captured sample is still durable and byte-identical.
        try expect((ledger?["durable_sample_count"] as? NSNumber)?.uint64Value == 6,
                   "a missing final ack cost durable samples")
        let durablePCM = try Data(contentsOf: path)
        try expect(durablePCM.count == 12,
                   "a missing final ack changed the authoritative PCM")

        // NEGATIVE CONTROL: acknowledging BEYOND what was emitted is the
        // sidecar claiming a canonical write that never happened. That must
        // stay fatal — survivability applies to short acks only.
        let overPath = directory.appendingPathComponent("mic-epoch-17.pcm")
        let overSpool = try CaptureAudioSpool(
            path: overPath.path, source: "mic", sessionID: testSessionID,
            streamEpoch: 17)
        for index in UInt64(0)..<2 {
            _ = try overSpool.append(
                pcm: pcm([Int16(index), Int16(index + 1)]),
                nativeSampleRate: 16_000,
                captureTime100ns: 950 + index,
                startSample: index * 2)
        }
        try overSpool.acknowledge(throughSequence: 1, throughSampleEnd: 4)
        try expectThrow({
            // Only ONE frame ever reached the transport.
            try overSpool.seal(
                networkEmittedSequence: 1,
                networkEmittedSampleEnd: 2,
                networkDroppedChunks: 0,
                cleanEOS: true)
        }, contains: "exceeds the emitted audio frames")

        // NEGATIVE CONTROL: a completely unacknowledged emitted stream is a
        // short ack too, and must seal unclean rather than clean.
        let silentPath = directory.appendingPathComponent("system-epoch-18.pcm")
        let silentSpool = try CaptureAudioSpool(
            path: silentPath.path, source: "system", sessionID: testSessionID,
            streamEpoch: 18)
        _ = try silentSpool.append(
            pcm: pcm([3, 4]), nativeSampleRate: 16_000,
            captureTime100ns: 980, startSample: 0)
        try silentSpool.seal(
            networkEmittedSequence: 1,
            networkEmittedSampleEnd: 2,
            networkDroppedChunks: 0,
            cleanEOS: true)
        let silentLedger = try JSONSerialization.jsonObject(
            with: Data(contentsOf: silentSpool.ledgerURL)) as? [String: Any]
        try expect(silentLedger?["clean_eos"] as? Bool == false,
                   "an entirely unacknowledged stream sealed clean")
        try expect((silentLedger?["network_ack_anomalies"] as? [[String: Any]])?.count == 1,
                   "an entirely unacknowledged stream left no ledger evidence")
    }
}

private func testDiskAndTornWriteFaultsFailClosed() throws {
    try withTemporarySpoolRoot { directory in
        let diskPath = directory.appendingPathComponent("mic-epoch-4.pcm")
        let diskFull = try CaptureAudioSpool(
            path: diskPath.path, source: "mic", sessionID: testSessionID,
            streamEpoch: 4,
            writer: { _, _, operation in
                throw CaptureSpoolError.io(operation, ENOSPC)
            })
        try expectThrow({
            _ = try diskFull.append(
                pcm: pcm([1, 2]), nativeSampleRate: 16_000,
                captureTime100ns: 10, startSample: 0)
        }, contains: "errno=28")
        let diskEvidence = try Data(contentsOf: diskPath)
        try expect(diskEvidence.isEmpty,
                   "disk-full failure admitted bytes")

        let tornPath = directory.appendingPathComponent("mic-epoch-5.pcm")
        var torePCM = false
        let shortWrite = try CaptureAudioSpool(
            path: tornPath.path, source: "mic", sessionID: testSessionID,
            streamEpoch: 5,
            writer: { descriptor, data, operation in
                if operation == "append PCM spool" && !torePCM {
                    torePCM = true
                    try data.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        guard Darwin.write(descriptor, base, 1) == 1 else {
                            throw CaptureSpoolError.io(operation, errno)
                        }
                    }
                    throw CaptureSpoolError.io(operation, ENOSPC)
                }
                try writeAllForTest(descriptor, data, operation)
            })
        try expectThrow({
            _ = try shortWrite.append(
                pcm: pcm([7, 8]), nativeSampleRate: 16_000,
                captureTime100ns: 20, startSample: 0)
        }, contains: "errno=28")
        let tornEvidence = try Data(contentsOf: tornPath)
        let tornIndex = try Data(contentsOf: shortWrite.indexURL)
        try expect(tornEvidence.count == 1,
                   "short-write evidence was not preserved")
        try expect(tornIndex.isEmpty,
                   "a torn PCM write was incorrectly indexed")
    }
}

private func testSyncAndAtomicSealFaultsPreserveSoleSpool() throws {
    try withTemporarySpoolRoot { directory in
        let syncPath = directory.appendingPathComponent("system-epoch-8.pcm")
        let syncFailure = try CaptureAudioSpool(
            path: syncPath.path, source: "system", sessionID: testSessionID,
            streamEpoch: 8,
            faultInjector: { point in
                if point == .syncPCM { throw CaptureSpoolError.injected("fsync") }
            })
        try expectThrow({
            _ = try syncFailure.append(
                pcm: Data(repeating: 0x11, count: 32_000),
                nativeSampleRate: 16_000, captureTime100ns: 30, startSample: 0)
        }, contains: "injected fsync failure")
        let unsyncedEvidence = try Data(contentsOf: syncPath)
        try expect(unsyncedEvidence.count == 32_000,
                   "fsync failure discarded spool evidence")

        let sealPath = directory.appendingPathComponent("system-epoch-9.pcm")
        let renameFailure = try CaptureAudioSpool(
            path: sealPath.path, source: "system", sessionID: testSessionID,
            streamEpoch: 9,
            faultInjector: { point in
                if point == .renameLedger {
                    throw CaptureSpoolError.injected("rename")
                }
            })
        _ = try renameFailure.append(
            pcm: pcm([9, 10]), nativeSampleRate: 16_000,
            captureTime100ns: 40, startSample: 0)
        try renameFailure.acknowledge(throughSequence: 0, throughSampleEnd: 2)
        try expectThrow({
            try renameFailure.seal(
                networkEmittedSequence: 1, networkEmittedSampleEnd: 2,
                networkDroppedChunks: 0, cleanEOS: true)
        }, contains: "injected rename failure")
        let sealEvidence = try Data(contentsOf: sealPath)
        try expect(sealEvidence == pcm([9, 10]),
                   "ledger publication failure changed sole PCM")
        try expect(!FileManager.default.fileExists(atPath: renameFailure.ledgerURL.path),
                   "failed ledger publication became visible")
    }
}

@main
struct CaptureSpoolTests {
    static func main() throws {
        if let flag = CommandLine.arguments.firstIndex(of: "--write-fixtures") {
            guard flag + 1 < CommandLine.arguments.count else {
                throw SpoolTestFailure.failed("--write-fixtures requires an output directory")
            }
            try writeSwiftSpoolFixtures(
                to: URL(fileURLWithPath: CommandLine.arguments[flag + 1], isDirectory: true))
            print("Swift capture spool fixtures written")
            return
        }
        func runLegacyCase(_ name: String, _ body: () throws -> Void) throws {
            FileHandle.standardOutput.write(Data("LEGACY_CASE_START \(name)\n".utf8))
            try body()
            FileHandle.standardOutput.write(Data("LEGACY_CASE_PASS \(name)\n".utf8))
        }
        try runLegacyCase("required-spool-argument", testRequiredSpoolArgumentFailsBeforeCaptureStartup)
        try runLegacyCase("transport-stall-preservation", testTransportStallPreservesEverySpoolSample)
        try runLegacyCase("restart-epoch-independence", testThreeRestartEpochsRemainIndependent)
        try runLegacyCase("forward-noncanonical-acknowledgements", testForwardAndNoncanonicalAcknowledgementsStayRecoverable)
        try runLegacyCase("short-final-acknowledgement", testShortFinalAcknowledgementSealsUncleanInsteadOfFailing)
        try runLegacyCase("disk-torn-write-faults", testDiskAndTornWriteFaultsFailClosed)
        try runLegacyCase("sync-atomic-seal-faults", testSyncAndAtomicSealFaultsPreserveSoleSpool)
        try runLegacyCase("checkpoint-real-cadence", testCheckpointLatencySurvivesRealCadenceAdmission)
        print("capture spool tests passed")
    }
}
