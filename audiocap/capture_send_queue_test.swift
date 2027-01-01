// Pure-logic unit tests for CaptureSendQueue and the protocol-v3 codec limits
// added to capture_protocol_v3.swift on 2026-08-02.
//
// Deliberately touches no AVAudioEngine, no ScreenCaptureKit and no socket —
// every safety rule about not opening a live capture session is automatically
// satisfied because none of that code is even imported. It is built and run by
// audiocap/build.sh, so a helper build cannot succeed while these invariants
// are broken.
//
// Covers the acceptance criteria of:
//   * M1.005  no unbounded WebSocket write accumulation / eight-hour queue
//             stays bounded  -> checkEightHourQueueStaysBounded()
//   * M1.013  authoritative overflow is never only a log line -> the drop is
//             counted, declared on the wire, and reported at EOS
//   * CM.002  bounded nonblocking helper queues -> admission is O(1)-ish,
//             never fails, never exits, and never waits on the transport
//   * C0.001  versioned codecs/validators: golden envelope round-trips,
//             malformed envelopes rejected per version_policy
//
// Run standalone:
//   swiftc -O -parse-as-library capture_protocol_v3.swift \
//     capture_send_queue_test.swift -o /tmp/queue-test && /tmp/queue-test
//   ... --emit-transcript   prints a JSON overflow transcript (hex frames)
//                           for the sidecar-side cross-language golden in
//                           sidecar/tests/test_capture_transport_overflow.py

import Foundation

private let fixtureSession = "00112233-4455-6677-8899-aabbccddeeff"
private let handoffSamples = 640            // 40 ms at 16 kHz
private let handoffBytes = handoffSamples * 2

private func check(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    guard condition() else { throw CaptureProtocolV3Error.invalid(message) }
}

private func chunk(_ seed: UInt8) -> Data {
    Data(repeating: seed, count: handoffBytes)
}

/// Drain the queue, returning every message it hands to the transport.
private func drain(_ queue: CaptureSendQueue) -> [CaptureSendQueue.Ready] {
    var out: [CaptureSendQueue.Ready] = []
    while let ready = queue.next() { out.append(ready) }
    return out
}

private func binaryFrames(_ ready: [CaptureSendQueue.Ready]) throws
    -> [CaptureProtocolV3Envelope]
{
    try ready.compactMap { item -> CaptureProtocolV3Envelope? in
        guard case .binary(let data) = item else { return nil }
        return try parseCaptureProtocolV3(data)
    }
}

private func lastText(_ ready: [CaptureSendQueue.Ready]) -> [String: Any]? {
    for item in ready.reversed() {
        if case .text(let text) = item,
           let data = text.data(using: .utf8),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return object
        }
    }
    return nil
}

@main
private struct CaptureSendQueueTest {
    static func main() throws {
        if CommandLine.arguments.contains("--emit-transcript") {
            try emitOverflowTranscript()
            return
        }
        try checkContiguousStreamHasNoDiscontinuity()
        try checkOverflowShedsOldestAndDeclaresTheGap()
        try checkFileReplayWaitsForRoomWithoutShedding()
        try checkControlMessagesAreNeverShed()
        try checkCaptureStartedBarrierPrecedesEarlyAudio()
        try checkOversizedChunkIsShedNotQueued()
        try checkRestartEpochDeclaresDiscontinuityOnTheFirstSentFrame()
        try checkEOSMatchesWhatWasActuallySent()
        try checkEightHourQueueStaysBounded()
        try checkSpoolAdmissionHeadroomIsBoundedAndMultiSecond()
        try checkCaptureProgressClockDistinguishesProgressFromStall()
        try checkConnectionOpenStateIsSynchronized()
        try checkCodecRejectsMalformedEnvelopes()
        try checkSpanTraceIDMatchesTheCrossLanguageContract()
        try checkSpanTracingIsOffUnlessExplicitlyEnabled()
        print("CaptureSendQueue unit tests: all passed")
    }

    static func checkFileReplayWaitsForRoomWithoutShedding() throws {
        let queue = CaptureSendQueue(source: "mic", sessionID: fixtureSession, streamEpoch: 1,
                                     maxPendingAudioBytes: handoffBytes)
        try check(queue.canAdmitReplayFrame(byteCount: handoffBytes), "empty queue has room")
        queue.admit(pcm: chunk(1), nativeSampleRate: 16_000, captureTime100ns: 10_000_000)
        try check(!queue.canAdmitReplayFrame(byteCount: handoffBytes), "replay must wait at capacity")
        let first = try binaryFrames(drain(queue))
        try check(queue.canAdmitReplayFrame(byteCount: handoffBytes), "draining resumes replay")
        queue.admit(pcm: chunk(2), nativeSampleRate: 16_000, captureTime100ns: 10_400_000)
        let second = try binaryFrames(drain(queue))
        try check(first.count == 1 && second.count == 1, "both replay frames arrive")
        try check(queue.droppedChunks == 0, "waiting never discards a queued replay frame")
        try check(second[0].startSample == UInt64(first[0].frameCount),
                  "the resumed frame starts at the previous sample's end")
        try check(second[0].captureTime100ns - first[0].captureTime100ns == UInt64(handoffSamples * 625),
                  "queue wait must not introduce a timestamp gap")
        try check(second[0].flags & captureProtocolV3FlagDiscontinuity == 0,
                  "resume must not mark a stream discontinuity")
    }

    static func checkSpoolAdmissionHeadroomIsBoundedAndMultiSecond() throws {
        let gate = CaptureSpoolAdmissionGate()
        let framesForTenSecondStall = 10_000 / 40
        try check(
            gate.slotCount >= framesForTenSecondStall,
            "spool admission must survive at least ten seconds at the real 40 ms cadence")
        for _ in 0..<gate.slotCount {
            try check(gate.tryAcquire(), "every documented spool slot must be acquirable")
        }
        try check(!gate.tryAcquire(), "spool admission must remain explicitly bounded")
        for _ in 0..<gate.slotCount { gate.release() }
        try check(gate.tryAcquire(), "released spool admission must recover")
        gate.release()
    }

    static func checkCaptureProgressClockDistinguishesProgressFromStall() throws {
        let timeout: UInt64 = 5_000_000_000
        let clock = CaptureProgressClock(startedAt: 1_000_000_000)
        try check(!clock.isStalled(at: 5_999_999_999, timeoutNs: timeout),
                  "capture progress must remain live inside the five-second window")
        try check(clock.isStalled(at: 6_000_000_000, timeoutNs: timeout),
                  "capture progress must fail exactly at the five-second bound")
        clock.noteProgress(at: 5_500_000_000)
        try check(!clock.isStalled(at: 6_000_000_000, timeoutNs: timeout),
                  "new callback or PCM progress must reset the stall clock")
    }

    static func checkConnectionOpenStateIsSynchronized() throws {
        let state = CaptureConnectionOpenState()
        try check(!state.isOpen, "a new capture transport must start closed")
        DispatchQueue.concurrentPerform(iterations: 1_000) { index in
            state.setOpen(index.isMultiple(of: 2))
            _ = state.isOpen
        }
        // A deterministic final write proves the same lock remains usable
        // after delegate/writer-style concurrent access.
        state.setOpen(true)
        try check(state.isOpen, "the synchronized open state lost its final write")
        state.setOpen(false)
        try check(!state.isOpen, "the synchronized open state did not close")
    }

    // MARK: - CM.005 capture->render span

    /// The Swift trace ID must equal `eval.harness.trace.capture_trace_id` for
    /// the same frame identity, or the sidecar's stages would land on a
    /// different span and no run could ever close. These vectors are the
    /// Python function's own output for the same four inputs.
    static func checkSpanTraceIDMatchesTheCrossLanguageContract() throws {
        // Literals produced by eval.harness.trace.capture_trace_id for exactly
        // these identities — NOT re-derived here, so a drift in either
        // implementation fails this build.
        try check(
            CaptureSpanTracer.traceID(
                sessionID: fixtureSession, source: "mic",
                streamEpoch: 0, startSample: 0
            ) == "cr1-c5092e9c511810fb0c8aaca6c6172a20",
            "mic/epoch0/sample0 must match the Python trace ID")
        try check(
            CaptureSpanTracer.traceID(
                sessionID: fixtureSession, source: "system",
                streamEpoch: 0, startSample: 0
            ) == "cr1-caa48b18681d689200a683e524249d83",
            "system/epoch0/sample0 must match the Python trace ID")
        try check(
            CaptureSpanTracer.traceID(
                sessionID: fixtureSession, source: "mic",
                streamEpoch: 2, startSample: 640
            ) == "cr1-76ec932584ce01f529f5bf6bb353ab21",
            "epoch and start sample must both be inside the derivation")
        // The hand-rolled SHA-256 must match the published FIPS test vectors,
        // otherwise "both sides agree" would only mean "both sides are wrong".
        try check(
            captureProtocolV3Hex(Data(captureSHA256([])))
                == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "sha256 of the empty message must match FIPS 180-4")
        try check(
            captureProtocolV3Hex(Data(captureSHA256(Array("abc".utf8))))
                == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "sha256(\"abc\") must match FIPS 180-4")
        try check(
            captureProtocolV3Hex(Data(captureSHA256(Array(String(
                repeating: "a", count: 1000).utf8))))
                == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
            "sha256 must be correct past the one-block boundary")
        try check(
            CaptureSpanTracer.traceID(
                sessionID: fixtureSession, source: "mic",
                streamEpoch: 0, startSample: 0)
            != CaptureSpanTracer.traceID(
                sessionID: fixtureSession, source: "system",
                streamEpoch: 0, startSample: 0),
            "two sources of the same session must never share a trace ID")
    }

    /// A real meeting must pay nothing for a disabled trace.
    static func checkSpanTracingIsOffUnlessExplicitlyEnabled() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0)
        queue.admit(pcm: chunk(0), nativeSampleRate: 48_000, captureTime100ns: 0)
        _ = queue.next()
        try check(queue.droppedChunks == 0, "tracing off must not change behavior")
        let output = FileManager.default.temporaryDirectory
            .appendingPathComponent("malbit-capture-trace-\(UUID()).jsonl")
        defer { try? FileManager.default.removeItem(at: output) }
        let tracer = CaptureSpanTracer(
            path: output.path, source: "mic", sessionID: fixtureSession, streamEpoch: 0)
        let traced = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0, spanTracer: tracer)
        traced.admit(pcm: chunk(0), nativeSampleRate: 48_000, captureTime100ns: 0)
        _ = traced.next()
        let trace = try String(contentsOf: output, encoding: .utf8)
        try check(trace.split(separator: "\n").count == 2,
                  "explicit trace output must record both capture stages")
    }

    // MARK: - baseline

    static func checkContiguousStreamHasNoDiscontinuity() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0)
        for index in 0..<10 {
            queue.admit(pcm: chunk(UInt8(index)), nativeSampleRate: 48_000,
                        captureTime100ns: UInt64(index) * 400_000)
            _ = queue.next()  // a healthy transport keeps up
        }
        try check(queue.droppedChunks == 0, "a keeping-up transport must drop nothing")
        try check(queue.pendingAudioBytes == 0, "a drained queue holds no audio bytes")
        try check(queue.emittedSequence == 10, "ten frames must consume ten sequences")
        try check(
            queue.emittedSampleEnd == UInt64(10 * handoffSamples),
            "the emitted sample end must cover every sent frame")
    }

    // MARK: - M1.005 / M1.013 / CM.002

    static func checkOverflowShedsOldestAndDeclaresTheGap() throws {
        // 5 frames of capacity; admit 8 without ever draining.
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0,
            maxPendingAudioBytes: handoffBytes * 5)
        for index in 0..<8 {
            queue.admit(pcm: chunk(UInt8(index)), nativeSampleRate: 48_000,
                        captureTime100ns: UInt64(index) * 400_000)
            try check(
                queue.pendingAudioBytes <= queue.maxPendingAudioBytes,
                "the bound must hold after every admission")
        }
        try check(queue.droppedChunks == 3, "three admissions past capacity must shed three")
        let frames = try binaryFrames(drain(queue))
        try check(frames.count == 5, "exactly the surviving five frames are transmitted")

        // Sequence is assigned at SEND time, so it stays contiguous from zero
        // (matching native/windows-runtime's network thread).
        try check(
            frames.map(\.sequence) == [0, 1, 2, 3, 4],
            "transmitted sequence must be contiguous")
        // The oldest chunks were shed, so the FIRST surviving frame carries
        // the real captured offset — a genuine, observable session gap.
        try check(
            frames[0].startSample == UInt64(3 * handoffSamples),
            "the surviving stream must keep its true capture-order offset")
        try check(
            frames[0].flags & captureProtocolV3FlagDiscontinuity != 0,
            "the first frame after a shed must DECLARE the gap")
        for frame in frames.dropFirst() {
            try check(
                frame.flags & captureProtocolV3FlagDiscontinuity == 0,
                "only the frame that follows a gap declares one")
        }
        // Everything after the declared gap is contiguous again, which is what
        // audio_protocol.reconcile_frame_identity requires.
        for (previous, current) in zip(frames, frames.dropFirst()) {
            try check(
                current.startSample == previous.startSample + UInt64(previous.frameCount),
                "post-gap frames must be sample-contiguous")
        }
    }

    static func checkControlMessagesAreNeverShed() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0,
            maxPendingAudioBytes: handoffBytes * 2)
        queue.admit(control: "{\"type\":\"auth\"}")
        queue.admit(control: captureHelloV3(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0,
            capabilities: CaptureCapabilities(
                backend: "macos-coreaudio", deviceID: "default", loopback: false)))
        for index in 0..<20 {
            queue.admit(pcm: chunk(UInt8(index)), nativeSampleRate: 48_000,
                        captureTime100ns: UInt64(index))
        }
        let ready = drain(queue)
        var texts = 0
        for item in ready { if case .text = item { texts += 1 } }
        try check(texts == 2, "authorization/hello must survive an audio overflow")
        guard case .text(let first) = ready[0], first.contains("\"auth\"") else {
            throw CaptureProtocolV3Error.invalid("auth must still be transmitted first")
        }
    }

    static func checkCaptureStartedBarrierPrecedesEarlyAudio() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0)
        // This is the real AVAudioEngine race: callbacks can land while
        // engine.start() is still returning, before capture_started can be
        // truthfully emitted.
        queue.admit(pcm: chunk(1), nativeSampleRate: 48_000, captureTime100ns: 1)
        queue.admit(pcm: chunk(2), nativeSampleRate: 48_000, captureTime100ns: 2)
        queue.admitCaptureStarted(control: captureStartedV3(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0))

        let ready = drain(queue)
        guard case .text(let first) = ready[0],
              let data = first.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw CaptureProtocolV3Error.invalid(
                "capture_started must be transmitted before early audio")
        }
        try check(
            object["type"] as? String == "capture_started",
            "the ready barrier must be the first transmitted item")
        let frames = try binaryFrames(ready)
        try check(frames.count == 2, "early audio must be retained behind the barrier")
        try check(
            frames.map(\.sequence) == [0, 1],
            "buffering behind capture_started must preserve contiguous sequence")
    }

    static func checkOversizedChunkIsShedNotQueued() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0,
            maxPendingAudioBytes: handoffBytes)
        queue.admit(pcm: Data(repeating: 1, count: handoffBytes * 4),
                    nativeSampleRate: 48_000, captureTime100ns: 1)
        try check(queue.pendingAudioBytes == 0, "an over-budget chunk is never queued")
        try check(queue.droppedChunks == 1, "an over-budget chunk is counted as shed")
        queue.admit(pcm: chunk(9), nativeSampleRate: 48_000, captureTime100ns: 2)
        let frames = try binaryFrames(drain(queue))
        try check(frames.count == 1, "the following chunk is still transmitted")
        try check(
            frames[0].startSample == UInt64(handoffSamples * 4),
            "the shed chunk still advanced the capture cursor by its own length")
        try check(
            frames[0].flags & captureProtocolV3FlagDiscontinuity != 0,
            "the frame after an over-budget shed declares the gap")
    }

    static func checkRestartEpochDeclaresDiscontinuityOnTheFirstSentFrame() throws {
        // Epoch > 0 means a supervisor-authorized helper restart: the sidecar
        // (audio_protocol.CaptureProtocolV3Admission) REQUIRES sequence 0 with
        // the discontinuity flag. Before this queue existed, a shed first frame
        // silently consumed that flag and every later frame was rejected.
        let queue = CaptureSendQueue(
            source: "system", sessionID: fixtureSession, streamEpoch: 3,
            maxPendingAudioBytes: handoffBytes)
        queue.admit(pcm: chunk(1), nativeSampleRate: 48_000, captureTime100ns: 1)
        queue.admit(pcm: chunk(2), nativeSampleRate: 48_000, captureTime100ns: 2)  // sheds #1
        let frames = try binaryFrames(drain(queue))
        try check(frames.count == 1, "one surviving frame")
        try check(frames[0].sequence == 0, "a restarted epoch must begin at sequence zero")
        try check(
            frames[0].flags & captureProtocolV3FlagDiscontinuity != 0,
            "a restarted epoch's first TRANSMITTED frame must declare discontinuity")
    }

    static func checkEOSMatchesWhatWasActuallySent() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0,
            maxPendingAudioBytes: handoffBytes * 2)
        for index in 0..<5 {
            queue.admit(pcm: chunk(UInt8(index)), nativeSampleRate: 48_000,
                        captureTime100ns: UInt64(index))
        }
        queue.admitEOS()
        let ready = drain(queue)
        let frames = try binaryFrames(ready)
        guard let eos = lastText(ready) else {
            throw CaptureProtocolV3Error.invalid("EOS was not transmitted")
        }
        try check(eos["type"] as? String == "audio_eos", "the last message is the EOS")
        // audio_protocol.CaptureProtocolV3StateMachine.eos demands exactly
        // last_sequence + 1 and last_sample_end; anything else is rejected as a
        // replayed/out-of-order EOS or a final-sample-count mismatch.
        try check(
            eos["sequence"] as? Int == frames.count,
            "EOS sequence must equal last transmitted sequence + 1")
        let last = frames[frames.count - 1]
        try check(
            eos["final_sample_count"] as? Int == Int(last.startSample) + Int(last.frameCount),
            "EOS final_sample_count must equal the last transmitted frame's end")
        try check(
            eos["dropped_chunks"] as? Int == 3,
            "EOS must report the real dropped-chunk count, not a hard-coded zero")
    }

    // MARK: - M1.005 acceptance: eight hours

    static func checkEightHourQueueStaysBounded() throws {
        // Eight hours of the helpers' real 40 ms handoff cadence, on both
        // channels, against an adversarial transport: it stalls for long
        // stretches, then bursts. The bound must hold after EVERY single
        // operation, and memory must not creep (pendingItemCount is checked
        // too, so a leak in the backing array is caught even though the byte
        // bound would still read as satisfied).
        let framesPerChannel = 8 * 3_600 * 1_000 / 40  // 720_000
        let payload = chunk(7)
        for source in ["mic", "system"] {
            let queue = CaptureSendQueue(
                source: source, sessionID: fixtureSession, streamEpoch: 0)
            let capacityFrames = queue.maxPendingAudioBytes / handoffBytes
            var peakBytes = 0
            var peakItems = 0
            var transmitted = 0
            var stallRemaining = 0
            for index in 0..<framesPerChannel {
                queue.admit(pcm: payload, nativeSampleRate: 48_000,
                            captureTime100ns: UInt64(index) * 400_000)
                if queue.pendingAudioBytes > queue.maxPendingAudioBytes {
                    throw CaptureProtocolV3Error.invalid(
                        "\(source): queue exceeded its bound at frame \(index)")
                }
                peakBytes = max(peakBytes, queue.pendingAudioBytes)
                peakItems = max(peakItems, queue.pendingItemCount)

                // Deterministic adversary: a 300-frame (12 s) stall every
                // 1000 frames, otherwise drain one frame per admission.
                if stallRemaining > 0 {
                    stallRemaining -= 1
                } else if index % 1_000 == 0 {
                    stallRemaining = 300
                } else if queue.next() != nil {
                    transmitted += 1
                }
                if queue.pendingAudioBytes > queue.maxPendingAudioBytes {
                    throw CaptureProtocolV3Error.invalid(
                        "\(source): queue exceeded its bound while draining \(index)")
                }
            }
            try check(
                peakBytes <= queue.maxPendingAudioBytes,
                "\(source): peak queued audio must stay inside the bound")
            try check(
                peakItems <= capacityFrames + 1,
                "\(source): queued item count must stay inside the bound")
            try check(
                queue.droppedChunks > 0,
                "\(source): the adversarial transport must actually force sheds")
            try check(
                UInt64(transmitted) + queue.droppedChunks + UInt64(queue.pendingItemCount)
                    == UInt64(framesPerChannel),
                "\(source): every captured chunk is transmitted, shed, or still queued")
            try check(
                queue.captureCursor == UInt64(framesPerChannel * handoffSamples),
                "\(source): the capture cursor must account for all eight hours")
            print("""
                  8h/\(source): frames=\(framesPerChannel) transmitted=\(transmitted) \
                  shed=\(queue.droppedChunks) peak_bytes=\(peakBytes)/\
                  \(queue.maxPendingAudioBytes) peak_items=\(peakItems)
                  """)
        }
    }

    // MARK: - C0.001

    static func checkCodecRejectsMalformedEnvelopes() throws {
        func rejects(_ envelope: CaptureProtocolV3Envelope, _ message: String) throws {
            do {
                _ = try packCaptureProtocolV3(envelope)
            } catch is CaptureProtocolV3Error {
                return  // expected
            }
            throw CaptureProtocolV3Error.invalid(message)
        }
        func base(
            frameCount: UInt32, nativeSampleRate: UInt32, flags: UInt32, pcm: Data
        ) -> CaptureProtocolV3Envelope {
            CaptureProtocolV3Envelope(
                source: "mic", sessionID: fixtureSession, streamEpoch: 0, sequence: 0,
                captureTime100ns: 0, devicePosition: 0, startSample: 0,
                nativeSampleRate: nativeSampleRate,
                outputSampleRate: captureProtocolV3OutputSampleRate,
                frameCount: frameCount, flags: flags, pcm: pcm)
        }

        // version_policy.unknown_flag == "reject"
        try rejects(
            base(frameCount: 2, nativeSampleRate: 48_000, flags: 1 << 4,
                 pcm: Data([1, 0, 2, 0])),
            "an unknown flag bit must be rejected")
        // binary_frame.maximum_frame_count == 16000
        try rejects(
            base(frameCount: 16_001, nativeSampleRate: 48_000, flags: 0,
                 pcm: Data(repeating: 0, count: 32_002)),
            "a frame longer than one second must be rejected")
        // binary_frame.native_sample_rate_minimum/maximum
        try rejects(
            base(frameCount: 2, nativeSampleRate: 7_999, flags: 0, pcm: Data([1, 0, 2, 0])),
            "a below-range native sample rate must be rejected")
        try rejects(
            base(frameCount: 2, nativeSampleRate: 384_001, flags: 0, pcm: Data([1, 0, 2, 0])),
            "an above-range native sample rate must be rejected")

        // Every known flag combination must still pack and round-trip.
        for flags in 0...captureProtocolV3KnownFlags {
            let envelope = base(
                frameCount: 2, nativeSampleRate: 48_000, flags: flags, pcm: Data([1, 0, 2, 0]))
            let parsed = try parseCaptureProtocolV3(try packCaptureProtocolV3(envelope))
            try check(parsed == envelope, "known flags \(flags) must round-trip")
        }

        // A parser fed a malformed frame must reject it too, not just the packer.
        var poisoned = try packCaptureProtocolV3(
            base(frameCount: 2, nativeSampleRate: 48_000, flags: 0, pcm: Data([1, 0, 2, 0])))
        poisoned[76] = 0x10  // set bit 4 of `flags` directly on the wire
        do {
            _ = try parseCaptureProtocolV3(poisoned)
            throw CaptureProtocolV3Error.invalid("the parser must reject unknown flags")
        } catch is CaptureProtocolV3Error {
            // expected
        }

        // Parsing a re-based slice must read the same bytes as the whole frame.
        let whole = try packCaptureProtocolV3(
            base(frameCount: 2, nativeSampleRate: 48_000, flags: 2, pcm: Data([1, 0, 2, 0])))
        var padded = Data([0xaa, 0xbb])
        padded.append(whole)
        let fromSlice = try parseCaptureProtocolV3(padded[2...])
        let fromWhole = try parseCaptureProtocolV3(whole)
        try check(
            fromSlice == fromWhole,
            "a frame parsed from a slice must equal the same frame parsed standalone")
    }

    // MARK: - cross-language transcript

    /// Emits the exact wire bytes an overflowing macOS helper produces, so the
    /// sidecar-side test can validate REAL Swift output rather than a Python
    /// re-implementation of it. Regenerate with:
    ///   swiftc -O -parse-as-library capture_protocol_v3.swift \
    ///     capture_send_queue_test.swift -o /tmp/q && /tmp/q --emit-transcript
    static func emitOverflowTranscript() throws {
        let queue = CaptureSendQueue(
            source: "mic", sessionID: fixtureSession, streamEpoch: 0,
            maxPendingAudioBytes: handoffBytes * 3)
        var frames: [String] = []
        var eos = ""
        func pump() {
            for ready in drain(queue) {
                switch ready {
                case .binary(let data): frames.append(captureProtocolV3Hex(data))
                case .text(let text): eos = text
                }
            }
        }
        // Two healthy frames on a keeping-up transport, then a transport stall
        // long enough to shed, then recovery — so the sidecar sees a real
        // previous frame to reconcile the declared gap against.
        for index in 0..<2 {
            queue.admit(pcm: chunk(UInt8(index)), nativeSampleRate: 48_000,
                        captureTime100ns: UInt64(index + 1) * 400_000)
            pump()
        }
        for index in 2..<7 {
            queue.admit(pcm: chunk(UInt8(index)), nativeSampleRate: 48_000,
                        captureTime100ns: UInt64(index + 1) * 400_000)
        }
        queue.admitEOS()
        pump()
        let payload: [String: Any] = [
            "session_id": fixtureSession,
            "source": "mic",
            "stream_epoch": 0,
            "dropped_chunks": Int(queue.droppedChunks),
            "frames_hex": frames,
            "eos": eos,
        ]
        let data = try JSONSerialization.data(
            withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8) ?? "{}")
    }
}
