// Unit tests for the pure protocol-v3 session/hello/EOS logic added to
// capture_protocol_v3.swift for the macOS helper migration (mic_capture.swift,
// system_audio_capture.swift). Deliberately does not touch AVAudioEngine,
// ScreenCaptureKit, or any network socket — every mic-capture/system-audio-
// capture safety rule about not triggering a live capture session is
// automatically satisfied because none of that code is even imported here.
//
// Run via: swiftc -parse-as-library capture_protocol_v3.swift \
//   tests/capture_session_protocol_v3_test.swift -o <out> && <out>

import Foundation

private func check(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    guard condition() else {
        throw CaptureProtocolV3Error.invalid(message)
    }
}

@main
private struct CaptureSessionProtocolV3Test {
    static func main() throws {
        try checkInitialCaptureFlags()
        try checkParseCaptureSessionArgs()
        try checkCaptureHelperReadyMarker()
        try checkCaptureHelloV3()
        try checkCaptureStartedV3()
        try checkAudioEOSV3()
        try checkCaptureSequenceTracker()
        try checkContinuousClockAndAckDispositions()
        print("Capture session protocol-v3 unit tests: all passed")
    }

    static func checkCaptureHelperReadyMarker() throws {
        let marker = captureHelperReadyMarker(
            source: "mic",
            sessionID: "00112233-4455-6677-8899-aabbccddeeff",
            streamEpoch: 7)
        try check(
            marker == "MALBIT_READY mic 00112233-4455-6677-8899-aabbccddeeff 7 capture_v3_durable_spool_v1",
            "the readiness marker must bind source/session/epoch and durable-spool capability")
    }

    static func checkContinuousClockAndAckDispositions() throws {
        let first = captureContinuousTime100ns()
        let second = captureContinuousTime100ns()
        try check(first > 0, "continuous capture clock must be available")
        try check(second >= first, "continuous capture clock regressed")
        try check(
            CaptureFrameAckDisposition(rawValue: "canonical") == .canonical,
            "canonical ack disposition did not parse")
        try check(
            CaptureFrameAckDisposition(rawValue: "stale_session_drop")
                == .staleSessionDrop,
            "stale-session ack disposition did not parse")
        try check(
            CaptureFrameAckDisposition(rawValue: "stale_epoch_drop")
                == .staleEpochDrop,
            "stale-epoch ack disposition did not parse")
        try check(
            CaptureFrameAckDisposition(rawValue: "future") == nil,
            "unknown ack disposition must fail closed")

        let gate = CaptureShutdownGate()
        try check(gate.begin(), "first shutdown claimant was rejected")
        try check(!gate.begin(), "shutdown gate admitted a duplicate claimant")
    }

    static func checkInitialCaptureFlags() throws {
        try check(initialCaptureFlags(streamEpoch: 0) == 0, "epoch 0 must not be discontinuous")
        try check(
            initialCaptureFlags(streamEpoch: 5) == captureProtocolV3FlagDiscontinuity,
            "a nonzero (restarted) epoch must be discontinuous")
        try check(
            initialCaptureFlags(streamEpoch: .max) == captureProtocolV3FlagDiscontinuity,
            "the discontinuity rule must hold at the UInt64 boundary")
    }

    static func checkParseCaptureSessionArgs() throws {
        let minted = try parseCaptureSessionArgs(sessionID: nil, streamEpoch: nil)
        try check(UUID(uuidString: minted.sessionID) != nil, "a missing --session-id must mint a valid UUID")
        try check(minted.streamEpoch == 0, "a missing --stream-epoch must default to 0")

        let fixedSession = "00112233-4455-6677-8899-aabbccddeeff"
        let parsed = try parseCaptureSessionArgs(sessionID: fixedSession, streamEpoch: "7")
        try check(parsed.sessionID == fixedSession, "an explicit --session-id must be used verbatim")
        try check(parsed.streamEpoch == 7, "an explicit --stream-epoch must be parsed")

        do {
            _ = try parseCaptureSessionArgs(sessionID: "not-a-uuid", streamEpoch: nil)
            throw CaptureProtocolV3Error.invalid("a malformed --session-id must fail closed")
        } catch is CaptureSessionArgsError {
            // expected
        }

        do {
            _ = try parseCaptureSessionArgs(sessionID: fixedSession, streamEpoch: "not-a-number")
            throw CaptureProtocolV3Error.invalid("a malformed --stream-epoch must fail closed")
        } catch is CaptureSessionArgsError {
            // expected
        }
    }

    static func checkCaptureHelloV3() throws {
        let fixedSession = "00112233-4455-6677-8899-aabbccddeeff"
        let capabilities = CaptureCapabilities(backend: "macos-coreaudio", deviceID: "default", loopback: false)
        let helloText = captureHelloV3(
            source: "mic", sessionID: fixedSession, streamEpoch: 2, capabilities: capabilities)
        guard let helloData = helloText.data(using: .utf8),
              let hello = try JSONSerialization.jsonObject(with: helloData) as? [String: Any]
        else {
            throw CaptureProtocolV3Error.invalid("hello did not serialize as a JSON object")
        }

        // Field set must match sidecar/audio_protocol.py::validate_capture_hello
        // EXACTLY (it rejects any missing or unknown field).
        let requiredHelloKeys: Set<String> = [
            "type", "source", "proto", "clock", "pcm", "sample_rate", "channels",
            "session_id", "stream_epoch", "capabilities",
        ]
        try check(Set(hello.keys) == requiredHelloKeys, "hello has the wrong field set")
        try check(hello["type"] as? String == "hello", "hello.type")
        try check(hello["source"] as? String == "mic", "hello.source")
        try check(hello["proto"] as? Int == 3, "hello.proto")
        try check(hello["clock"] as? String == "wasapi-qpc-100ns", "hello.clock")
        try check(hello["pcm"] as? String == "s16le", "hello.pcm")
        try check(hello["sample_rate"] as? Int == 16_000, "hello.sample_rate")
        try check(hello["channels"] as? Int == 1, "hello.channels")
        try check(hello["session_id"] as? String == fixedSession, "hello.session_id")
        try check(hello["stream_epoch"] as? Int == 2, "hello.stream_epoch")

        guard let helloCapabilities = hello["capabilities"] as? [String: Any] else {
            throw CaptureProtocolV3Error.invalid("hello.capabilities is not an object")
        }
        let requiredCapabilityKeys: Set<String> = [
            "backend", "device_id", "loopback", "discontinuity_reporting", "timestamp_domain",
        ]
        try check(Set(helloCapabilities.keys) == requiredCapabilityKeys, "hello.capabilities has the wrong field set")
        try check(helloCapabilities["backend"] as? String == "macos-coreaudio", "hello.capabilities.backend")
        try check(helloCapabilities["device_id"] as? String == "default", "hello.capabilities.device_id")
        try check(helloCapabilities["loopback"] as? Bool == false, "hello.capabilities.loopback")
        try check(
            helloCapabilities["discontinuity_reporting"] as? Bool == true,
            "hello.capabilities.discontinuity_reporting")
        try check(
            helloCapabilities["timestamp_domain"] as? String == "wasapi-qpc-100ns",
            "hello.capabilities.timestamp_domain")

        // The system-audio helper's real identity must also validate.
        let systemCapabilities = CaptureCapabilities(
            backend: "macos-audio-tap", deviceID: "screencapturekit:default-display", loopback: true)
        let systemHelloText = captureHelloV3(
            source: "system", sessionID: fixedSession, streamEpoch: 0, capabilities: systemCapabilities)
        guard let systemHelloData = systemHelloText.data(using: .utf8),
              let systemHello = try JSONSerialization.jsonObject(with: systemHelloData) as? [String: Any],
              let systemHelloCapabilities = systemHello["capabilities"] as? [String: Any]
        else {
            throw CaptureProtocolV3Error.invalid("system hello did not serialize as a JSON object")
        }
        try check(systemHello["source"] as? String == "system", "system hello.source")
        try check(systemHelloCapabilities["backend"] as? String == "macos-audio-tap", "system hello.capabilities.backend")
        try check(systemHelloCapabilities["loopback"] as? Bool == true, "system hello.capabilities.loopback")
    }

    static func checkCaptureStartedV3() throws {
        let fixedSession = "00112233-4455-6677-8899-aabbccddeeff"
        let startedText = captureStartedV3(source: "system", sessionID: fixedSession, streamEpoch: 4)
        guard let startedData = startedText.data(using: .utf8),
              let started = try JSONSerialization.jsonObject(with: startedData) as? [String: Any]
        else {
            throw CaptureProtocolV3Error.invalid("capture_started did not serialize as a JSON object")
        }
        try check(
            Set(started.keys) == ["type", "session_id", "source", "stream_epoch"],
            "capture_started has the wrong field set")
        try check(started["type"] as? String == "capture_started", "capture_started.type")
        try check(started["session_id"] as? String == fixedSession, "capture_started.session_id")
        try check(started["source"] as? String == "system", "capture_started.source")
        try check(started["stream_epoch"] as? Int == 4, "capture_started.stream_epoch")
    }

    static func checkAudioEOSV3() throws {
        let fixedSession = "00112233-4455-6677-8899-aabbccddeeff"
        let eosText = audioEOSV3(
            source: "mic", sessionID: fixedSession, streamEpoch: 2, sequence: 9,
            finalSampleCount: 1_440, droppedChunks: 0)
        guard let eosData = eosText.data(using: .utf8),
              let eos = try JSONSerialization.jsonObject(with: eosData) as? [String: Any]
        else {
            throw CaptureProtocolV3Error.invalid("audio_eos did not serialize as a JSON object")
        }
        let requiredEOSKeys: Set<String> = [
            "type", "session_id", "source", "stream_epoch", "sequence",
            "final_sample_count", "dropped_chunks",
        ]
        try check(Set(eos.keys) == requiredEOSKeys, "audio_eos has the wrong field set")
        try check(eos["type"] as? String == "audio_eos", "audio_eos.type")
        try check(eos["session_id"] as? String == fixedSession, "audio_eos.session_id")
        try check(eos["source"] as? String == "mic", "audio_eos.source")
        try check(eos["stream_epoch"] as? Int == 2, "audio_eos.stream_epoch")
        try check(eos["sequence"] as? Int == 9, "audio_eos.sequence")
        try check(eos["final_sample_count"] as? Int == 1_440, "audio_eos.final_sample_count")
        try check(eos["dropped_chunks"] as? Int == 0, "audio_eos.dropped_chunks")
    }

    static func checkCaptureSequenceTracker() throws {
        let fixedSession = "00112233-4455-6677-8899-aabbccddeeff"
        let silence = Data(repeating: 0, count: 640 * 2) // 40ms @ 16kHz s16le

        // Epoch 0 (the session's first helper): no discontinuity, and
        // sequence/start_sample must advance contiguously.
        let trackerEpoch0 = CaptureSequenceTracker(sessionID: fixedSession, streamEpoch: 0)
        try check(trackerEpoch0.nextSequence == 0, "a fresh tracker has not sent anything yet")
        try check(trackerEpoch0.finalSampleCount == 0, "a fresh tracker has emitted zero samples")

        let firstEnvelope = trackerEpoch0.nextEnvelope(
            source: "mic", pcm: silence, nativeSampleRate: 48_000, captureTime100ns: 100)
        try check(firstEnvelope.flags == 0, "epoch 0's first frame must not be discontinuous")
        try check(firstEnvelope.sequence == 0, "the first frame's sequence must be 0")
        try check(firstEnvelope.startSample == 0, "the first frame's start_sample must be 0")
        try check(trackerEpoch0.nextSequence == 1, "sequence must advance after one frame")
        try check(trackerEpoch0.finalSampleCount == 640, "sample count must advance by the frame's sample count")

        let secondEnvelope = trackerEpoch0.nextEnvelope(
            source: "mic", pcm: silence, nativeSampleRate: 48_000, captureTime100ns: 200)
        try check(secondEnvelope.flags == 0, "only the first frame of an epoch is ever discontinuous")
        try check(secondEnvelope.sequence == 1, "sequence must be contiguous")
        try check(secondEnvelope.startSample == 640, "start_sample must continue from the previous frame")

        // A nonzero epoch (helper restart) must declare its first frame
        // discontinuous, mirroring native/windows-runtime/src/lib.rs's
        // initial_capture_flags/restarted_helper_first_frame_carries_discontinuity_on_wire.
        let trackerEpoch5 = CaptureSequenceTracker(sessionID: fixedSession, streamEpoch: 5)
        let restartEnvelope = trackerEpoch5.nextEnvelope(
            source: "mic", pcm: silence, nativeSampleRate: 48_000, captureTime100ns: 300)
        try check(
            restartEnvelope.flags == captureProtocolV3FlagDiscontinuity,
            "a helper restart's first frame must declare discontinuity")
        let secondRestartEnvelope = trackerEpoch5.nextEnvelope(
            source: "mic", pcm: silence, nativeSampleRate: 48_000, captureTime100ns: 400)
        try check(secondRestartEnvelope.flags == 0, "only the epoch's first frame is discontinuous")

        // A tracker-built envelope must itself be a valid, round-trippable
        // protocol-v3 wire frame (byte-compatible with the sidecar's parser).
        let packed = try packCaptureProtocolV3(firstEnvelope)
        let reparsed = try parseCaptureProtocolV3(packed)
        try check(reparsed == firstEnvelope, "a tracker-built envelope must round-trip through pack/parse")
    }
}
