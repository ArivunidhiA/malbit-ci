import Foundation

private struct ProtocolFixture: Decodable {
    let protocolVersion: Int
    let binaryFrame: BinaryFrame
    let goldenEnvelopes: [GoldenEnvelope]

    enum CodingKeys: String, CodingKey {
        case protocolVersion = "protocol_version"
        case binaryFrame = "binary_frame"
        case goldenEnvelopes = "golden_envelopes"
    }
}

private struct BinaryFrame: Decodable {
    let headerBytes: Int
    let outputSampleRate: UInt32

    enum CodingKeys: String, CodingKey {
        case headerBytes = "header_bytes"
        case outputSampleRate = "output_sample_rate"
    }
}

private struct GoldenEnvelope: Decodable {
    let name: String
    let source: String
    let sessionID: String
    let streamEpoch: UInt64
    let sequence: UInt64
    let captureTime100ns: UInt64
    let devicePosition: UInt64
    let startSample: UInt64
    let nativeSampleRate: UInt32
    let flags: UInt32
    let pcmHex: String
    let frameHex: String

    enum CodingKeys: String, CodingKey {
        case name, source, sequence, flags
        case sessionID = "session_id"
        case streamEpoch = "stream_epoch"
        case captureTime100ns = "capture_time_100ns"
        case devicePosition = "device_position"
        case startSample = "start_sample"
        case nativeSampleRate = "native_sample_rate"
        case pcmHex = "pcm_hex"
        case frameHex = "frame_hex"
    }
}

private func require(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    guard condition() else {
        throw CaptureProtocolV3Error.invalid(message)
    }
}

@main
private struct CaptureProtocolV3GoldenTest {
    static func main() throws {
        guard CommandLine.arguments.count == 2 else {
            throw CaptureProtocolV3Error.invalid(
                "usage: capture-protocol-v3-golden <capture-protocol-v3.json>"
            )
        }
        let fixtureURL = URL(fileURLWithPath: CommandLine.arguments[1])
        let fixture = try JSONDecoder().decode(
            ProtocolFixture.self,
            from: Data(contentsOf: fixtureURL)
        )
        try require(fixture.protocolVersion == 3, "fixture protocol version is not 3")
        try require(
            fixture.binaryFrame.headerBytes == captureProtocolV3HeaderBytes,
            "fixture header length differs from Swift"
        )
        try require(!fixture.goldenEnvelopes.isEmpty, "fixture has no golden envelopes")

        for golden in fixture.goldenEnvelopes {
            guard let frame = Data(hexString: golden.frameHex),
                  let pcm = Data(hexString: golden.pcmHex) else {
                throw CaptureProtocolV3Error.invalid("\(golden.name): invalid fixture hex")
            }
            let parsed = try parseCaptureProtocolV3(frame)
            try require(parsed.source == golden.source, "\(golden.name): source drift")
            try require(parsed.sessionID == golden.sessionID, "\(golden.name): UUID drift")
            try require(parsed.streamEpoch == golden.streamEpoch, "\(golden.name): epoch drift")
            try require(parsed.sequence == golden.sequence, "\(golden.name): sequence drift")
            try require(
                parsed.captureTime100ns == golden.captureTime100ns,
                "\(golden.name): timestamp drift"
            )
            try require(
                parsed.devicePosition == golden.devicePosition,
                "\(golden.name): device position drift"
            )
            try require(
                parsed.startSample == golden.startSample,
                "\(golden.name): start sample drift"
            )
            try require(
                parsed.nativeSampleRate == golden.nativeSampleRate,
                "\(golden.name): native rate drift"
            )
            try require(
                parsed.outputSampleRate == fixture.binaryFrame.outputSampleRate,
                "\(golden.name): output rate drift"
            )
            try require(parsed.flags == golden.flags, "\(golden.name): flags drift")
            try require(parsed.pcm == pcm, "\(golden.name): PCM drift")
            let reproduced = try packCaptureProtocolV3(parsed)
            try require(
                reproduced == frame,
                "\(golden.name): Swift packer did not reproduce fixture bytes"
            )
        }

        print("Swift capture protocol-v3 goldens: \(fixture.goldenEnvelopes.count) passed")
    }
}

private extension Data {
    init?(hexString: String) {
        guard hexString.count.isMultiple(of: 2) else { return nil }
        self.init()
        reserveCapacity(hexString.count / 2)
        var index = hexString.startIndex
        while index < hexString.endIndex {
            let next = hexString.index(index, offsetBy: 2)
            guard let byte = UInt8(hexString[index..<next], radix: 16) else { return nil }
            append(byte)
            index = next
        }
    }
}
