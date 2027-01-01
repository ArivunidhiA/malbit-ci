import Foundation
import Darwin
import CoreAudio

struct MicCaptureTimestampValidity {
    private(set) var timestampError = false

    mutating func beginBuffer(hostTimeValid: Bool, startsNewBatch: Bool) {
        if startsNewBatch {
            timestampError = !hostTimeValid
        } else if !hostTimeValid {
            timestampError = true
        }
    }
}

struct MicInputCandidate {
    let id: UInt32
    let builtIn: Bool
    let usb: Bool
}
func preferredNonBluetoothMic(outputBluetooth: Bool, candidates: [MicInputCandidate]) -> UInt32? {
    guard outputBluetooth else { return nil }
    return candidates.first(where: { $0.builtIn })?.id ?? candidates.first(where: { $0.usb })?.id
}
struct MicRouteDebounce {
    static let intervalNs: UInt64 = 500_000_000
    private(set) var deadlineNs: UInt64?
    mutating func notify(at now: UInt64) { deadlineNs = now + Self.intervalNs }
    mutating func consume(at now: UInt64) -> Bool {
        guard let deadline = deadlineNs, now >= deadline else { return false }
        deadlineNs = nil
        return true
    }
}
final class MicPreRoll {
    static let capacity = 5_600 // 350 ms, 16 kHz mono Float32
    private let storage: UnsafeMutablePointer<Float>
    private let allocationBytes: Int
    private var cursor = 0
    private var count = 0
    init() throws {
        let page = Int(getpagesize())
        allocationBytes = ((Self.capacity * MemoryLayout<Float>.size + page - 1) / page) * page
        let memory = mmap(nil, allocationBytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
        guard memory != MAP_FAILED, let memory = memory else { throw NSError(domain: "MicPreRoll.mmap", code: Int(errno)) }
        guard mlock(memory, allocationBytes) == 0 else {
            let error = errno
            munmap(memory, allocationBytes)
            throw NSError(domain: "MicPreRoll.mlock", code: Int(error))
        }
        storage = memory.bindMemory(to: Float.self, capacity: Self.capacity)
        storage.initialize(repeating: 0, count: Self.capacity)
    }
    deinit { munlock(storage, allocationBytes); munmap(storage, allocationBytes) }
    func append(_ samples: UnsafeBufferPointer<Int16>) {
        for sample in samples {
            storage[cursor] = Float(sample) / 32768
            cursor = (cursor + 1) % Self.capacity
            count = min(count + 1, Self.capacity)
        }
    }
    func snapshot() -> [Float] {
        let start = (cursor + Self.capacity - count) % Self.capacity
        return (0..<count).map { storage[(start + $0) % Self.capacity] }
    }
}
/// installTap raises an Objective-C exception (uncatchable from Swift) on a
/// format with no sample rate or channels, e.g. right after voice processing
/// reshapes the input node. Check first and take the raw-capture path instead.
func micTapFormatUsable(sampleRate: Double, channelCount: UInt32) -> Bool {
    sampleRate > 0 && channelCount > 0
}
struct MicSilenceWatchdog {
    private var zeroSeconds: Double = 0
    mutating func stalled(allZero: Bool, frames: Int, sampleRate: Double) -> Bool {
        zeroSeconds = allZero ? zeroSeconds + Double(frames) / sampleRate : 0
        return zeroSeconds > 2
    }
}

// Registration is injectable so route selection can be verified without opening
// a device or changing a route. Default-route callbacks share one debounce.
func watchMicDefaultRoutes(
    explicitDevice: Bool,
    register: (AudioObjectPropertySelector, @escaping () -> Void) -> OSStatus = { selector, handler in
        var address = AudioObjectPropertyAddress(mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        return AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &address, .main) { _, _ in handler() }
    },
    handler: @escaping () -> Void
) -> OSStatus {
    guard !explicitDevice else { return noErr }
    for selector in [kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDefaultOutputDevice] {
        let status = register(selector, handler)
        guard status == noErr else { return status }
    }
    return noErr
}
