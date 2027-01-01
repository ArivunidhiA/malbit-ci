import Foundation
import CoreAudio
@main struct MicPolicyTests {
    static func main() throws {
        var timestamp = MicCaptureTimestampValidity()
        timestamp.beginBuffer(hostTimeValid: true, startsNewBatch: true)
        precondition(!timestamp.timestampError)
        timestamp.beginBuffer(hostTimeValid: false, startsNewBatch: false)
        precondition(timestamp.timestampError, "mixed buffered audio must retain invalid host origin")
        timestamp.beginBuffer(hostTimeValid: true, startsNewBatch: false)
        precondition(timestamp.timestampError, "a partial batch must not relabel fallback time as hardware")
        timestamp.beginBuffer(hostTimeValid: true, startsNewBatch: true)
        precondition(!timestamp.timestampError)
        timestamp.beginBuffer(hostTimeValid: false, startsNewBatch: true)
        precondition(timestamp.timestampError, "fallback origin must remain marked through final flush")
        var debounce = MicRouteDebounce()
        debounce.notify(at: 0)
        precondition(!debounce.consume(at: 499_999_999))
        debounce.notify(at: 400_000_000)
        precondition(!debounce.consume(at: 500_000_000))
        precondition(debounce.consume(at: 900_000_000))
        precondition(!debounce.consume(at: 900_000_001))
        var routes: [AudioObjectPropertySelector: () -> Void] = [:]
        var routeDebounce = MicRouteDebounce()
        var routeTime: UInt64 = 0
        let registered = watchMicDefaultRoutes(explicitDevice: false, register: { selector, listener in
            routes[selector] = listener
            return noErr
        }) { routeDebounce.notify(at: routeTime) }
        precondition(registered == noErr)
        precondition(routes.count == 2, "automatic mic must watch input AND output changes")
        routes[kAudioHardwarePropertyDefaultInputDevice]!()
        routeTime = 400_000_000
        routes[kAudioHardwarePropertyDefaultOutputDevice]!()
        precondition(!routeDebounce.consume(at: 500_000_000))
        precondition(routeDebounce.consume(at: 900_000_000))
        precondition(!routeDebounce.consume(at: 900_000_001))
        var explicitRegistrations = 0
        let explicit = watchMicDefaultRoutes(explicitDevice: true, register: { _, _ in
            explicitRegistrations += 1
            return noErr
        }) { preconditionFailure("explicit device unexpectedly rebound") }
        precondition(explicit == noErr && explicitRegistrations == 0)
        precondition(watchMicDefaultRoutes(explicitDevice: false, register: { _, _ in
            kAudioHardwareBadObjectError
        }, handler: {}) == kAudioHardwareBadObjectError)
        var attempted: [AudioObjectPropertySelector] = []
        let outputFailure = watchMicDefaultRoutes(explicitDevice: false, register: { selector, _ in
            attempted.append(selector)
            return selector == kAudioHardwarePropertyDefaultOutputDevice ? kAudioHardwareBadObjectError : noErr
        }, handler: {})
        precondition(outputFailure == kAudioHardwareBadObjectError && attempted.count == 2)
        let choices = [MicInputCandidate(id: 2, builtIn: false, usb: true), MicInputCandidate(id: 3, builtIn: true, usb: false)]
        precondition(preferredNonBluetoothMic(outputBluetooth: true, candidates: choices) == 3)
        precondition(preferredNonBluetoothMic(outputBluetooth: false, candidates: choices) == nil)
        precondition(preferredNonBluetoothMic(outputBluetooth: true, candidates: []) == nil)
        let ring = try MicPreRoll()
        let samples = (0..<6000).map { Int16($0) }
        samples.withUnsafeBufferPointer { ring.append($0) }
        precondition(ring.snapshot().count == 5600)
        precondition(ring.snapshot().first == Float(400)/32768)
        precondition(ring.snapshot().last == Float(5999)/32768)
        var watchdog = MicSilenceWatchdog()
        precondition(!watchdog.stalled(allZero: true, frames: 32000, sampleRate: 16000))
        precondition(watchdog.stalled(allZero: true, frames: 1, sampleRate: 16000))
        precondition(!watchdog.stalled(allZero: false, frames: 1, sampleRate: 16000))
        precondition(micTapFormatUsable(sampleRate: 48000, channelCount: 1))
        precondition(!micTapFormatUsable(sampleRate: 0, channelCount: 1))
        precondition(!micTapFormatUsable(sampleRate: 48000, channelCount: 0))
        print("mic policy tests passed: 500ms debounce, preferred route/default-route listeners, locked 350ms pre-roll, exact-zero stall")
    }
}
