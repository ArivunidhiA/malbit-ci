import Foundation
import AVFoundation
import CoreAudio
import AudioTapRing

// Legacy ScreenCaptureKit is reachable only below the process-tap API floor.
final class Capturer {
    private let legacy: LegacyCapturer?
    private var native: AnyObject?
    init(ws: WSClient) {
        if #available(macOS 14.2, *) {
            legacy = nil
            native = ProcessTapCapturer(ws: ws)
        } else { legacy = LegacyCapturer(ws: ws) }
    }
    func start() async {
        if #available(macOS 14.2, *), let tap = native as? ProcessTapCapturer {
            tap.start()
        } else { await legacy?.start() }
    }
    func stop(completion: @escaping (Bool) -> Void) {
        if #available(macOS 14.2, *), let tap = native as? ProcessTapCapturer {
            tap.stop(completion: completion)
        } else { legacy?.stop(completion: completion) }
    }
}

@available(macOS 14.2, *)
final class ProcessTapCapturer {
    private let ws: WSClient
    // Lifecycle and conversion are serialized, never performed in the IOProc.
    private let queue = DispatchQueue(label: "malbit.process-tap")
    private var tap: AudioObjectID = 0
    private var aggregate: AudioObjectID = 0
    private var io: AudioDeviceIOProcID?
    private var ring: OpaquePointer?
    private var timer: DispatchSourceTimer?
    private var listeners: [AudioObjectPropertySelector: AudioObjectPropertyListenerBlock] = [:]
    private let ownerPID = getppid()
    private var excludedProcessIDs: Set<AudioObjectID> = []
    private var converter: AVAudioConverter?
    private var inputFormat: AVAudioFormat?
    private let outputFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true)!
    private let batcher = PCMFrameBatcher()
    private var stopped = false
    private var running = false
    private var nextCaptureTime100ns: UInt64 = 0
    private var pendingFrameFlags: UInt32 = 0
    private var nativeRate: UInt32 = 16_000
    private var lastCallback = DispatchTime.now().uptimeNanoseconds
    private var pcm = [Float](repeating: 0, count: 8192 * 2)
    init(ws: WSClient) { self.ws = ws }

    private func checked(_ status: OSStatus, _ operation: String) throws {
        guard status == noErr else {
            throw NSError(domain: "MalbitCoreAudio.\(operation)", code: Int(status))
        }
    }
    private func systemAddress(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    }
    private func excludedProcesses() throws -> Set<AudioObjectID> {
        let system = AudioObjectID(kAudioObjectSystemObject)
        var address = systemAddress(kAudioHardwarePropertyProcessObjectList)
        var size: UInt32 = 0
        try checked(AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size), "process-list-size")
        let stride = MemoryLayout<AudioObjectID>.stride
        guard Int(size).isMultiple(of: stride) else {
            throw NSError(domain: "MalbitCoreAudio.process-list-size", code: Int(size))
        }
        if size == 0 { return [] }
        var objects = [AudioObjectID](repeating: 0, count: Int(size) / stride)
        try checked(AudioObjectGetPropertyData(system, &address, 0, nil, &size, &objects), "process-list")
        var owned: Set<AudioObjectID> = []
        for object in objects.prefix(Int(size) / stride) where object != kAudioObjectUnknown {
            var pid: pid_t = 0
            var bytes = UInt32(MemoryLayout<pid_t>.size)
            var property = AudioObjectPropertyAddress(mSelector: kAudioProcessPropertyPID, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            let status = AudioObjectGetPropertyData(object, &property, 0, nil, &bytes, &pid)
            if status == kAudioHardwareBadObjectError { continue } // Process exited during enumeration.
            try checked(status, "process-pid")
            if mb_pid_descends_from(pid, ownerPID) != 0 { owned.insert(object) }
        }
        return owned
    }
    private func create(excluding processes: Set<AudioObjectID>) throws {
        let description = CATapDescription(stereoGlobalTapButExcludeProcesses: processes.sorted())
        description.name = "Malbit private system audio"
        description.isPrivate = true
        description.muteBehavior = .unmuted
        try checked(AudioHardwareCreateProcessTap(description, &tap), "create-tap")
        var format = AudioStreamBasicDescription()
        var bytes = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var address = AudioObjectPropertyAddress(mSelector: kAudioTapPropertyFormat, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        try checked(AudioObjectGetPropertyData(tap, &address, 0, nil, &bytes, &format), "tap-format")
        guard format.mFormatID == kAudioFormatLinearPCM,
              format.mFormatFlags & kAudioFormatFlagIsFloat != 0,
              format.mBitsPerChannel == 32, format.mChannelsPerFrame == 2,
              format.mSampleRate > 0 else { throw NSError(domain: "MalbitCoreAudio.format", code: 1) }
        inputFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: format.mSampleRate, channels: 2, interleaved: true)
        nativeRate = UInt32(format.mSampleRate.rounded())
        converter = AVAudioConverter(from: inputFormat!, to: outputFormat)
        guard converter != nil else { throw NSError(domain: "MalbitCoreAudio.converter", code: 1) }
        converter?.sampleRateConverterQuality = .max
        let aggregateUID = "com.malbit.capture.\(getpid()).\(UUID().uuidString)"
        let specification = ProcessTapOwnership.specification(uid: aggregateUID, tapUID: description.uuid.uuidString)
        try checked(AudioHardwareCreateAggregateDevice(specification as CFDictionary, &aggregate), "create-aggregate")
        // Fail closed before the IOProc starts if HAL did not honor custody.
        var compositionObject: Unmanaged<CFDictionary>?
        address.mSelector = kAudioAggregateDevicePropertyComposition
        bytes = UInt32(MemoryLayout<Unmanaged<CFDictionary>?>.size)
        try checked(AudioObjectGetPropertyData(aggregate, &address, 0, nil, &bytes, &compositionObject), "aggregate-ownership")
        var descriptionObject: Unmanaged<CATapDescription>?
        address.mSelector = kAudioTapPropertyDescription
        bytes = UInt32(MemoryLayout<Unmanaged<CATapDescription>?>.size)
        try checked(AudioObjectGetPropertyData(tap, &address, 0, nil, &bytes, &descriptionObject), "tap-ownership")
        let actualDescription = descriptionObject?.takeRetainedValue()
        let composition = compositionObject?.takeRetainedValue()
        guard let composition = composition as? [String: Any],
              ProcessTapOwnership.verifies(composition, uid: aggregateUID, tapUID: description.uuid.uuidString),
              let actualDescription, actualDescription.isPrivate,
              actualDescription.uuid == description.uuid else {
            throw NSError(domain: "MalbitCoreAudio.process-ownership", code: 1)
        }
        guard let allocated = mb_ring_create() else { throw NSError(domain: "MalbitCoreAudio.ring", code: 1) }
        ring = allocated
        try checked(AudioDeviceCreateIOProcID(aggregate, mb_tap_io, UnsafeMutableRawPointer(allocated), &io), "create-io")
        try checked(AudioDeviceStart(aggregate, io), "start")
        running = true
        excludedProcessIDs = processes
        lastCallback = DispatchTime.now().uptimeNanoseconds
    }

    private func addListener(_ selector: AudioObjectPropertySelector, handle: @escaping () throws -> Void) throws {
        var address = systemAddress(selector)
        let listener: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self, !self.stopped else { return }
            do { try handle() }
            catch {
                self.teardown()
                log("process tap could not refresh its route or process exclusions: \(error)")
                fail(9, "process-tap-device-changed")
            }
        }
        try checked(AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &address, queue, listener), "tap-listener")
        listeners[selector] = listener
    }

    private func removeListeners() {
        for (selector, listener) in listeners {
            var address = systemAddress(selector)
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &address, queue, listener)
        }
        listeners.removeAll()
    }

    private func rebuild(excluding processes: Set<AudioObjectID>, deviceChanged: Bool = false) throws {
        guard stopProducer() else { fail(captureProtocolV3ExitSpoolFailed, "capture-tap-stop-failed") }
        drain()
        batcher.flush { sendFrame($0) }
        guard teardown() else { fail(captureProtocolV3ExitSpoolFailed, "capture-tap-teardown-failed") }
        try create(excluding: processes)
        pendingFrameFlags |= captureProtocolV3FlagDiscontinuity
        if deviceChanged { pendingFrameFlags |= captureProtocolV3FlagDeviceChanged }
    }

    private func sendFrame(_ frame: Data) {
        ws.sendCaptureFrame(pcm: frame, nativeSampleRate: nativeRate,
                            captureTime100ns: nextCaptureTime100ns, frameFlags: pendingFrameFlags)
        pendingFrameFlags = 0
        nextCaptureTime100ns += UInt64(frame.count / 2) * 625
    }

    func start() {
        queue.async { [self] in
            guard !self.stopped else { return }
            do {
                try self.addListener(kAudioHardwarePropertyDefaultOutputDevice) { [weak self] in
                    guard let self else { return }
                    try self.rebuild(excluding: self.excludedProcesses(), deviceChanged: true)
                    log("AudioEvent DeviceChanged")
                }
                try self.addListener(kAudioHardwarePropertyProcessObjectList) { [weak self] in
                    guard let self else { return }
                    let current = try self.excludedProcesses()
                    if current != self.excludedProcessIDs { try self.rebuild(excluding: current) }
                }
                try self.create(excluding: self.excludedProcesses())
            }
            catch {
                self.removeListeners()
                self.teardown()
                log("process tap start failed: \(error)")
                if (error as NSError).code == Int(kAudioDevicePermissionsError) {
                    log("AudioEvent PermissionDenied")
                    fail(14, "system-audio-permission-preflight-denied")
                }
                fail(4, "process-tap-start-failed")
            }
            self.ws.sendCaptureStarted()
            let timer = DispatchSource.makeTimerSource(queue: self.queue)
            timer.schedule(deadline: .now(), repeating: .milliseconds(5))
            timer.setEventHandler { [weak self] in self?.drain() }
            self.timer = timer
            timer.resume()
        }
    }
    private func drain() {
        guard let ring = ring, let format = inputFormat, let converter = converter else { return }
        if mb_ring_failed(ring) != 0 { teardown(); fail(captureProtocolV3ExitSpoolFailed, "capture-tap-ring-overflow-or-invalid") }
        var hostNs: UInt64 = 0
        while true {
            let frames = mb_ring_read(ring, &pcm, 8192, &hostNs)
            if frames == 0 { break }
            lastCallback = DispatchTime.now().uptimeNanoseconds
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else { fail(4, "tap-buffer-allocation-failed") }
            buffer.frameLength = frames
            _ = pcm.withUnsafeBytes { source in
                memcpy(buffer.mutableAudioBufferList.pointee.mBuffers.mData!, source.baseAddress!, Int(frames) * 2 * MemoryLayout<Float>.size)
            }
            let capacity = AVAudioFrameCount(ceil(Double(frames) * 16_000 / format.sampleRate)) + 32
            guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else { fail(4, "tap-buffer-allocation-failed") }
            var supplied = false
            var error: NSError?
            converter.convert(to: output, error: &error) { _, status in
                if supplied { status.pointee = .noDataNow; return nil }
                supplied = true; status.pointee = .haveData; return buffer
            }
            guard error == nil else { teardown(); fail(4, "tap-conversion-failed") }
            if let samples = output.int16ChannelData, output.frameLength > 0 {
                let data = Data(bytes: samples[0], count: Int(output.frameLength) * 2)
                if batcher.pendingMilliseconds == 0 { nextCaptureTime100ns = captureHostTime100ns(hostNs) }
                batcher.append(data) { sendFrame($0) }
            }
        }
        if running, DispatchTime.now().uptimeNanoseconds - lastCallback > 5_000_000_000 {
            teardown(); log("AudioEvent StreamStalled"); fail(11, "capture-callback-stalled")
        }
    }
    private func stopProducer() -> Bool {
        guard running else { return true }
        guard AudioDeviceStop(aggregate, io) == noErr else { return false }
        running = false
        return true
    }
    @discardableResult private func teardown() -> Bool {
        // Never free callback context while Core Audio can still reference it.
        guard stopProducer() else { return false }
        if aggregate != 0, let io = io {
            guard AudioDeviceDestroyIOProcID(aggregate, io) == noErr else { return false }
        }
        io = nil
        if aggregate != 0 {
            guard AudioHardwareDestroyAggregateDevice(aggregate) == noErr else { return false }
            aggregate = 0
        }
        if tap != 0 {
            guard AudioHardwareDestroyProcessTap(tap) == noErr else { return false }
            tap = 0
        }
        if let ring = ring { mb_ring_destroy(ring); self.ring = nil }
        converter = nil
        return true
    }
    func stop(completion: @escaping (Bool) -> Void) {
        queue.async {
            self.stopped = true
            self.timer?.cancel(); self.timer = nil
            self.removeListeners()
            // Stop producer before consuming the final ring tail and sealing EOS.
            guard self.stopProducer() else { fail(captureProtocolV3ExitSpoolFailed, "capture-tap-stop-failed") }
            self.drain()
            guard self.teardown() else { completion(false); return }
            self.batcher.flush { self.sendFrame($0) }
            completion(true)
        }
    }
}
