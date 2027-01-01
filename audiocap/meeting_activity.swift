// Metadata-only adapter foundation. Not wired into packaged Malbit yet.
// Launch only as a direct supervised child after opt-in. The parent must restart
// with a new generation/exclusion list when its supervised process set changes.
// stdout is bounded JSONL; it contains no process/device identity or audio data.
import Foundation
import CoreAudio
import AppKit
import CoreMediaIO
import Darwin

private enum MonitorError: Error { case unavailable }

private struct Configuration {
    static let maxExcluded = 64
    let generation: String
    let owner: pid_t
    let excluded: Set<pid_t>

    static func parse(_ args: [String]) -> Configuration? {
        guard args.count == 7, args.first == "--enable" else { return nil }
        var fields: [String: String] = [:]
        for offset in stride(from: 1, to: args.count, by: 2) {
            let key = args[offset]
            guard ["--generation", "--owner-pid", "--exclude-pids"].contains(key),
                  fields[key] == nil, args[offset + 1].utf8.count <= 1_024 else { return nil }
            fields[key] = args[offset + 1]
        }
        func decimal(_ value: String) -> Bool {
            !value.isEmpty && value.utf8.allSatisfy { $0 >= 48 && $0 <= 57 }
        }
        guard let rawGeneration = fields["--generation"], decimal(rawGeneration),
              let generation = UInt64(rawGeneration),
              let rawOwner = fields["--owner-pid"], decimal(rawOwner),
              let owner = pid_t(rawOwner), owner > 1, getppid() == owner,
              let rawExcluded = fields["--exclude-pids"] else { return nil }
        let parts = rawExcluded.split(separator: ",", omittingEmptySubsequences: false)
        guard !parts.isEmpty, parts.count <= maxExcluded else { return nil }
        var excluded = Set<pid_t>()
        for part in parts {
            guard decimal(String(part)), let pid = pid_t(part), pid > 1,
                  excluded.insert(pid).inserted else { return nil }
        }
        guard excluded.contains(owner) else { return nil }
        excluded.insert(getpid())
        return Configuration(generation: String(generation), owner: owner, excluded: excluded)
    }
}

private struct Property: Hashable {
    let object: AudioObjectID
    let selector: AudioObjectPropertySelector
    var address: AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                   mElement: kAudioObjectPropertyElementMain)
    }
}

private final class MeetingActivityMonitor {
    private static let maxProcesses = 1_024
    private let config: Configuration
    private let queue = DispatchQueue(label: "malbit.meeting-activity.metadata")
    private var listeners: [Property: AudioObjectPropertyListenerBlock] = [:]
    private var processes = Set<AudioObjectID>()
    private var needsReconcile = true
    private var serviceRestarted = false
    private var pollForProcessChanges = false
    private var systemSubscribed = false
    private var stopping = false
    private var timer: DispatchSourceTimer?
    private var signals: [DispatchSourceSignal] = []

    init(_ config: Configuration) { self.config = config }

    private func scalar<T>(_ property: Property, initial: T) throws -> T {
        var address = property.address
        guard AudioObjectHasProperty(property.object, &address) else { throw MonitorError.unavailable }
        var result = initial
        var size = UInt32(MemoryLayout<T>.size)
        let status = withUnsafeMutablePointer(to: &result) {
            AudioObjectGetPropertyData(property.object, &address, 0, nil, &size, $0)
        }
        guard status == noErr, size == MemoryLayout<T>.size else { throw MonitorError.unavailable }
        return result
    }

    private func processList() throws -> Set<AudioObjectID> {
        let property = Property(object: AudioObjectID(kAudioObjectSystemObject),
                                selector: kAudioHardwarePropertyProcessObjectList)
        var address = property.address
        guard AudioObjectHasProperty(property.object, &address) else { throw MonitorError.unavailable }
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(property.object, &address, 0, nil, &size) == noErr,
              size % UInt32(MemoryLayout<AudioObjectID>.size) == 0,
              size <= UInt32(Self.maxProcesses * MemoryLayout<AudioObjectID>.size) else {
            throw MonitorError.unavailable
        }
        // Reserve one slot for empty lists: the C API still receives a valid pointer.
        var ids = [AudioObjectID](repeating: 0, count: max(1, Int(size) / MemoryLayout<AudioObjectID>.size))
        let capacity = size
        let status = ids.withUnsafeMutableBytes {
            AudioObjectGetPropertyData(property.object, &address, 0, nil, &size, $0.baseAddress!)
        }
        guard status == noErr, size <= capacity,
              size % UInt32(MemoryLayout<AudioObjectID>.size) == 0 else { throw MonitorError.unavailable }
        let result = Array(ids.prefix(Int(size) / MemoryLayout<AudioObjectID>.size))
        guard !result.contains(AudioObjectID(kAudioObjectUnknown)), Set(result).count == result.count else {
            throw MonitorError.unavailable
        }
        return Set(result)
    }

    private func subscribe(_ property: Property) throws {
        guard listeners[property] == nil else { return }
        var address = property.address
        guard AudioObjectHasProperty(property.object, &address) else { throw MonitorError.unavailable }
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self, !self.stopping else { return }
            self.needsReconcile = true
            if property.selector == kAudioHardwarePropertyServiceRestarted { self.serviceRestarted = true }
        }
        guard AudioObjectAddPropertyListenerBlock(property.object, &address, queue, block) == noErr else {
            throw MonitorError.unavailable
        }
        listeners[property] = block
    }

    private func unsubscribe(_ property: Property) -> Bool {
        guard let block = listeners[property] else { return true }
        var address = property.address
        let status = AudioObjectRemovePropertyListenerBlock(property.object, &address, queue, block)
        // Disappearing objects no longer own a registration. Other failures must
        // not accumulate duplicate listeners during attempted recovery.
        guard status == noErr || status == kAudioHardwareBadObjectError else { return false }
        listeners.removeValue(forKey: property)
        return true
    }

    private func removeAllListeners() -> Bool {
        var complete = true
        for property in Array(listeners.keys) {
            if !unsubscribe(property) { complete = false }
        }
        processes.removeAll()
        systemSubscribed = false
        return complete
    }

    private func subscribeSystem() throws {
        let restart = Property(object: AudioObjectID(kAudioObjectSystemObject),
                               selector: kAudioHardwarePropertyServiceRestarted)
        var address = restart.address
        // Some HALs do not expose this optional event. Re-read the bounded
        // process list every heartbeat so transitions still require fresh data.
        pollForProcessChanges = !AudioObjectHasProperty(restart.object, &address)
        if !pollForProcessChanges { try subscribe(restart) }
        try subscribe(Property(object: AudioObjectID(kAudioObjectSystemObject),
                               selector: kAudioHardwarePropertyProcessObjectList))
        systemSubscribed = true
    }

    private func reconcile() throws {
        let current = try processList()
        for object in processes.subtracting(current) {
            guard unsubscribe(Property(object: object, selector: kAudioProcessPropertyIsRunningInput)) else {
                emit(state: "unavailable", app: "none")
                stop(code: 1)
            }
        }
        // Register before sampling so an edge during the initial read is not lost.
        processes = current
        for object in current {
            try subscribe(Property(object: object, selector: kAudioProcessPropertyIsRunningInput))
        }
        needsReconcile = false
    }

    // Metadata property reads do not open a camera stream or request access.
    // Unsupported/denied devices contribute no evidence.
    private func cameraInUse() -> Bool {
        var address = CMIOObjectPropertyAddress(mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyDevices),
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain))
        var size: UInt32 = 0
        let system = CMIOObjectID(kCMIOObjectSystemObject)
        guard CMIOObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr,
              size <= 256 * MemoryLayout<CMIOObjectID>.size,
              size % UInt32(MemoryLayout<CMIOObjectID>.size) == 0 else { return false }
        var devices = [CMIOObjectID](repeating: 0, count: max(1, Int(size) / MemoryLayout<CMIOObjectID>.size))
        var used: UInt32 = 0
        let status = devices.withUnsafeMutableBytes {
            CMIOObjectGetPropertyData(system, &address, 0, nil, size, &used, $0.baseAddress!)
        }
        guard status == noErr, used <= size else { return false }
        for device in devices.prefix(Int(used) / MemoryLayout<CMIOObjectID>.size) {
            var running: UInt32 = 0
            address.mSelector = CMIOObjectPropertySelector(kCMIODevicePropertyDeviceIsRunningSomewhere)
            var read: UInt32 = 0
            if CMIOObjectGetPropertyData(device, &address, 0, nil,
                UInt32(MemoryLayout<UInt32>.size), &read, &running) == noErr,
                read == MemoryLayout<UInt32>.size, running == 1 { return true }
        }
        return false
    }

    private func snapshot() throws {
        var active = false
        var output = false
        var app = "unknown"
        var complete = true
        for object in processes {
            do {
                // Re-read PID with each fresh snapshot: object/PID identities are
                // not cached across exits, service resets or parent generations.
                let pid: pid_t = try scalar(Property(object: object, selector: kAudioProcessPropertyPID), initial: 0)
                guard pid > 0 else { throw MonitorError.unavailable }
                if config.excluded.contains(pid) { continue }
                let running: UInt32 = try scalar(Property(object: object, selector: kAudioProcessPropertyIsRunningInput), initial: 0)
                guard running <= 1 else { throw MonitorError.unavailable }
                let playing: UInt32 = try scalar(Property(object: object, selector: kAudioProcessPropertyIsRunningOutput), initial: 0)
                guard playing <= 1 else { throw MonitorError.unavailable }
                output = output || playing == 1
                active = active || running == 1
                if running == 1, let bundle = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier {
                    switch bundle.lowercased() {
                    case "us.zoom.xos": app = "zoom"
                    case "com.microsoft.teams", "com.microsoft.teams2": app = "teams"
                    case "com.cisco.webexmeetingsapp": app = "webex"
                    case "com.tinyspeck.slackmacgap": app = "slack"
                    case "com.apple.facetime": app = "facetime"
                    default: break
                    }
                }
            } catch { complete = false }
        }
        guard complete else { throw MonitorError.unavailable }
        // Identity classification deliberately stays unknown: no bundle names,
        // browser tabs, window titles or device names are collected.
        emit(state: active ? "active" : "idle", app: active ? app : "none", mic: active, speaker: output, camera: cameraInUse())
    }

    private func tick() {
        guard !stopping else { return }
        guard getppid() == config.owner else { stop(code: 0) }
        if serviceRestarted {
            emit(state: "unavailable", app: "none")
            guard removeAllListeners() else { stop(code: 1) }
            serviceRestarted = false
            needsReconcile = true
            return
        }
        do {
            if !systemSubscribed { try subscribeSystem() }
            if needsReconcile || pollForProcessChanges { try reconcile() }
            try snapshot()
        } catch {
            emit(state: "unavailable", app: "none")
            needsReconcile = true
        }
    }

    private func emit(state: String, app: String, mic: Bool = false, speaker: Bool = false, camera: Bool = false) {
        // Calendar access remains unset; no authorization request is made.
        let fields: [String: Any] = ["version": "1", "generation": config.generation,
                      "state": state, "app_kind": app, "mic_in_use": mic,
                      "speaker_in_use": speaker, "camera_in_use": camera]
        guard let data = try? JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]),
              let newline = "\n".data(using: .utf8) else { stop(code: 1) }
        let frame = data + newline
        guard frame.count <= 256 else { stop(code: 1) }
        // An undrained parent pipe must not block cleanup or retain stale active
        // evidence. Frames fit PIPE_BUF; any incomplete write terminates safely.
        let written = frame.withUnsafeBytes { Darwin.write(STDOUT_FILENO, $0.baseAddress!, $0.count) }
        guard written == frame.count else { stop(code: 1) }
    }

    private func stop(code: Int32) -> Never {
        stopping = true
        timer?.cancel()
        for source in signals { source.cancel() }
        _ = removeAllListeners()
        Darwin.exit(code)
    }

    func start() {
        signal(SIGPIPE, SIG_IGN)
        let flags = fcntl(STDOUT_FILENO, F_GETFL)
        guard flags >= 0, fcntl(STDOUT_FILENO, F_SETFL, flags | O_NONBLOCK) == 0 else { Darwin.exit(1) }
        for number in [SIGTERM, SIGINT] {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: queue)
            source.setEventHandler { [weak self] in self?.stop(code: 0) }
            source.resume()
            signals.append(source)
        }
        let source = DispatchSource.makeTimerSource(queue: queue)
        source.schedule(deadline: .now(), repeating: .seconds(1), leeway: .milliseconds(100))
        source.setEventHandler { [weak self] in self?.tick() }
        timer = source
        source.resume()
        dispatchMain()
    }
}

// Admission is evaluated before any CoreAudio property read or registration.
guard let config = Configuration.parse(Array(CommandLine.arguments.dropFirst())) else { Darwin.exit(2) }
private let monitor = MeetingActivityMonitor(config)
monitor.start()
