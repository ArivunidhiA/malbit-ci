// Native macOS microphone capture for Malbit (Presentation
// and Meeting modes — Meeting mode passes --device to select BlackHole/etc.
// instead of the default input).
//
// Captures the default input device via AVAudioEngine and streams 16 kHz mono
// Int16 PCM to the sidecar over its WebSocket using capture-protocol-v3 (see
// capture_protocol_v3.swift and implementation/protocol/capture-protocol-v3.json):
// a versioned JSON hello carrying a session UUID/stream epoch/capabilities,
// an 80-byte binary frame header per chunk (session UUID, epoch, sequence,
// timestamps, flags), and a required audio_eos handshake on stop — the same
// contract native/windows-runtime/src/bin/audio_capture.rs already speaks.
//
// Why this exists (not just "use getUserMedia" like the old path): on this
// build, WKWebView's getUserMedia is granted at every OS/WebKit permission
// gate (TCC, WKUIDelegate) but the underlying CoreAudio capture session never
// actually activates — a known, still-open class of Tauri/WKWebView bug on
// macOS, not something fixable from the web layer. AVAudioEngine is the
// standard, well-supported native mic API every macOS app uses and sidesteps
// that WebKit-specific failure entirely. Mirrors audiocap/system_audio_capture.swift
// (the existing "Online mode" driverless-capture helper) — same WS protocol,
// same process lifecycle, same on-demand spawn/stop model.
//
// Usage: MALBIT_SIDECAR_TOKEN=<token> mic-capture --port 8765 [--insecure] [--device <name>]
//
// --device selects a specific CoreAudio input by a case-insensitive substring
// of its device name, e.g. "BlackHole 2ch" — this is what lets Meeting mode
// capture a virtual loopback device instead of the physical mic, the whole
// reason that mode exists. Omit it to use the system default input, same as
// Presentation mode.
//
// 100% local: the WebSocket target is hard-pinned to 127.0.0.1.

import Foundation
import AppKit
import AVFoundation
import CoreAudio

// MARK: - args

func argValue(_ name: String) -> String? {
    let a = CommandLine.arguments
    if let i = a.firstIndex(of: name), i + 1 < a.count { return a[i + 1] }
    return nil
}
let port = argValue("--port") ?? "8765"
// 2026-07-26 (audit SEC-03): the Rust shell now passes the token via the
// MALBIT_SIDECAR_TOKEN is env-only: argv is visible in process listings and
// must never carry the bearer token, including for manual/dev invocation.
let token = ProcessInfo.processInfo.environment["MALBIT_SIDECAR_TOKEN"] ?? ""
let insecure = CommandLine.arguments.contains("--insecure")
let deviceMatch = argValue("--device")
// Phase 1B: raise a low OS input-volume slider to a healthy level at capture
// start (with the user's consent, gated by this flag; Rust passes it when
// MALBIT_MIC_VOLUME_AUTORAISE=1). The read+warn below always runs — it is pure
// observability via the existing stderr log channel; only the WRITE is gated.
let raiseVolume = CommandLine.arguments.contains("--raise-volume")
// Phase 1A (opt-in, MALBIT_MIC_VPIO): Apple voice-processing I/O — AEC + noise
// suppression + AGC tuned for far-field speech. Off by default; band-limits the
// signal so its WER impact must be A/B'd on real audio before it's a default.
// Never applied to a pinned --device (loopback) capture.
let vpio = CommandLine.arguments.contains("--vpio")

// Read-only permission preflight for the settings checklist. Call this as the
// first operation in main so Swift cannot defer it as an unused lazy global.
// It exits before any audio engine or WebSocket is constructed and never
// requests a grant; the user remains in control of the macOS prompt.
func exitAfterPrintingPermissionStatusIfRequested() {
    guard CommandLine.arguments.contains("--permission-status") else { return }
    let status: String
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized: status = "granted"
    case .denied, .restricted: status = "denied"
    case .notDetermined: status = "not_determined"
    @unknown default: status = "unknown"
    }
    print(status)
    exit(0)
}

// 2026-08-23: the proactive grant path. Until the first real capture, macOS
// never lists Malbit under System Settings → Privacy → Microphone at all,
// which read as "I can't add Malbit to my microphone settings". This raises
// the standard one-time system prompt (a no-op if already determined) so the
// app can request everything up front instead of mid-meeting. Prints the
// resulting status in the same vocabulary as --permission-status.
func exitAfterRequestingPermissionIfRequested() {
    guard CommandLine.arguments.contains("--request-permission") else { return }
    let semaphore = DispatchSemaphore(value: 0)
    var granted = false
    AVCaptureDevice.requestAccess(for: .audio) { ok in
        granted = ok
        semaphore.signal()
    }
    // The prompt waits on the user; give them ample time, then report
    // whatever the authorization state is rather than hanging forever.
    _ = semaphore.wait(timeout: .now() + 120)
    print(granted ? "granted" : {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return "granted"
        case .denied, .restricted: return "denied"
        case .notDetermined: return "not_determined"
        @unknown default: return "unknown"
        }
    }())
    exit(0)
}

func log(_ s: String) { FileHandle.standardError.write(("[miccap] " + s + "\n").data(using: .utf8)!) }

// U9 (meeting-upgrade-plan): every fatal exit prints one machine-parsable
// "MALBIT_ERR <code> <reason>" line so the Rust supervisor (U8) can capture it
// from stderr and the frontend can map it to an actionable message
// (src/lib/micError.ts) instead of a bare "failed to start" toast.
func fail(_ code: Int32, _ reason: String) -> Never {
    log("MALBIT_ERR \(code) \(reason)")
    exit(code)
}

// MARK: - WebSocket client
// Capture transport, durable spool admission and EOS sealing are shared with
// system audio in capture_ws_client.swift.

final class PCMFrameBatcher {
    static let callbackMilliseconds = 20
    static let handoffMilliseconds = 40
    static let handoffBytes = 16_000 * handoffMilliseconds / 1_000 * MemoryLayout<Int16>.size

    private var pending = Data()
    private(set) var callbackBlocks: UInt64 = 0
    private(set) var handoffFrames: UInt64 = 0

    func append(_ pcm: Data, emit: (Data) -> Void) {
        callbackBlocks += 1
        pending.append(pcm)
        while pending.count >= Self.handoffBytes {
            emit(Data(pending.prefix(Self.handoffBytes)))
            pending.removeFirst(Self.handoffBytes)
            handoffFrames += 1
        }
    }

    func flush(emit: (Data) -> Void) {
        if !pending.isEmpty {
            emit(pending)
            pending.removeAll(keepingCapacity: false)
            handoffFrames += 1
        }
    }

    var pendingMilliseconds: Double {
        Double(pending.count) * 1_000.0 / Double(16_000 * MemoryLayout<Int16>.size)
    }
}

// MARK: - CoreAudio input device lookup (Meeting mode's --device)
//
// AVAudioEngine's input node always starts on the system's CURRENT default
// input; there is no AVFoundation API to pick a different one. Redirecting it
// to e.g. BlackHole means reaching one level down to the underlying AudioUnit
// and setting kAudioOutputUnitProperty_CurrentDevice directly — the standard
// (if verbose) CoreAudio pattern for this on macOS.

func findInputDevice(matching needle: String) -> AudioDeviceID? {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDevices,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var dataSize: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize) == noErr,
          dataSize > 0 else { return nil }
    let count = Int(dataSize) / MemoryLayout<AudioDeviceID>.size
    var deviceIDs = [AudioDeviceID](repeating: 0, count: count)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize, &deviceIDs) == noErr
    else { return nil }

    let lowerNeedle = needle.lowercased()
    for id in deviceIDs {
        // Only consider devices that actually expose input streams (a
        // pure-output device can share a name-ish match by coincidence).
        var streamAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain)
        var streamSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &streamAddr, 0, nil, &streamSize) == noErr, streamSize > 0
        else { continue }

        var nameAddr = AudioObjectPropertyAddress(
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var nameRef: Unmanaged<CFString>?
        var nameSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(id, &nameAddr, 0, nil, &nameSize, &nameRef) == noErr,
              let name = nameRef?.takeRetainedValue() as String?
        else { continue }
        if name.lowercased().contains(lowerNeedle) {
            log("matched input device '\(name)' (id \(id)) for '--device \(needle)'")
            return id
        }
    }
    return nil
}

// Read native transport types rather than matching headset marketing names.
func deviceTransport(_ id: AudioDeviceID) -> UInt32? {
    var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyTransportType,
        mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var transport: UInt32 = 0
    var size = UInt32(MemoryLayout<UInt32>.size)
    return AudioObjectGetPropertyData(id, &address, 0, nil, &size, &transport) == noErr ? transport : nil
}
func guardedDefaultMic() -> AudioDeviceID? {
    var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var output: AudioDeviceID = 0
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &output) == noErr,
          let transport = deviceTransport(output),
          transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE else { return nil }
    address.mSelector = kAudioHardwarePropertyDevices
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr else { return nil }
    var devices = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &devices) == noErr else { return nil }
    let candidates: [MicInputCandidate] = devices.compactMap { id in
        var streams = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
            mScope: kAudioObjectPropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
        var bytes: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &streams, 0, nil, &bytes) == noErr, bytes > 0,
              let type = deviceTransport(id) else { return nil }
        return MicInputCandidate(id: id, builtIn: type == kAudioDeviceTransportTypeBuiltIn,
                                 usb: type == kAudioDeviceTransportTypeUSB)
    }
    return preferredNonBluetoothMic(outputBluetooth: true, candidates: candidates)
}

// MARK: - Phase 1B: input-volume check + consented auto-raise
//
// A silently-lowered OS input slider is a real, hard-to-notice cause of quiet
// capture (measured 2026-07-09: the default input was at 27%, producing a
// −36 dBFS recording). We ALWAYS read + log the level and emit a machine-parsable
// "MALBIT_WARN 1 input-volume-low <v>" the Rust supervisor forwards to a toast; we
// only WRITE the slider (to 0.75) when --raise-volume is passed. The scalar lives
// on the input scope, sometimes on the master element (0) and sometimes on the
// first channel element (1) — try both.

func defaultInputDevice() -> AudioDeviceID? {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultInputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var dev = AudioDeviceID(0)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    guard AudioObjectGetPropertyData(
        AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &dev) == noErr,
        dev != 0 else { return nil }
    return dev
}

// Returns (scalar, element) for whichever input element exposes a readable
// volume, or nil if none does.
func readInputVolume(_ dev: AudioDeviceID) -> (Float32, UInt32)? {
    for element: UInt32 in [0, 1] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyVolumeScalar,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: element)
        guard AudioObjectHasProperty(dev, &addr) else { continue }
        var value = Float32(0)
        var size = UInt32(MemoryLayout<Float32>.size)
        if AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, &value) == noErr {
            return (value, element)
        }
    }
    return nil
}

func setInputVolume(_ dev: AudioDeviceID, element: UInt32, _ value: Float32) -> Bool {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyVolumeScalar,
        mScope: kAudioObjectPropertyScopeInput,
        mElement: element)
    var settable: DarwinBoolean = false
    guard AudioObjectIsPropertySettable(dev, &addr, &settable) == noErr, settable.boolValue
    else { return false }
    var v = value
    return AudioObjectSetPropertyData(
        dev, &addr, 0, nil, UInt32(MemoryLayout<Float32>.size), &v) == noErr
}

// Threshold below which we consider the mic "too quiet at the source" and warn.
let LOW_INPUT_VOLUME: Float32 = 0.5
let RAISED_INPUT_VOLUME: Float32 = 0.75

func checkInputVolume(_ dev: AudioDeviceID, raise: Bool) {
    guard let (scalar, element) = readInputVolume(dev) else {
        log("input volume not readable on this device")
        return
    }
    log(String(format: "input device volume scalar: %.2f (element %u)", scalar, element))
    // V7 (Meeting Plan V2): a HIGH slider is a clipping risk (the 2026-07-13
    // evening capture clipped 5.2% of samples). Never RAISE a slider that is
    // already at/above the raise target — auto-raise only rescues a genuinely
    // low slider, it must never push a hot input hotter. (The sidecar clip-ratio
    // monitor surfaces actual clipping to the HUD regardless.)
    guard scalar < LOW_INPUT_VOLUME else { return }
    log(String(format: "MALBIT_WARN 1 input-volume-low %.2f", scalar))
    guard raise, scalar < RAISED_INPUT_VOLUME else { return }
    if setInputVolume(dev, element: element, RAISED_INPUT_VOLUME) {
        log(String(format: "MALBIT_WARN 2 input-volume-raised %.2f->%.2f", scalar, RAISED_INPUT_VOLUME))
    } else {
        log("input volume not settable on this device (left at current level)")
    }
}

// MARK: - mic capture (AVAudioEngine input tap -> 16 kHz mono Int16)

// U10 (meeting-upgrade-plan): notify on default-input change or the redirected
// device dying, instead of silently capturing nothing forever. The handler
// just exits (MALBIT_ERR 9) — the Rust supervisor (U8) restarts this process,
// which re-resolves whatever device is now correct. In-process
// AVAudioEngine format-change reconfiguration is a known crash pit; exit+
// restart is the robust pattern given a supervisor exists.
func watchDeviceAlive(_ deviceID: AudioDeviceID, handler: @escaping () -> Void) {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyDeviceIsAlive,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    AudioObjectAddPropertyListenerBlock(deviceID, &addr, DispatchQueue.main) { _, _ in
        handler()
    }
}

enum MicStartError: Error { case noInputDevice, converterBuildFailed }

final class MicCapturer {
    private let ws: WSClient
    var onRecovery: ((Int32, String) -> Void)?
    private var routeWork: DispatchWorkItem?
    private var routeDebounce = MicRouteDebounce()
    private var preRoll: MicPreRoll?
    private var silenceWatchdog = MicSilenceWatchdog()
    private var nextCaptureTime100ns: UInt64 = 0
    private var captureTimestampValidity = MicCaptureTimestampValidity()
    private var tapInstalled = false
    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let outFormat: AVAudioFormat
    // installTap's callback runs on AVAudioEngine's own audio thread; hopping
    // the conversion + WS send off it (like system_audio_capture.swift's
    // outQueue does for its SCStream callback) keeps that thread free so a
    // slow convert/send call can't cause audio dropouts. The buffer itself is
    // safe to use here: Swift's closure capture keeps it alive via ARC for
    // the duration of this async block.
    private let tapQueue = DispatchQueue(label: "malbit.miccap.audio")
    // Use the same explicit 512-slot bound as the canonical-spool handoff.
    // At the native 20 ms callback cadence this is 10.24 seconds of conversion
    // headroom. Acquisition remains nonblocking: exhaustion is declared and
    // supervised instead of retaining audio without a bound.
    private let tapSlots = DispatchSemaphore(value: captureSpoolAdmissionSlotCount)
    private let batcher = PCMFrameBatcher()
    // A CoreAudio/WebRTC reconfiguration can stop AVAudioEngine without
    // terminating this process.  That exact failure lost all but seven
    // seconds of a 28-minute meeting while the UI kept saying "Listening".
    // Configuration changes trigger an immediate supervised restart; the
    // callback clock is the fallback for any silent engine stop that does not
    // emit the notification.
    private var configurationObserver: NSObjectProtocol?
    private var callbackProgress: CaptureProgressClock?
    private var emittedProgress: CaptureProgressClock?
    private var callbackWatchdog: DispatchSourceTimer?
    private static let callbackStallTimeoutNs: UInt64 = 5_000_000_000
    // Protocol-v3 frames carry the native sample rate per frame; stop()'s
    // final flush has no AVAudioFormat in scope, so the last-seen rate from
    // handle() is kept here for that flush to reuse.
    private var lastNativeSampleRate: UInt32 = 16_000

    init(ws: WSClient) {
        self.ws = ws
        self.outFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    }

    func start(deviceMatch: String?) {
        // Item 98/31 (WP-C7): a denied/restricted mic permission can never
        // succeed by retrying, but until now it surfaced through the SAME
        // exit code (4) as the unrelated, plausibly-transient
        // AVAudioConverter build failure inside buildTapAndStart below --
        // the Rust supervisor (src-tauri/src/supervisor.rs,
        // is_permission_denial_capture_exit) could not tell them apart and
        // burned its whole 3-restart budget (~3.5s) on a denial that would
        // never resolve. AVCaptureDevice.authorizationStatus is a public API
        // (no dlopen/dlsym private-framework trick needed for the mic case,
        // unlike Screen Recording -- see system_audio_capture.swift) and
        // answers this silently, with no OS prompt of its own -- check it
        // before any engine/device work so a known-denied permission fails
        // fast with a dedicated, unambiguous code instead of a generic one.
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .denied, .restricted:
            fail(13, "mic-permission-preflight-denied")
        case .authorized, .notDetermined:
            break
        @unknown default:
            break
        }

        do { preRoll = try MicPreRoll() }
        catch { log("pre-roll allocation failed: \(error)"); fail(4, "mic-preroll-lock-failed") }
        let input = engine.inputNode
        var captureDeviceID: AudioDeviceID? = nil
        // Must redirect the input BEFORE reading outputFormat(forBus:) below —
        // the format (notably sample rate) is a property of whichever device
        // is selected, so reading it first would capture the old device's format.
        let guardedDevice = deviceMatch == nil ? guardedDefaultMic() : nil
        let selectedDevice: AudioDeviceID?
        if let needle = deviceMatch {
            guard let explicit = findInputDevice(matching: needle) else { fail(6, "device-not-found") }
            selectedDevice = explicit
        } else { selectedDevice = guardedDevice }
        if let deviceID = selectedDevice {
            guard let audioUnit = input.audioUnit else {
                fail(7, "no-audio-unit")
            }
            var devID = deviceID
            let status = AudioUnitSetProperty(
                audioUnit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                &devID, UInt32(MemoryLayout<AudioDeviceID>.size))
            guard status == noErr else {
                fail(8, "device-redirect-failed")
            }
            captureDeviceID = deviceID
            watchDeviceAlive(deviceID) { [weak self] in self?.scheduleRouteRecovery() }
            if guardedDevice != nil {
                log("Bluetooth output protected: built-in/USB mic selected; explicit --device overrides")
            }
        } else {
            captureDeviceID = defaultInputDevice()
        }

        // Automatic capture reevaluates anti-HFP on either default route change.
        // Explicit device pins remain independent of unrelated default routes.
        guard watchMicDefaultRoutes(explicitDevice: deviceMatch != nil, handler: { [weak self] in
            self?.scheduleRouteRecovery()
        }) == noErr else { fail(8, "mic-route-listener-failed") }

        // Phase 1B: warn on (and, with --raise-volume, fix) a low OS input
        // slider for whichever device we ended up capturing.
        if let vdev = captureDeviceID {
            checkInputVolume(vdev, raise: raiseVolume)
        }

        // V25 (Meeting Plan V2): log the OS mic mode so a user-flipped Voice
        // Isolation (which suppresses far-field speakers — the opposite of what a
        // 7-person room needs) is diagnosable from debug.log instead of
        // masquerading as a capture regression. Read-only observation of the
        // Control Center choice; there is no programmatic way to set it.
        if #available(macOS 12.0, *) {
            let mode = AVCaptureDevice.preferredMicrophoneMode
            let modeName: String
            switch mode {
            case .standard: modeName = "standard"
            case .wideSpectrum: modeName = "wideSpectrum"
            case .voiceIsolation: modeName = "voiceIsolation"
            @unknown default: modeName = "unknown"
            }
            log("OS mic mode = \(modeName) (keep 'standard' for far-field rooms)")
            if mode == .voiceIsolation {
                log("MALBIT_WARN 3 mic-mode-voice-isolation")
            }
        }

        // Phase 1A: enable Apple voice-processing (AEC/NS/AGC) BEFORE reading the
        // input format (VP changes the input bus format). Never on a pinned
        // loopback device. On any failure, fall through to raw capture.
        var vpEnabled = false
        if vpio && deviceMatch == nil && guardedDevice == nil {
            _ = engine.outputNode  // instantiate the output node so VP links the I/O units
            do {
                try input.setVoiceProcessingEnabled(true)
                vpEnabled = true
                if #available(macOS 14.0, *) {
                    // Without this, VP DUCKS other audio playing on the output —
                    // i.e. the meeting audio we may be capturing. Keep ducking off.
                    input.voiceProcessingOtherAudioDuckingConfiguration =
                        AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                            enableAdvancedDucking: false, duckingLevel: .min)
                }
                input.isVoiceProcessingAGCEnabled = true
                log("VPIO enabled (AEC+NS+AGC)")
            } catch {
                log("MALBIT_WARN 3 vpio-enable-failed \(error)")
            }
        } else if vpio {
            log("--vpio ignored: explicit --device capture never uses VPIO")
        }

        // Build the converter + tap and start the engine. Factored into a local
        // so the VPIO path can retry once with VP disabled if the engine refuses
        // to start (a known VP+I/O-mismatch failure) instead of exiting into a
        // supervisor restart loop that would just re-enable VP and fail again.
        func buildTapAndStart() throws {
            // Query the node's CURRENT output format (after voice processing
            // reshaped it) and reject an unusable one here: installTap would
            // raise an uncatchable NSException and abort the process, which
            // skipped the no-VPIO retry below and looped under the supervisor.
            let inFormat = input.outputFormat(forBus: 0)
            if !micTapFormatUsable(sampleRate: inFormat.sampleRate, channelCount: inFormat.channelCount) {
                throw MicStartError.noInputDevice
            }
            converter = AVAudioConverter(from: inFormat, to: outFormat)
            guard let conv = converter else {
                throw MicStartError.converterBuildFailed
            }
            // U13 (meeting-upgrade-plan): default AVAudioConverter quality loses
            // bandwidth on non-integer downsample ratios (e.g. 48k -> 16k); Whisper
            // is sensitive to sibilant/fricative aliasing, especially in Korean.
            conv.sampleRateConverterQuality = .max
            conv.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering

            input.removeTap(onBus: 0)  // safe if none installed; needed before a retry
            // Ask CoreAudio for a 20 ms native callback block instead of the
            // old fixed 4096-frame request (~85 ms at 48 kHz). The callback
            // only retains the AVAudio buffer and hops to tapQueue; conversion,
            // batching, and networking all happen off the audio thread.
            let callbackFrames = AVAudioFrameCount(
                max(1.0, (inFormat.sampleRate * Double(PCMFrameBatcher.callbackMilliseconds) / 1_000.0).rounded())
            )
            let startedAt = DispatchTime.now().uptimeNanoseconds
            callbackProgress = CaptureProgressClock(startedAt: startedAt)
            emittedProgress = CaptureProgressClock(startedAt: startedAt)
            input.installTap(onBus: 0, bufferSize: callbackFrames, format: nil) { [weak self] buffer, time in
                guard let self = self else { return }
                // This is a DATA-FLOW heartbeat, not an energy meter.  A
                // buffer of all zeroes proves capture is alive just as well as
                // speech does; only a missing callback is a stalled engine.
                self.callbackProgress?.noteProgress(
                    at: DispatchTime.now().uptimeNanoseconds)
                // Nonblocking admission (timeout .now()): the real-time audio
                // thread never waits. The 16 kHz helper spool cannot recreate
                // a native callback that never entered conversion, so slot
                // exhaustion is terminal: continuing would silently violate
                // the append-before-send authority.
                guard self.tapSlots.wait(timeout: .now()) == .success else {
                    fail(
                        captureProtocolV3ExitSpoolFailed,
                        "capture-spool-preconversion-overflow")
                }
                self.tapQueue.async {
                    defer { self.tapSlots.signal() }
                    self.handle(buffer: buffer, inFormat: inFormat, hostTimeNs: time.isHostTimeValid ? captureHostTicksToNs(time.hostTime) : 0)
                }
            }
            tapInstalled = true
            try engine.start()
            // Only reachable after a genuinely successful engine.start(), and
            // (per main's startup ordering below) only after the sidecar
            // already authorized this session with capture_start — so this
            // is never speculative.
            ws.sendCaptureStarted()
            startCaptureWatchdogs()
            log("mic capture started (\(inFormat.sampleRate.rounded()) Hz -> 16 kHz mono)")
        }

        func failStart(_ error: Error) -> Never {
            switch error {
            case MicStartError.noInputDevice: fail(3, "no-input-device")
            case MicStartError.converterBuildFailed: fail(4, "converter-build-failed")
            default:
                log("engine.start() threw \(error) — this is the usual shape of a denied mic permission")
                fail(5, "engine-start-failed")
            }
        }

        do {
            try buildTapAndStart()
        } catch {
            if vpEnabled {
                log("MALBIT_WARN 4 vpio-start-failed-retrying-raw \(error)")
                try? input.setVoiceProcessingEnabled(false)
                vpEnabled = false
                do {
                    try buildTapAndStart()
                } catch {
                    log("engine.start() threw again after disabling VPIO \(error)")
                    failStart(error)
                }
            } else {
                failStart(error)
            }
        }
    }

    private func requestRecovery(_ code: Int32, _ reason: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            log("AudioEvent StreamStalled \(reason)")
            self.onRecovery?(code, reason)
        }
    }
    private func scheduleRouteRecovery() {
        routeWork?.cancel()
        routeDebounce.notify(at: DispatchTime.now().uptimeNanoseconds)
        let work = DispatchWorkItem { [weak self] in
            guard let self = self, self.routeDebounce.consume(at: DispatchTime.now().uptimeNanoseconds) else { return }
            log("AudioEvent DeviceChanged")
            self.onRecovery?(9, "device-changed")
        }
        routeWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(500), execute: work)
    }

    private func startCaptureWatchdogs() {
        if let observer = configurationObserver {
            NotificationCenter.default.removeObserver(observer)
        }
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: .main
        ) { [weak self] _ in
            // AVAudioEngine does not recover an installed input tap after an
            // I/O-unit reconfiguration.  Exit loudly so the existing Rust
            // supervisor respawns a fresh graph under a new stream epoch.
            // Some benign graph changes leave the engine running; in that
            // case the callback clock below is the authority and avoids a
            // needless restart. The incident class we are protecting against
            // has isRunning=false immediately after this notification.
            guard let self = self, !self.engine.isRunning else { return }
            self.scheduleRouteRecovery()
        }

        callbackWatchdog?.cancel()
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + 1.0, repeating: 1.0)
        timer.setEventHandler { [weak self] in
            guard let self = self else { return }
            if !self.engine.isRunning {
                self.scheduleRouteRecovery()
                return
            }
            let now = DispatchTime.now().uptimeNanoseconds
            if self.callbackProgress?.isStalled(
                at: now, timeoutNs: Self.callbackStallTimeoutNs) == true {
                self.requestRecovery(11, "capture-callback-stalled")
            }
            if self.emittedProgress?.isStalled(
                at: now, timeoutNs: Self.callbackStallTimeoutNs) == true {
                self.requestRecovery(12, "capture-output-stalled")
            }
        }
        callbackWatchdog = timer
        timer.resume()
    }

    private func handle(buffer: AVAudioPCMBuffer, inFormat: AVAudioFormat, hostTimeNs: UInt64) {
        let formatDrift = buffer.format != inFormat
        let inFormat = buffer.format
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else {
            fail(captureProtocolV3ExitSpoolFailed, "mic-invalid-native-format")
        }
        if formatDrift {
            converter = AVAudioConverter(from: inFormat, to: outFormat)
            converter?.sampleRateConverterQuality = .max
        }
        guard let converter = converter else { fail(captureProtocolV3ExitSpoolFailed, "mic-converter-unavailable") }
        var allExactZero = true
        if let channels = buffer.floatChannelData {
            let channelCount = inFormat.isInterleaved ? 1 : Int(inFormat.channelCount)
            let samplesPerChannel = Int(buffer.frameLength) * (inFormat.isInterleaved ? Int(inFormat.channelCount) : 1)
            for channel in 0..<channelCount {
                for frame in 0..<samplesPerChannel where channels[channel][frame] != 0 {
                    allExactZero = false
                    break
                }
            }
        } else { allExactZero = false }
        let silentStall = silenceWatchdog.stalled(allZero: allExactZero,
            frames: Int(buffer.frameLength), sampleRate: inFormat.sampleRate)
        let ratio = outFormat.sampleRate / inFormat.sampleRate
        let outCap = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 16
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCap) else { return }

        var supplied = false
        var convErr: NSError?
        converter.convert(to: outBuf, error: &convErr) { _, status in
            if supplied { status.pointee = .noDataNow; return nil }
            supplied = true
            status.pointee = .haveData
            return buffer
        }
        if let convErr = convErr { log("convert err: \(convErr)"); return }
        guard outBuf.frameLength > 0, let ch = outBuf.int16ChannelData else { return }
        let n = Int(outBuf.frameLength)
        let samples = UnsafeBufferPointer(start: ch[0], count: n)
        preRoll?.append(samples)
        // Preserve every canonical sample, including the all-zero interval.
        // Recovery is requested only after this block is durably admitted.
        let data = Data(bytes: ch[0], count: n * MemoryLayout<Int16>.size)
        let nativeRate = UInt32(inFormat.sampleRate.rounded())
        lastNativeSampleRate = nativeRate
        let startsNewBatch = batcher.pendingMilliseconds == 0
        captureTimestampValidity.beginBuffer(hostTimeValid: hostTimeNs > 0, startsNewBatch: startsNewBatch)
        if startsNewBatch { nextCaptureTime100ns = hostTimeNs > 0 ? captureHostTime100ns(hostTimeNs) : captureContinuousTime100ns() }
        batcher.append(data) { [weak self, ws] frame in
            self?.emittedProgress?.noteProgress(
                at: DispatchTime.now().uptimeNanoseconds)
            guard let self = self else { return }
            ws.sendCaptureFrame(pcm: frame, nativeSampleRate: nativeRate, captureTime100ns: self.nextCaptureTime100ns,
                                frameFlags: self.captureTimestampValidity.timestampError ? captureProtocolV3FlagTimestampError : 0)
            self.nextCaptureTime100ns += UInt64(frame.count / 2) * 625
        }
        if silentStall { requestRecovery(11, "mic-exact-zero-stalled") }
        if formatDrift || hostTimeNs == 0 { requestRecovery(11, "mic-sample-rate-or-host-time-invalid") }
    }

    func stop() {
        routeWork?.cancel(); routeWork = nil
        callbackWatchdog?.cancel()
        callbackWatchdog = nil
        if let observer = configurationObserver {
            NotificationCenter.default.removeObserver(observer)
            configurationObserver = nil
        }
        if tapInstalled { engine.inputNode.removeTap(onBus: 0); tapInstalled = false }
        engine.stop()
        tapQueue.sync {
            let nativeRate = lastNativeSampleRate
            batcher.flush { [ws] frame in
                ws.sendCaptureFrame(pcm: frame, nativeSampleRate: nativeRate, captureTime100ns: self.nextCaptureTime100ns,
                                    frameFlags: self.captureTimestampValidity.timestampError ? captureProtocolV3FlagTimestampError : 0)
            }
            log("capture_metrics callback_blocks=\(batcher.callbackBlocks) handoff_frames=\(batcher.handoffFrames) pending_ms=\(batcher.pendingMilliseconds)")
        }
    }
}

// MARK: - main
//
// @main + -parse-as-library (audiocap/build.sh) rather than implicit
// top-level-file execution: swiftc only allows the latter for a true
// single-file compilation, and this binary now also compiles the shared
// capture_protocol_v3.swift.
@main
struct MicCaptureMain {
    static func startFileCapture(_ path: String, ws: WSClient) -> DispatchSourceTimer {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(
                forReading: URL(fileURLWithPath: path),
                commonFormat: .pcmFormatInt16, interleaved: true)
        } catch {
            fail(11, "acceptance-file-unreadable")
        }
        let format = file.processingFormat
        guard format.sampleRate == 16_000, format.channelCount == 1, file.length > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 512) else {
            fail(11, "acceptance-file-must-be-16khz-mono")
        }
        ws.sendCaptureStarted()
        let silence = Data(repeating: 0, count: 512 * 2)
        var silenceFramesRemaining = 64
        var captureTime = captureContinuousTime100ns()
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + .milliseconds(32), repeating: .milliseconds(32))
        timer.setEventHandler {
            // Unlike a live device, replay can pause without losing audio.
            // Do not read the next file block until the transport can accept it.
            let remaining = file.length - file.framePosition
            let samples = remaining == 0 ? 512 : Int(min(remaining, 512))
            guard ws.canAdmitReplayFrame(byteCount: samples * 2) else { return }
            if remaining == 0 {
                if silenceFramesRemaining == 64 {
                    log("MALBIT_ACCEPTANCE_INPUT_END_MS=\(Date().timeIntervalSince1970 * 1000)")
                }
                if silenceFramesRemaining == 0 {
                    timer.cancel()
                } else {
                    ws.sendCaptureFrame(pcm: silence, nativeSampleRate: 16_000,
                                        captureTime100ns: captureTime)
                    captureTime += 512 * 625
                    silenceFramesRemaining -= 1
                }
                return
            }
            do { try file.read(into: buffer) }
            catch { fail(11, "acceptance-file-read-failed") }
            guard buffer.frameLength > 0 else {
                fail(11, "acceptance-file-ended-early")
            }
            guard let samples = buffer.int16ChannelData?[0] else {
                fail(11, "acceptance-file-pcm-unavailable")
            }
            ws.sendCaptureFrame(
                pcm: Data(bytes: samples, count: Int(buffer.frameLength) * 2),
                nativeSampleRate: 16_000, captureTime100ns: captureTime)
            captureTime += UInt64(buffer.frameLength) * 625
        }
        timer.resume()
        return timer
    }

    static func main() {
        exitAfterPrintingPermissionStatusIfRequested()
        exitAfterRequestingPermissionIfRequested()

        // Protocol-v3 identity: the Rust supervisor mints one session UUID
        // per recording (src-tauri/src/lib.rs, shared with the frontend's
        // own `start` message) and a monotonically increasing stream epoch
        // per (re)start of this helper. Both are optional on the command
        // line so a manual/dev invocation still works (see
        // parseCaptureSessionArgs in capture_protocol_v3.swift).
        let captureSession: CaptureSessionArgs
        do {
            captureSession = try parseCaptureSessionArgs(
                sessionID: argValue("--session-id"), streamEpoch: argValue("--stream-epoch"))
        } catch {
            fail(captureProtocolV3ExitInvalidSessionArgs, "invalid-capture-session-args")
        }

        let ws = WSClient(
            port: port,
            token: token,
            queueLabel: "malbit.miccap.websocket-writer",
            logger: log,
            fatalHandler: fail)
        // MicCapturer's init never touches AVAudioEngine (only start() does),
        // so it's created here — before the authorization wait below — so a
        // SIGTERM arriving during that wait is still handled gracefully
        // (cap.stop() on a never-started engine is a safe no-op) instead of
        // falling through to the OS default (immediate, no-cleanup exit).
        let cap = MicCapturer(ws: ws)
        let shutdownGate = CaptureShutdownGate()
        var ownedStopRequested = false
        let shutdownCapture: (Int32?, String?) -> Void = { code, reason in
            guard shutdownGate.begin() else { return }
            if ownedStopRequested && ws.cancelBeforeAuthorizedStart() {
                exit(captureProtocolV3ExitCancelledBeforeStart)
            }
            if let code = code, let reason = reason {
                // The Rust supervisor classifies environmental codes 9/10
                // separately from genuine crashes. A sleep exit is sealed
                // first, then restarted in a fresh epoch after wake.
                log("MALBIT_ERR \(code) \(reason)")
            }
            cap.stop()
            ws.sendCaptureEOS()
            if !ws.awaitCleanEOS(timeoutSeconds: 3) {
                fail(captureProtocolV3ExitSpoolFailed, "capture-tail-recovery-required")
            }
            ws.close()
            exit(code ?? 0)
        }

        cap.onRecovery = { code, reason in shutdownCapture(code, reason) }

        let ownedStop = CaptureOwnedStopInput()
        if CommandLine.arguments.contains("--owned-stop-pipe") {
            do { try ownedStop.install { ownedStopRequested = true; shutdownCapture(nil, nil) } }
            catch { fail(captureProtocolV3ExitSpoolFailed, "owned-stop-pipe-unavailable") }
        }
        // Readiness cannot advertise owned control before its reader exists.
        ws.connect(
            source: "mic", sessionID: captureSession.sessionID, streamEpoch: captureSession.streamEpoch,
            capabilities: CaptureCapabilities(
                backend: "macos-coreaudio", deviceID: deviceMatch ?? "default", loopback: false),
            traceOutput: argValue("--trace-output"))
        defer { withExtendedLifetime(ownedStop) {} }

        signal(SIGTERM, SIG_IGN)
        let sigSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        sigSrc.setEventHandler {
            shutdownCapture(nil, nil)
        }
        sigSrc.resume()

        // AVAudioEngine has no defined promise that an installed input tap
        // survives laptop sleep. Seal this exact epoch before sleep and let
        // the supervisor open a fresh graph/epoch after wake.
        _ = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.willSleepNotification,
            object: nil,
            queue: .main
        ) { _ in
            shutdownCapture(10, "system-will-sleep")
        }

        // Mirrors the Windows helper: the mic is never opened before the
        // sidecar has both registered this connection (hello_ack) and
        // authorized this session to record (capture_start) — closing the
        // race where first packets could be captured/lost before the durable
        // session exists, or before every requested channel of a dual
        // (mic+system) session is known.
        guard ws.awaitHelloAck(timeoutSeconds: 30) else {
            fail(captureProtocolV3ExitHelloNotAcknowledged, "capture-hello-not-acknowledged")
        }
        guard ws.awaitCaptureStart(timeoutSeconds: 30) else {
            fail(captureProtocolV3ExitNotAuthorized, "capture-not-authorized")
        }

        // A blocked device open / engine start (cold CoreAudio right after a
        // fresh app launch) never reaches the post-start watchdogs, and the
        // live process would never be restarted by the supervisor. Exit
        // instead so it respawns the helper under a new stream epoch.
        let startWatchdog = DispatchWorkItem { fail(11, "mic-start-timeout") }
        DispatchQueue.global().asyncAfter(deadline: .now() + 20, execute: startWatchdog)
        let fileCapture: DispatchSourceTimer?
        if let path = argValue("--acceptance-file") {
            fileCapture = startFileCapture(path, ws: ws)
        } else {
            fileCapture = nil
            cap.start(deviceMatch: deviceMatch)
        }
        defer { withExtendedLifetime(fileCapture) {} }
        startWatchdog.cancel()
        guard ws.awaitCaptureStartedAck(timeoutSeconds: 15) else {
            fail(
                captureProtocolV3ExitStartedNotAcknowledged,
                "capture-start-not-acknowledged")
        }

        // Keep the process alive servicing the main dispatch queue (SIGTERM
        // source, EOS/shutdown work) AND the main run loop. The run loop is
        // what actually delivers the sleep notification registered above;
        // `dispatchMain()`, which this replaced, services only the queue and
        // left that observer permanently inert (see captureServiceMainThread).
        captureServiceMainThread()
    }
}
