// swift-tools-version: 5.9
import PackageDescription
let package = Package(
    name: "MalbitAudioCapture",
    platforms: [.macOS(.v13)],
    products: [.executable(name: "system-audio-capture", targets: ["SystemAudioCapture"])],
    targets: [
        .target(name: "AudioTapRing", path: "AudioTapRing", exclude: ["ring_test.c"], publicHeadersPath: "include"),
        .executableTarget(name: "SystemAudioCapture", dependencies: ["AudioTapRing"], path: ".",
            exclude: ["AudioTapRing", "meeting-activity", "mic-capture", "resource-monitor", "screen-names", "speech-draft", "system-audio-capture", "tests", "fixtures", "build.sh", "capture_send_queue_test.swift", "capture_spool_test.swift", "capture_ws_client_test.swift", "mic_capture.swift", "mic_capture_policy.swift", "mic_capture_policy_test.swift", "meeting_activity.swift", "resource_monitor.m", "screen_names.swift", "speech_draft.swift"],
            sources: ["capture_protocol_v3.swift", "capture_spool.swift", "capture_ws_client.swift", "system_audio_capture.swift", "system_capture_policy.swift", "process_tap_capture.swift"],
            linkerSettings: [.linkedFramework("CoreAudio"), .linkedFramework("ScreenCaptureKit"), .linkedFramework("AVFoundation"), .linkedFramework("CoreMedia"), .linkedFramework("AppKit")])
    ])
