// speech_draft.swift — V22 (Meeting Plan V2): Apple SpeechAnalyzer draft-ASR
// helper. Streams fast, VOLATILE Korean/English captions for an utterance still
// in progress, so the HUD can show a ~0.4 s rough draft before the Whisper
// final lands (docs/research/2026-07-14/03-realtime-streaming.md §7.2).
//
// Two modes:
//   (default)  read framed PCM from stdin, emit NDJSON events to stdout.
//   --file <wav>   transcribe a wav and emit the same events (validation).
//
// stdin frame (FROZEN — sidecar/draft_asr.py writes exactly this):
//   [u32 LE N = PCM byte count][u64 LE session sample offset][N bytes int16 LE PCM @16k mono]
// stdout NDJSON: {"type":"ready"} | {"type":"volatile","t0":s,"t1":s,"text":..}
//                | {"type":"final","t0":s,"t1":s,"text":..}
// stderr: logs + "MALBIT_ERR <code> <reason>" on fatal exit (U9 pattern).
//
// 100% on-device (Apple Speech models; a missing locale pack is installed by
// macOS through the Speech asset API, once). No other network use.

import Foundation
@preconcurrency import AVFoundation
import Speech
import Synchronization
import ApplicationServices

func argValue(_ name: String) -> String? {
    let a = CommandLine.arguments
    for (i, x) in a.enumerated() where x == name && i + 1 < a.count { return a[i + 1] }
    return nil
}

// Shared admission used by the dictation path; a cancelled hold cannot be revived.
struct DictationHold {
    private(set) var cancelled = false
    private(set) var released = false
    private(set) var ended = false
    mutating func observeFocus(_ unchanged: Bool) { cancelled = cancelled || !unchanged }
    mutating func release(_ command: String) { ended = true; released = command == "stop\n" }
    func admits(_ text: String) -> Bool { released && !cancelled && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
}

func dictationProcessMatches(_ expected: pid_t, _ actual: pid_t) -> Bool { expected > 0 && expected == actual }

if CommandLine.arguments.contains("--dictation-policy-self-test") {
    precondition(dictationProcessMatches(123, 123))
    precondition(!dictationProcessMatches(123, 456), "focused app must match keydown app")
    precondition(!dictationProcessMatches(0, 0))
    var hold = DictationHold()
    precondition(!hold.ended)
    precondition(!hold.admits("hello"), "must wait for explicit release")
    hold.release("stop\n")
    precondition(hold.ended)
    precondition(hold.admits("안녕하세요 20 Nm"))
    precondition(!hold.admits(" \n"))
    hold.observeFocus(false)
    hold.observeFocus(true)
    precondition(!hold.admits("hello"), "focus loss must remain cancelled after focus returns")
    var eof = DictationHold()
    eof.release("")
    precondition(!eof.admits("hello"), "EOF cancels rather than inserts")
    print("dictation policy checks passed")
    exit(0)
}

let localeId = argValue("--locale") ?? "ko-KR"
let filePath = argValue("--file")

func log(_ s: String) { FileHandle.standardError.write(("[speechdraft] " + s + "\n").data(using: .utf8)!) }
func fail(_ code: Int32, _ reason: String) -> Never { log("MALBIT_ERR \(code) \(reason)"); exit(code) }

let outLock = NSLock()
func emit(_ obj: [String: Any]) {
    guard let d = try? JSONSerialization.data(withJSONObject: obj) else { return }
    outLock.lock(); FileHandle.standardOutput.write(d)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!); outLock.unlock()
}

// 16 kHz mono Int16 <-> the analyzer's preferred format.
let SR = 16000.0
let utteranceBaseSampleOffset = Mutex<UInt64?>(nil)

func makeBuffer(fromInt16 pcm: Data) -> AVAudioPCMBuffer? {
    let n = pcm.count / 2
    guard n > 0,
          let fmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: SR,
                                  channels: 1, interleaved: true),
          let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(n))
    else { return nil }
    buf.frameLength = AVAudioFrameCount(n)
    pcm.withUnsafeBytes { raw in
        if let src = raw.baseAddress, let dst = buf.int16ChannelData {
            memcpy(dst[0], src, n * 2)
        }
    }
    return buf
}

// AX selected-text replacement preserves the clipboard and never synthesizes keys.
// The parent retains the keydown AX element and owns final insertion. This local
// snapshot only cancels capture if focus changes after helper admission.
// shortcut: fields without readable value/selection fail closed; broaden only after app qualification.
struct DictationTarget {
    let element: AXUIElement
    let expectedPID: pid_t
    let value: String
    let range: CFRange

    static func capture(expectedPID: pid_t) -> DictationTarget? {
        guard AXIsProcessTrusted() else { return nil }
        let system = AXUIElementCreateSystemWide()
        guard AXUIElementSetMessagingTimeout(system, 0.05) == .success else { return nil }
        var focused: CFTypeRef?
        guard AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute as CFString, &focused) == .success,
              let focused, CFGetTypeID(focused) == AXUIElementGetTypeID() else { return nil }
        let element = focused as! AXUIElement
        guard AXUIElementSetMessagingTimeout(element, 0.05) == .success else { return nil }
        var focusedPID: pid_t = 0
        guard AXUIElementGetPid(element, &focusedPID) == .success,
              dictationProcessMatches(expectedPID, focusedPID) else { return nil }
        func attribute(_ name: String) -> CFTypeRef? {
            var result: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, name as CFString, &result) == .success else { return nil }
            return result
        }
        guard (attribute(kAXSubroleAttribute) as? String) != kAXSecureTextFieldSubrole,
              let value = attribute(kAXValueAttribute) as? String,
              let selection = attribute(kAXSelectedTextRangeAttribute),
              CFGetTypeID(selection) == AXValueGetTypeID() else { return nil }
        var range = CFRange()
        var settable: DarwinBoolean = false
        guard AXValueGetValue(selection as! AXValue, .cfRange, &range),
              AXUIElementIsAttributeSettable(element, kAXSelectedTextAttribute as CFString, &settable) == .success,
              settable.boolValue else { return nil }
        return DictationTarget(element: element, expectedPID: expectedPID, value: value, range: range)
    }

    func unchanged() -> Bool {
        guard let current = Self.capture(expectedPID: expectedPID) else { return false }
        return CFEqual(element, current.element) && value == current.value
            && range.location == current.range.location && range.length == current.range.length
    }
}

func runDictation() async throws {
    guard let rawPID = argValue("--expected-pid"), let expectedPID = pid_t(rawPID), expectedPID > 0
    else { fail(13, "dictation_keydown_app_unavailable") }
    let parent = getppid()
    guard parent > 1 else { fail(15, "dictation_owner_unavailable") }
    let state = Mutex((hold: DictationHold(), text: ""))
    let (commands, commandReady) = AsyncStream.makeStream(of: String.self)
    DispatchQueue.global().async {
        let bytes = FileHandle.standardInput.readDataToEndOfFile()
        let command = String(data: bytes, encoding: .utf8) ?? ""
        state.withLock { $0.hold.release(command) }
        commandReady.yield(command)
        commandReady.finish()
    }
    // SpeechAnalyzer is on-device; SFSpeechRecognizer server authorization does not apply.
    // Never prompt or open the microphone before all admission checks pass.
    guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
          let target = DictationTarget.capture(expectedPID: expectedPID) else { fail(13, "dictation_permissions_or_focus_unavailable") }
    let locale = Locale(identifier: localeId)
    let installed = await SpeechTranscriber.installedLocales
    guard installed.contains(where: { $0.identifier(.bcp47) == locale.identifier(.bcp47) })
    else { fail(12, "assets_missing") }
    let transcriber = SpeechTranscriber(locale: locale, transcriptionOptions: [], reportingOptions: [], attributeOptions: [])
    guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
    else { fail(12, "dictation_format_unavailable") }
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let (input, continuation) = AsyncStream.makeStream(of: AnalyzerInput.self)
    let reader = Task {
        for try await result in transcriber.results where result.isFinal {
            let text = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
            state.withLock { if !text.isEmpty { $0.text += ($0.text.isEmpty ? "" : " ") + text } }
        }
    }
    try await analyzer.start(inputSequence: input)
    guard getppid() == parent, state.withLock({ !$0.hold.ended }) else { fail(15, "dictation_cancelled_before_capture") }
    let engine = AVAudioEngine()
    let microphone = engine.inputNode
    let sourceFormat = microphone.outputFormat(forBus: 0)
    guard let converter = AVAudioConverter(from: sourceFormat, to: format) else { fail(14, "dictation_converter_unavailable") }
    microphone.installTap(onBus: 0, bufferSize: 1024, format: sourceFormat) { buffer, _ in
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * format.sampleRate / sourceFormat.sampleRate + 16)
        guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return }
        var fed = false
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return buffer
        }
        if error == nil && output.frameLength > 0 { continuation.yield(AnalyzerInput(buffer: output)) }
        else { state.withLock { $0.hold.observeFocus(false) } }
    }
    var tapInstalled = true
    defer { engine.stop(); if tapInstalled { microphone.removeTap(onBus: 0) }; continuation.finish() }
    guard getppid() == parent, target.unchanged(), state.withLock({ !$0.hold.ended }) else { fail(13, "dictation_focus_changed_or_released") }
    try engine.start()
    let began = DispatchTime.now().uptimeNanoseconds
    let watcher = Task {
        while !Task.isCancelled {
            if getppid() != parent || DispatchTime.now().uptimeNanoseconds - began > 70_000_000_000 {
                fail(15, "dictation_owner_unavailable_or_timeout")
            }
            if !target.unchanged() {
                state.withLock { $0.hold.observeFocus(false) }
                engine.stop()
                continuation.finish()
                fail(15, "dictation_focus_changed")
            }
            try? await Task.sleep(nanoseconds: 25_000_000)
        }
    }
    for await _ in commands { break }
    engine.stop()
    microphone.removeTap(onBus: 0)
    tapInstalled = false
    state.withLock { $0.hold.observeFocus(target.unchanged()) }
    continuation.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    try await reader.value
    watcher.cancel()
    await watcher.value
    let result = state.withLock { $0.hold.admits($0.text) ? $0.text : nil }
    guard let result else { fail(15, "dictation_cancelled_or_empty") }
    emit(["type": "dictation_result", "text": result])
}

func run() async throws {
        let locale = Locale(identifier: localeId)
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults],
            attributeOptions: [.audioTimeRange])

        // If this locale's speech assets are not installed yet, ask the Speech
        // framework to install them (macOS performs the download; nothing
        // about the meeting leaves the machine). While it runs, the sidecar's
        // frames wait in the pipe. If the install cannot complete, exit with
        // the existing error and the sidecar carries on with finals only.
        let installed = await Set(SpeechTranscriber.installedLocales.map { $0.identifier(.bcp47) })
        if !installed.contains(locale.identifier(.bcp47)) {
            guard let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) else {
                fail(12, "assets_missing")
            }
            log("installing speech assets for \(localeId)")
            let progress = request.progress
            let reporter = Task {
                while !Task.isCancelled {
                    log("speech assets \(localeId): \(Int(progress.fractionCompleted * 100))%")
                    try? await Task.sleep(nanoseconds: 5_000_000_000)
                }
            }
            do { try await request.downloadAndInstall() }
            catch {
                reporter.cancel()
                log("speech asset install failed: \(error)")
                fail(12, "assets_missing")
            }
            reporter.cancel()
            log("speech assets installed for \(localeId)")
        }

        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let bestFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
        log("bestFormat=\(bestFormat.map { "\($0.sampleRate)Hz ch\($0.channelCount) \($0.commonFormat.rawValue)" } ?? "nil")")

        let converter: AVAudioConverter?
        if let bf = bestFormat,
           let inFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: SR,
                                     channels: 1, interleaved: true) {
            converter = AVAudioConverter(from: inFmt, to: bf)
        } else {
            converter = nil
        }

        func convert(_ buf: AVAudioPCMBuffer) -> AVAudioPCMBuffer {
            guard let conv = converter, let bf = bestFormat else { return buf }
            let ratio = bf.sampleRate / SR
            let cap = AVAudioFrameCount(Double(buf.frameLength) * ratio + 16)
            guard let out = AVAudioPCMBuffer(pcmFormat: bf, frameCapacity: cap) else { return buf }
            var fed = false
            var err: NSError?
            conv.convert(to: out, error: &err) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true; status.pointee = .haveData; return buf
            }
            return out
        }

        // Result reader: emit volatile/final NDJSON.
        let reader = Task {
            do {
                for try await result in transcriber.results {
                    let text = String(result.text.characters)
                    let r = result.range
                    let t0 = r.start.seconds.isFinite ? r.start.seconds : 0.0
                    let t1 = r.end.seconds.isFinite ? r.end.seconds : 0.0
                    let base = utteranceBaseSampleOffset.withLock { $0 ?? 0 }
                    emit(["type": result.isFinal ? "final" : "volatile",
                          "t0": t0, "t1": t1,
                          "sample_start": base + UInt64(max(0, t0 * SR)),
                          "sample_end": base + UInt64(max(0, t1 * SR)),
                          "emitted_monotonic_ns": DispatchTime.now().uptimeNanoseconds,
                          "text": text])
                }
            } catch { log("results stream ended: \(error)") }
        }

        let (inputSeq, inputCont) = AsyncStream.makeStream(of: AnalyzerInput.self)
        try await analyzer.start(inputSequence: inputSeq)
        emit(["type": "ready"])
        log("ready (locale=\(localeId), fileMode=\(filePath != nil))")

        if let fp = filePath {
            // Validation mode: stream the wav in ~0.5 s chunks.
            let file = try AVAudioFile(forReading: URL(fileURLWithPath: fp))
            let inFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: SR,
                                      channels: 1, interleaved: true)!
            let conv2 = AVAudioConverter(from: file.processingFormat, to: inFmt)!
            let chunk = AVAudioFrameCount(SR * 0.5)
            var fed = 0
            while true {
                guard let src = AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                                 frameCapacity: chunk) else { break }
                do { try file.read(into: src, frameCount: chunk) }
                catch { log("file.read ended: \(error)"); break }
                if src.frameLength == 0 { break }
                fed += 1
                guard let mono = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: chunk + 16)
                else { break }
                var fed = false; var e: NSError?
                conv2.convert(to: mono, error: &e) { _, s in
                    if fed { s.pointee = .noDataNow; return nil }
                    fed = true; s.pointee = .haveData; return src
                }
                inputCont.yield(AnalyzerInput(buffer: convert(mono)))
            }
            log("fed \(fed) chunks; finishing")
            inputCont.finish()
            do { try await analyzer.finalizeAndFinishThroughEndOfInput() }
            catch { log("finalize error: \(error)") }
            await reader.value
            exit(0)
        }

        // Production mode: read framed PCM from stdin on a background thread.
        let stdinQueue = DispatchQueue(label: "malbit.speechdraft.stdin")
        stdinQueue.async {
            let fh = FileHandle.standardInput
            var acc = Data()
            func readExact(_ need: Int) -> Data? {
                while acc.count < need {
                    let more = fh.availableData
                    if more.isEmpty { return nil }   // EOF
                    acc.append(more)
                }
                let out = acc.prefix(need)
                acc.removeSubrange(0..<need)
                return Data(out)
            }
            while true {
                guard let hdr = readExact(12) else { break }
                let n = Int(hdr.prefix(4).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian })
                guard n > 0, n < 16_000_000, let pcm = readExact(n) else { break }
                let offset = hdr.dropFirst(4).withUnsafeBytes {
                    $0.load(as: UInt64.self).littleEndian
                }
                utteranceBaseSampleOffset.withLock { base in
                    if base == nil {
                        base = offset
                    }
                }
                if let buf = makeBuffer(fromInt16: pcm) {
                    inputCont.yield(AnalyzerInput(buffer: convert(buf)))
                }
            }
            inputCont.finish()
            log("stdin EOF — finishing")
            Task {
                try? await analyzer.finalizeAndFinishThroughEndOfInput()
                await reader.value
                exit(0)
            }
        }

        // Keep the process alive for the async work.
        try await Task.sleep(nanoseconds: .max)
}

// Top-level entrypoint (this file has top-level code, so no @main).
let _mainSema = DispatchSemaphore(value: 0)
Task {
    do {
        if CommandLine.arguments.contains("--dictation-result-v1") { try await runDictation() }
        else if CommandLine.arguments.contains("--dictation") { fail(16, "dictation_legacy_insertion_disabled") }
        else { try await run() }
    }
    catch { fail(1, "\(error)") }
    _mainSema.signal()
}
_mainSema.wait()
