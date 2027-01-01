// screen_names.swift — V30 (Meeting Plan V2): screen-OCR speaker-name helper.
//
// A third, deliberately separate helper process (see docs/research/2026-07-14/
// 06-capture-screen-ui.md §B1): a crash in experimental OCR code must never
// kill live meeting *audio*, so this shares the spawn/supervise/MALBIT_ERR
// pattern with the audio helpers but runs in its own process.
//
// What it does: every 1/fps seconds (default 0.5 fps) it looks for a meeting
// window (Zoom / Teams / Meet / Webex, native or in a browser tab), takes a
// ONE-SHOT ScreenCaptureKit screenshot of just that window (no persistent
// SCStream, minimal power), OCRs it with Vision (Korean + English), filters
// the text down to participant names, tries to spot the active-speaker
// highlight border, and sends a `screen_names` observation to the sidecar
// over the same authenticated localhost WebSocket the audio helpers use.
// The sidecar appends observations to the live session's
// name_observations.jsonl; fusion onto diarized clusters happens there
// (sidecar/screen_names.py). 100% local, RAM-only frames, nothing persisted
// here.
//
// Modes:
//   (default)     connect WS, sample forever (10 s idle rescan when no
//                 meeting window is on screen)
//   --once        one capture of the current meeting window, print the full
//                 observation JSON (with per-name boxes) to stdout, exit.
//                 No WS needed — the tuning/validation tool.
//   --preflight   exit 0 if Screen Recording permission is granted, else
//                 trigger the OS permission prompt and exit 4.

import Foundation
import AppKit
import ScreenCaptureKit
import Vision
import CoreGraphics
import Darwin

// SCContentFilter/SCScreenshotManager assert (CGS_REQUIRE_INIT) in a bare CLI
// process that never connected to the window server. Touching
// NSApplication.shared makes that connection without starting a run loop or
// showing anything (no Dock icon: we never call run()/activate).
_ = NSApplication.shared

func argValue(_ name: String) -> String? {
    let args = CommandLine.arguments
    for (i, a) in args.enumerated() where a == name && i + 1 < args.count {
        return args[i + 1]
    }
    return nil
}

let port = argValue("--port") ?? "8765"
// 2026-07-26 (audit SEC-03): env var, not argv -- see mic_capture.swift.
// Bearer tokens are environment-only; never expose one through argv.
let token = ProcessInfo.processInfo.environment["MALBIT_SIDECAR_TOKEN"] ?? ""
let onceMode = CommandLine.arguments.contains("--once")
let preflightMode = CommandLine.arguments.contains("--preflight")
let fps = Double(argValue("--fps") ?? "0.5") ?? 0.5

func log(_ s: String) { FileHandle.standardError.write(("[screennames] " + s + "\n").data(using: .utf8)!) }

// U9 pattern: one machine-parsable "MALBIT_ERR <code> <reason>" line on every
// fatal exit so the Rust supervisor can surface an actionable message.
func fail(_ code: Int32, _ reason: String) -> Never {
    log("MALBIT_ERR \(code) \(reason)")
    exit(code)
}

// MARK: - WebSocket client (native URLSession, no third-party deps)
// Duplicated from mic_capture.swift by policy (see the comment there): the
// helpers are single-purpose processes and the WS boilerplate is accepted as
// duplicated rather than extracted-and-revalidated.

final class WSClient: NSObject, URLSessionDelegate {
    private var task: URLSessionWebSocketTask?
    private var session: URLSession!
    private(set) var open = false

    func connect(source: String) {
        guard let url = URL(string: "ws://127.0.0.1:\(port)") else { log("bad url"); exit(2) }
        var req = URLRequest(url: url)
        req.setValue("tauri://localhost", forHTTPHeaderField: "Origin")
        session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
        let t = session.webSocketTask(with: req)
        task = t
        t.resume()
        open = true
        send(text: "{\"type\":\"auth\",\"token\":\"\(token)\"}")
        // proto:1 — this helper sends TEXT observations only, never binary
        // audio frames, so no host-time frame header is promised.
        send(text: "{\"type\":\"hello\",\"source\":\"screen\",\"proto\":1}")
        drain()
        log("connected to ws://127.0.0.1:\(port) (source=screen)")
    }

    func send(text: String) {
        task?.send(.string(text)) { err in if let err = err { log("send text err: \(err)") } }
    }

    private func drain() {
        task?.receive { [weak self] result in
            guard let self = self else { return }
            switch result {
            case .failure(let err):
                log("ws closed: \(err)")
                self.open = false
                exit(0) // sidecar/app went away -> respawned on next start
            case .success:
                self.drain()
            }
        }
    }
}

// MARK: - meeting-window discovery (06-capture-screen-ui.md §B1)

let nativeMeetingApps: [String: String] = [
    "us.zoom.xos": "zoom",
    "com.microsoft.teams2": "teams",
    "com.microsoft.teams": "teams",
    "Cisco-Systems.Spark": "webex",
]
let browserBundles: Set<String> = [
    "com.apple.Safari", "com.google.Chrome", "org.mozilla.firefox",
    "company.thebrowser.Browser", "com.microsoft.edgemac", "com.brave.Browser",
]

func classifyBrowserTitle(_ title: String) -> String? {
    let t = title.lowercased()
    if t.contains("meet.google") || t.contains("google meet") || t.contains(" meet ") || t.hasPrefix("meet ") { return "meet" }
    if t.contains("zoom") { return "zoom" }
    if t.contains("teams") { return "teams" }
    if t.contains("webex") { return "webex" }
    return nil
}

struct MeetingWindow {
    let window: SCWindow
    let app: String
}

func findMeetingWindow() async -> MeetingWindow? {
    let content: SCShareableContent
    do {
        content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
    } catch {
        log("shareable-content fetch failed: \(error) — usual shape of a missing Screen Recording permission")
        return nil
    }
    var best: MeetingWindow?
    var bestArea: CGFloat = 0
    if onceMode {
        log("scan: \(content.windows.count) windows")
    }
    for w in content.windows {
        if onceMode, w.frame.width >= 300 {
            log("scan: \(w.owningApplication?.bundleIdentifier ?? "?") \(Int(w.frame.width))x\(Int(w.frame.height)) '\(w.title ?? "")'")
        }
        // Skip tiny panels (toolbars, the Zoom floating controls, etc.).
        let area = w.frame.width * w.frame.height
        guard w.frame.width >= 500, w.frame.height >= 350 else { continue }
        guard let bundle = w.owningApplication?.bundleIdentifier else { continue }
        var app: String?
        if let native = nativeMeetingApps[bundle] {
            app = native
        } else if browserBundles.contains(bundle) {
            app = classifyBrowserTitle(w.title ?? "")
        }
        if let app = app, area > bestArea {
            best = MeetingWindow(window: w, app: app)
            bestArea = area
        }
    }
    return best
}

// MARK: - capture (one-shot SCScreenshotManager, never a persistent stream)

func captureWindow(_ mw: MeetingWindow) async -> CGImage? {
    let filter = SCContentFilter(desktopIndependentWindow: mw.window)
    let cfg = SCStreamConfiguration()
    // 2x the window's point size (capped) so Korean name plates OCR cleanly
    // on Retina; frames stay in RAM and are released after OCR.
    let scale: CGFloat = 2.0
    let maxW: CGFloat = 3200
    let w = min(mw.window.frame.width * scale, maxW)
    let h = mw.window.frame.height * (w / mw.window.frame.width)
    cfg.width = Int(w)
    cfg.height = Int(h)
    cfg.showsCursor = false
    do {
        return try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
    } catch {
        log("capture failed: \(error)")
        return nil
    }
}

// MARK: - OCR (Vision, Korean + English)

struct OCRLine {
    let text: String
    let confidence: Float
    // Normalized rect, TOP-LEFT origin (converted from Vision's bottom-left).
    let rect: CGRect
}

func ocr(_ image: CGImage) -> [OCRLine] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ko-KR", "en-US"]
    // Names must not be "corrected" into dictionary words.
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    do {
        try handler.perform([request])
    } catch {
        log("ocr failed: \(error)")
        return []
    }
    var lines: [OCRLine] = []
    for obs in request.results ?? [] {
        guard let cand = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox // normalized, bottom-left origin
        let rect = CGRect(x: b.origin.x, y: 1.0 - b.origin.y - b.height,
                          width: b.width, height: b.height)
        lines.append(OCRLine(text: cand.string, confidence: cand.confidence, rect: rect))
    }
    return lines
}

// MARK: - name filtering

// UI chrome words that are never participant names (English + Korean, all
// lowercase; a line containing any of these is rejected outright).
let uiWords: [String] = [
    "mute", "unmute", "start video", "stop video", "share", "record", "chat",
    "participants", "reactions", "leave", "end", "view", "invite", "more",
    "camera", "microphone", "settings", "apps", "raise", "lower", "caption",
    "join", "waiting", "host", "recording", "breakout", "whiteboard", "security",
    "meeting", "call", "speaker view", "gallery", "everyone", "search",
    "음소거", "해제", "비디오", "공유", "기록", "녹화", "채팅", "참가자",
    "반응", "나가기", "종료", "보기", "초대", "더보기", "카메라", "마이크",
    "설정", "회의", "손들기", "자막", "대기", "화이트보드", "보안", "검색",
]

func stripSuffixes(_ s: String) -> String {
    var out = s.trimmingCharacters(in: .whitespacesAndNewlines)
    // "(Host)", "(Me)", "(You)", "(Guest)", "(외부)", "(호스트)", "(나)", "(게스트)" …
    if let r = out.range(of: #"\s*[(（][^)）]*[)）]\s*$"#, options: .regularExpression) {
        out.removeSubrange(r)
    }
    return out.trimmingCharacters(in: .whitespacesAndNewlines)
}

func isNameLike(_ raw: String, confidence: Float) -> String? {
    guard confidence >= 0.3 else { return nil }
    let s = stripSuffixes(raw)
    guard s.count >= 2, s.count <= 40 else { return nil }
    let lower = s.lowercased()
    for w in uiWords where lower.contains(w) { return nil }
    // Times, counts, URLs, emails.
    if s.contains(":") || s.contains("/") || s.contains("@") || s.contains("http") { return nil }
    let digits = s.filter { $0.isNumber }.count
    if digits > 0 { return nil }
    let tokens = s.split(separator: " ")
    guard tokens.count <= 4 else { return nil }
    let hangul = s.unicodeScalars.filter { (0xAC00...0xD7A3).contains($0.value) }.count
    let letters = s.filter { $0.isLetter }.count
    guard letters >= 2 else { return nil }
    if hangul > 0 {
        // Korean names: 2-6 syllables, possibly with a title token ("김철수 부장").
        guard hangul >= 2, hangul <= 12 else { return nil }
        return s
    }
    // Latin names: every token starts uppercase or is an initial ("J.", "Mr.").
    for t in tokens {
        guard let first = t.first else { return nil }
        if !(first.isUppercase || (t.count <= 3 && t.hasSuffix("."))) { return nil }
    }
    return s
}

// MARK: - active-speaker highlight detection (06-capture-screen-ui.md §B2)
//
// Best-effort per-frame bonus signal, NOT the primary mechanism — fusion over
// minutes in the sidecar tolerates low recall. We look for the app's
// active-speaker border color (Zoom green / Teams purple / Meet blue) forming
// a border-shaped concentration of pixels, take its bounding box as the
// active tile, and pick the OCR'd name inside it.

struct HSV { let h: Double; let s: Double; let v: Double }

func rgbToHSV(r: Double, g: Double, b: Double) -> HSV {
    let mx = max(r, g, b), mn = min(r, g, b)
    let d = mx - mn
    var h = 0.0
    if d > 0 {
        if mx == r { h = 60 * ((g - b) / d).truncatingRemainder(dividingBy: 6) }
        else if mx == g { h = 60 * ((b - r) / d + 2) }
        else { h = 60 * ((r - g) / d + 4) }
        if h < 0 { h += 360 }
    }
    return HSV(h: h, s: mx == 0 ? 0 : d / mx, v: mx)
}

func highlightMatches(app: String, _ p: HSV) -> Bool {
    guard p.s > 0.45, p.v > 0.45 else { return false }
    switch app {
    case "zoom":  return p.h >= 100 && p.h <= 160   // green outline
    case "teams": return p.h >= 225 && p.h <= 280   // purple/blue glow
    case "meet":  return p.h >= 195 && p.h <= 235   // blue outline
    default:      return false
    }
}

/// Returns the normalized (top-left origin) bbox of a detected highlight
/// border, or nil. Downsamples to ~480 px wide for speed.
func detectHighlight(app: String, image: CGImage) -> CGRect? {
    if app == "webex" || app == "unknown" { return nil }
    let targetW = 480
    let scale = Double(targetW) / Double(image.width)
    let targetH = max(1, Int(Double(image.height) * scale))
    guard let ctx = CGContext(
        data: nil, width: targetW, height: targetH, bitsPerComponent: 8,
        bytesPerRow: targetW * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return nil }
    ctx.interpolationQuality = .low
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))
    guard let data = ctx.data else { return nil }
    let buf = data.bindMemory(to: UInt8.self, capacity: targetW * targetH * 4)

    var mask = [Bool](repeating: false, count: targetW * targetH)
    for y in 0..<targetH {
        for x in 0..<targetW {
            let i = (y * targetW + x) * 4
            let hsv = rgbToHSV(r: Double(buf[i]) / 255, g: Double(buf[i + 1]) / 255, b: Double(buf[i + 2]) / 255)
            if highlightMatches(app: app, hsv) { mask[y * targetW + x] = true }
        }
    }
    // Connected components (8-connectivity BFS) — scattered same-hue UI pixels
    // elsewhere in the window (favicons, buttons, reactions) must not merge
    // with the border into one giant bbox. The active-tile border is the
    // component whose BBOX is largest (a border ring spans the whole tile).
    var visited = [Bool](repeating: false, count: targetW * targetH)
    var minX = 0, maxX = 0, minY = 0, maxY = 0, count = 0
    var xs: [Int] = [], ys: [Int] = []
    var bestBBoxArea = 0
    for start in 0..<mask.count where mask[start] && !visited[start] {
        var queue = [start]
        visited[start] = true
        var cMinX = targetW, cMaxX = -1, cMinY = targetH, cMaxY = -1
        var cxs: [Int] = [], cys: [Int] = []
        while let idx = queue.popLast() {
            let x = idx % targetW, y = idx / targetW
            cxs.append(x); cys.append(y)
            if x < cMinX { cMinX = x }; if x > cMaxX { cMaxX = x }
            if y < cMinY { cMinY = y }; if y > cMaxY { cMaxY = y }
            for dy in -1...1 {
                for dx in -1...1 where dx != 0 || dy != 0 {
                    let nx = x + dx, ny = y + dy
                    guard nx >= 0, nx < targetW, ny >= 0, ny < targetH else { continue }
                    let ni = ny * targetW + nx
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true
                        queue.append(ni)
                    }
                }
            }
        }
        let bboxArea = (cMaxX - cMinX + 1) * (cMaxY - cMinY + 1)
        if bboxArea > bestBBoxArea {
            bestBBoxArea = bboxArea
            minX = cMinX; maxX = cMaxX; minY = cMinY; maxY = cMaxY
            count = cxs.count
            xs = cxs; ys = cys
        }
    }
    let total = targetW * targetH
    // Enough matched pixels to be a border, few enough to not be a slide/image.
    guard count >= total / 2000, count <= total / 20, maxX > minX, maxY > minY else { return nil }
    let bw = maxX - minX, bh = maxY - minY
    // Tile-shaped: at least ~15% of the frame in each dimension.
    guard bw >= targetW * 3 / 20, bh >= targetH * 3 / 20 else { return nil }
    // Border-shaped: most matched pixels near the bbox perimeter, not filling it.
    let edgeX = max(3, bw / 12), edgeY = max(3, bh / 12)
    var edgeCount = 0
    for k in 0..<count {
        let x = xs[k], y = ys[k]
        if x - minX <= edgeX || maxX - x <= edgeX || y - minY <= edgeY || maxY - y <= edgeY {
            edgeCount += 1
        }
    }
    guard Double(edgeCount) >= 0.6 * Double(count) else { return nil }
    // Bitmap buffer row 0 is the TOP scanline (drawing an image into a
    // CGBitmapContext stores it upright in memory), so buffer coordinates are
    // already top-left origin — consistent with OCRLine, no flip.
    return CGRect(x: Double(minX) / Double(targetW), y: Double(minY) / Double(targetH),
                  width: Double(bw + 1) / Double(targetW), height: Double(bh + 1) / Double(targetH))
}

// MARK: - observation assembly

func secondsOfDay() -> Double {
    var cal = Calendar.current
    cal.timeZone = TimeZone.current
    let now = Date()
    let c = cal.dateComponents([.hour, .minute, .second, .nanosecond], from: now)
    return Double(c.hour ?? 0) * 3600 + Double(c.minute ?? 0) * 60
        + Double(c.second ?? 0) + Double(c.nanosecond ?? 0) / 1e9
}

func jsonString(_ s: String) -> String {
    let d = try? JSONSerialization.data(withJSONObject: [s])
    let arr = d.flatMap { String(data: $0, encoding: .utf8) } ?? "[\"\"]"
    return String(arr.dropFirst().dropLast())
}

struct Observation {
    let app: String
    let visibleNames: [String]
    let activeName: String?
    let activeConfidence: Double

    func toJSON(extra: String = "") -> String {
        let names = visibleNames.map { jsonString($0) }.joined(separator: ",")
        let active = activeName.map { jsonString($0) } ?? "null"
        return "{\"type\":\"screen_names\"," +
            "\"wall_ts\":\(String(format: "%.3f", secondsOfDay()))," +
            "\"host_time_ns\":\(DispatchTime.now().uptimeNanoseconds)," +
            "\"app\":\(jsonString(app)),\"layout\":\"unknown\"," +
            "\"visible_names\":[\(names)]," +
            "\"active_name\":\(active)," +
            "\"active_confidence\":\(String(format: "%.2f", activeConfidence))\(extra)}"
    }
}

func observe(_ mw: MeetingWindow, image: CGImage) -> Observation {
    let lines = ocr(image)
    var names: [String] = []
    var nameLines: [(String, OCRLine)] = []
    for line in lines {
        if let name = isNameLike(line.text, confidence: line.confidence) {
            if !names.contains(name) { names.append(name) }
            nameLines.append((name, line))
        }
    }
    var activeName: String?
    var activeConf = 0.0
    if let tile = detectHighlight(app: mw.app, image: image) {
        if onceMode {
            log(String(format: "tile: x=%.3f y=%.3f w=%.3f h=%.3f",
                       tile.origin.x, tile.origin.y, tile.width, tile.height))
        }
        // Names whose center is inside the highlighted tile; prefer the one
        // closest to the tile's bottom-left corner (where name plates live).
        var bestDist = Double.infinity
        for (name, line) in nameLines {
            let cx = line.rect.midX, cy = line.rect.midY
            guard tile.contains(CGPoint(x: cx, y: cy)) else { continue }
            let dx = cx - tile.minX
            let dy = tile.maxY - cy
            let dist = dx * dx + dy * dy
            if dist < bestDist {
                bestDist = dist
                activeName = name
                activeConf = min(0.9, 0.5 + 0.4 * Double(line.confidence))
            }
        }
    }
    return Observation(app: mw.app, visibleNames: names,
                       activeName: activeName, activeConfidence: activeConf)
}

// MARK: - main

if preflightMode {
    if CGPreflightScreenCaptureAccess() {
        exit(0)
    }
    // Triggers the one-time OS dialog that deep-links into System Settings >
    // Privacy & Security > Screen Recording — the "ask and take the user
    // there automatically" flow for first-run/bundled use.
    _ = CGRequestScreenCaptureAccess()
    fail(4, "screen-recording-permission")
}

if !CGPreflightScreenCaptureAccess() {
    _ = CGRequestScreenCaptureAccess()
    fail(4, "screen-recording-permission")
}

let sema = DispatchSemaphore(value: 0)

// Metadata-only optional helper: a finite owned pipe command stops it without
// borrowing capture's PID/signal authority. This queue remains serviceable
// while main is waiting below; there is no canonical PCM/EOS in this helper.
var ownedStopSource: DispatchSourceRead?
if CommandLine.arguments.contains("--owned-stop-pipe") {
    var info = stat()
    let flags = fcntl(STDIN_FILENO, F_GETFL)
    guard fstat(STDIN_FILENO, &info) == 0, (info.st_mode & S_IFMT) == S_IFIFO,
        flags >= 0, fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK) == 0 else {
        fail(22, "owned-stop-pipe-unavailable")
    }
    var frame = [UInt8]()
    let reader = DispatchSource.makeReadSource(fileDescriptor: STDIN_FILENO,
        queue: DispatchQueue(label: "malbit.screen-names.owned-stop"))
    reader.setEventHandler {
        var bytes = [UInt8](repeating: 0, count: 6)
        let count = read(STDIN_FILENO, &bytes, bytes.count)
        if count < 0 && (errno == EAGAIN || errno == EINTR) { return }
        guard count > 0 else { exit(22) }
        frame.append(contentsOf: bytes.prefix(count))
        let expected = Array("stop\n".utf8)
        guard frame.count <= expected.count, Array(expected.prefix(frame.count)) == frame else { exit(22) }
        if frame == expected { exit(0) }
    }
    ownedStopSource = reader
    reader.resume()
    print("MALBIT_SCREEN_NAMES_READY owned_stop_v1")
    fflush(stdout)
}

Task {
    if onceMode {
        guard let mw = await findMeetingWindow() else {
            print("{\"error\":\"no-meeting-window\"}")
            exit(3)
        }
        guard let image = await captureWindow(mw) else {
            fail(4, "capture-failed")
        }
        let obs = observe(mw, image: image)
        // --once includes the raw OCR lines so heuristics can be tuned on a
        // real meeting without rebuilding.
        let raw = ocr(image).map {
            "{\"text\":\(jsonString($0.text)),\"conf\":\(String(format: "%.2f", $0.confidence))," +
            "\"x\":\(String(format: "%.3f", $0.rect.origin.x)),\"y\":\(String(format: "%.3f", $0.rect.origin.y))}"
        }.joined(separator: ",")
        print(obs.toJSON(extra: ",\"ocr_lines\":[\(raw)]"))
        exit(0)
    }

    let ws = WSClient()
    ws.connect(source: "screen")
    let sampleInterval = max(0.5, 1.0 / max(0.05, fps))
    var consecutiveFailures = 0
    var announcedIdle = false

    while true {
        guard let mw = await findMeetingWindow() else {
            if !announcedIdle {
                log("no meeting window on screen — idling (10 s rescan)")
                announcedIdle = true
            }
            try? await Task.sleep(nanoseconds: 10_000_000_000)
            continue
        }
        announcedIdle = false
        guard let image = await captureWindow(mw) else {
            consecutiveFailures += 1
            // Screen Recording permission can be revoked mid-meeting (macOS
            // 15+ periodic re-approval). Degrade loudly but keep audio alive:
            // exit and let the supervisor's restart budget decide.
            if consecutiveFailures >= 3 {
                ws.send(text: "{\"type\":\"screen_names_unavailable\"}")
                fail(4, "capture-failed-repeatedly")
            }
            try? await Task.sleep(nanoseconds: UInt64(sampleInterval * 1_000_000_000))
            continue
        }
        consecutiveFailures = 0
        let obs = observe(mw, image: image)
        if !obs.visibleNames.isEmpty {
            ws.send(text: obs.toJSON())
        }
        try? await Task.sleep(nanoseconds: UInt64(sampleInterval * 1_000_000_000))
    }
}

sema.wait()
