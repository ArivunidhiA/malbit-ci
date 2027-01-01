#!/usr/bin/env bash
# Build the native macOS audio-capture helpers used by the HUD:
#   - system-audio-capture: Online meeting computer audio via
#     ScreenCaptureKit.
#   - mic-capture: native mic capture via AVAudioEngine, used by Conference room
#     and Online meeting with Include my voice instead of the browser's getUserMedia (which is
#     granted at every OS/WebKit permission gate on this build but never
#     actually activates a CoreAudio capture session — a known WKWebView
#     limitation, not fixable from the web layer). Meeting mode's --device
#     flag needs CoreAudio/AudioToolbox for device enumeration + selection.
#   - resource-monitor: thermal/CPU load-shedding signal, built from
#     resource_monitor.m. Objective-C by design, not a Swift fallback — it's a
#     thin IOKit/Foundation shim with no need for Swift, and a single
#     implementation avoids maintaining two copies. scripts/install.sh also
#     compiles it directly (independent of this script) so a fresh laptop
#     always has thermal load-shedding even before a full helper build.
# All are gitignored — build once per machine / in CI before bundling.
#
# Requires the Xcode command-line tools (swiftc/clang). The HUD targets Apple
# Silicon.
#
# DEPLOYMENT TARGETS (2026-08-08, R-24). Until now this script passed no
# `-target` at all, so every helper inherited the BUILD MACHINE's OS as its
# deployment floor. That is how five helpers ended up stamped `minos 26.0` —
# including `resource-monitor`, which is plain Objective-C over Foundation +
# IOKit and calls nothing newer than 10.x. The app bundle declared 26.0 for the
# same reason, and the README meanwhile promised "macOS 13+". Setting the floor
# in only one of those two places converts a visible contradiction into a
# silent one: a bundle that claims a low floor and ships helpers that refuse to launch
# below the builder's OS is strictly worse than an honest 26.0 everywhere.
#
# Each helper is now pinned to the oldest macOS that actually provides the APIs
# it calls, which is not the same number for all of them:
#
#   MALBIT_MACOS_FLOOR (26.0) — the SUPPORTED floor, owner decision D-3
#     (2026-08-08): support only what is actually tested. Note this is NOT a
#     return to the old accidental 26.0 — that was the build machine's OS
#     leaking in because no -target was passed at all, which is what the
#     machinery below fixes. This is a deliberate value, and lowering it is now
#     a one-variable change.
#
#     The TECHNICAL floors, for whenever that day comes:
#       * Tauri 2 / wry / tao      10.15
#       * ScreenCaptureKit audio    13.0
#       * mlx / mlx-metal wheels    14.0  <- the real technical binding constraint
#     14.0 is measured from the ARTIFACTS, not from MLX's docs: every published
#     mlx / mlx-metal release ships exactly three macOS wheel tags —
#     macosx_14_0_arm64, macosx_15_0_arm64, macosx_26_0_arm64. There is no 13.x
#     wheel for ANY version, so on macOS 13.x the sidecar venv cannot even be
#     installed. An earlier pass set 13.5 from MLX's documented minimum; the
#     documented minimum and the shipped wheels disagree, and the wheels win.
#     To actually SHIP 14.0 you must additionally resolve the sidecar venv
#     against the 14.0 platform tag (this checkout resolves macosx_26_0 wheels
#     because it was built on 26) and test on a real 14.x machine.
#   screen-names        14.0 — SCScreenshotManager. Below the supported floor,
#     which is harmless: a lower deployment target runs fine on a newer OS.
#   speech-draft        26.0 — SpeechAnalyzer. Fails soft: if it does not build,
#     the sidecar runs Whisper-only (see docs/CONTRACTS.md).
#
# Helpers are deliberately left at their own true API floors rather than all
# being raised to the supported floor: a lower target costs nothing today and
# means lowering MALBIT_MACOS_FLOOR later does not require re-deriving them.
#
# NOTE this pins the floor for COMPILATION only. With D-3 set to 26.0 the
# declared floor and the buildable artifact finally agree — which was not true
# of any previous value. See QA_PROFILE.md D-3.
set -euo pipefail
cd "$(dirname "$0")"

MALBIT_MACOS_FLOOR="${MALBIT_MACOS_FLOOR:-26.0}"
MALBIT_ARCH="${MALBIT_ARCH:-arm64}"
TARGET_BASE="${MALBIT_ARCH}-apple-macos${MALBIT_MACOS_FLOOR}"
TARGET_SCREEN_NAMES="${MALBIT_ARCH}-apple-macos14.0"
TARGET_SPEECH_DRAFT="${MALBIT_ARCH}-apple-macos26.0"
echo "deployment floor: ${TARGET_BASE} (screen-names ${TARGET_SCREEN_NAMES}, speech-draft ${TARGET_SPEECH_DRAFT})"
# -parse-as-library: now that each binary compiles two source files
# (its own + the shared capture_protocol_v3.swift), swiftc requires an
# explicit @main entry point instead of implicit top-level-file execution
# (that implicit mode only applies to a single-file compilation). See the
# `@main struct ...Main` at the bottom of each .swift file.
# Pure-logic self-test for the shared capture-protocol-v3 codec and the bounded
# nonblocking transport queue both helpers depend on (CaptureSendQueue). It
# touches no AVAudioEngine/ScreenCaptureKit/socket, runs in a couple of seconds,
# and includes an eight-hour drive of the queue's bound (M1.005/M1.013/CM.002).
# The spool leg also regenerates the tracked Swift-written MSF1 fixture
# envelopes and rejects cross-language format drift before either helper is
# built. A third leg (below) compiles the SHARED WebSocket/spool client itself
# and executes its ordering/acknowledgement/fail-closed contracts. No capture
# device and no socket is opened by any of the three test executables.
# Running them FIRST means a helper binary can never be built from a source tree
# whose transport invariants are broken.
system_policy_test_bin="$(mktemp "${TMPDIR:-/tmp}/malbit-system-policy.XXXXXX")"
mic_policy_test_bin="$(mktemp "${TMPDIR:-/tmp}/malbit-mic-policy.XXXXXX")"
queue_test_bin="$(mktemp "${TMPDIR:-/tmp}/malbit-capture-send-queue.XXXXXX")"
spool_test_bin="$(mktemp "${TMPDIR:-/tmp}/malbit-capture-spool.XXXXXX")"
client_test_bin="$(mktemp "${TMPDIR:-/tmp}/malbit-capture-ws-client.XXXXXX")"
fixture_test_dir="$(mktemp -d "${TMPDIR:-/tmp}/malbit-capture-spool-fixtures.XXXXXX")"
trap 'rm -f "$system_policy_test_bin" "$mic_policy_test_bin" "$queue_test_bin" "$spool_test_bin" "$client_test_bin"; rm -rf "$fixture_test_dir"' EXIT
swiftc -O -target "$TARGET_BASE" -parse-as-library system_capture_policy.swift tests/system_capture_policy_test.swift -o "$system_policy_test_bin"
"$system_policy_test_bin"
swiftc -O -target "$TARGET_BASE" -parse-as-library mic_capture_policy.swift mic_capture_policy_test.swift -o "$mic_policy_test_bin"
"$mic_policy_test_bin"
swiftc -O -target "$TARGET_BASE" -parse-as-library capture_protocol_v3.swift capture_send_queue_test.swift \
  -o "$queue_test_bin" \
  -framework Foundation
"$queue_test_bin"
swiftc -O -target "$TARGET_BASE" -parse-as-library capture_protocol_v3.swift capture_spool.swift capture_spool_test.swift \
  -o "$spool_test_bin" \
  -framework Foundation
"$spool_test_bin"
"$spool_test_bin" --write-fixtures "$fixture_test_dir"
diff -ru "$(pwd)/fixtures/capture-spool-v1" "$fixture_test_dir" || {
  echo "error: Swift capture-spool bytes drifted from the tracked M-64 fixtures." >&2
  echo "       Regenerate, inspect, and intentionally update audiocap/fixtures/capture-spool-v1." >&2
  exit 1
}
echo "verified: tracked Swift capture-spool fixtures match the real writer"

# The SHARED WebSocket/spool client (capture_ws_client.swift) is the one file
# both helpers compile, so a bug in it takes out BOTH capture channels at once.
# Until 2026-08-14 nothing compiled it into a test binary at all and its
# ordering/acknowledgement/fail-closed behaviour was pinned only by Python
# source greps (verification finding M-35). This third target drives the real
# WSClient against an in-process transport double: durable-append-before-
# transport-admit ordering, ack routing, EOS sealing, an unacknowledged final
# frame, the cross-queue open flag, a ten-second injected fsync stall through
# the real seam (M-09), and the main-thread park that makes the sleep observer
# deliver at all (M-32 — hence -framework AppKit). It opens no capture device
# and no socket; it writes only to a temporary directory.
swiftc -O -target "$TARGET_BASE" -parse-as-library capture_protocol_v3.swift capture_spool.swift capture_ws_client.swift capture_ws_client_test.swift \
  -o "$client_test_bin" \
  -framework Foundation \
  -framework AppKit
"$client_test_bin"

tap_ring_object="$(mktemp "${TMPDIR:-/tmp}/malbit-tap-ring.XXXXXX")"
clang -O2 -target "$TARGET_BASE" -I AudioTapRing/include -c AudioTapRing/ring.c -o "$tap_ring_object"
swiftc -O -target "$TARGET_BASE" -I AudioTapRing/include -parse-as-library capture_protocol_v3.swift capture_spool.swift capture_ws_client.swift system_audio_capture.swift system_capture_policy.swift process_tap_capture.swift "$tap_ring_object" -o system-audio-capture \
  -framework CoreAudio \
  -framework ScreenCaptureKit \
  -framework AVFoundation \
  -framework CoreMedia \
  -framework AppKit \
  -framework Foundation
rm -f "$tap_ring_object"
echo "built: $(pwd)/system-audio-capture"

swiftc -O -target "$TARGET_BASE" -parse-as-library capture_protocol_v3.swift capture_spool.swift capture_ws_client.swift mic_capture_policy.swift mic_capture.swift -o mic-capture \
  -framework AVFoundation \
  -framework CoreAudio \
  -framework AudioToolbox \
  -framework AppKit \
  -framework Foundation
echo "built: $(pwd)/mic-capture"

# V30 (Meeting Plan V2): screen-OCR speaker-name helper. Reads participant
# names off the meeting-app window (ScreenCaptureKit one-shot screenshots +
# Vision OCR); the sidecar fuses them onto diarized speakers. Same Screen
# Recording permission as system-audio-capture. macOS 14+ (SCScreenshotManager).
swiftc -O -target "$TARGET_SCREEN_NAMES" screen_names.swift -o screen-names \
  -framework ScreenCaptureKit \
  -framework Vision \
  -framework CoreGraphics \
  -framework ImageIO \
  -framework UniformTypeIdentifiers \
  -framework Foundation
echo "built: $(pwd)/screen-names"

# V22 (Meeting Plan V2): Apple on-device draft ASR tier — an instant rough
# caption (SpeechAnalyzer) shown before the Whisper→Ollama final lands. macOS
# 26 API; needs the ko_KR/en_US speech asset pack (one-time, owner-consented).
# 2026-08-05 (AUDIT_FINDINGS.md 3.5): `scripts/install.sh --download-speech-
# assets` was never implemented -- that flag does not exist. The one real,
# working download path is `eval/v22_spike/speech-spike <any.wav> <locale>
# --download` (run once per locale needed: ko-KR and/or en-US). Fails soft:
# if it doesn't build (older SDK) the sidecar just runs Whisper-only.
# (2026-08-03: the companion draft-TRANSLATION helper, translate_bridge.swift,
# was removed entirely — macOS-only, blocked the planned Windows port, and
# measured worse than showing nothing until the real final arrived.)
if swiftc -O -target "$TARGET_SPEECH_DRAFT" speech_draft.swift -o speech-draft \
    -framework AVFoundation \
    -framework Speech \
    -framework Foundation 2>/dev/null; then
  echo "built: $(pwd)/speech-draft"
else
  echo "skipped: speech-draft (needs the macOS 26 Speech SDK) — draft ASR stays off"
fi

clang -fobjc-arc -O2 -target "$TARGET_BASE" resource_monitor.m -o resource-monitor \
  -framework Foundation \
  -framework IOKit
echo "built: $(pwd)/resource-monitor"

# Optional metadata observer; compilation never starts detection or recording.
swiftc -O -target "$TARGET_BASE" meeting_activity.swift -o meeting-activity \
  -framework CoreAudio -framework Foundation
echo "built: $(pwd)/meeting-activity"
