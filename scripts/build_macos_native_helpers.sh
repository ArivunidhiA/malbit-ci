#!/usr/bin/env bash
# Compile one complete macOS helper generation into a caller-owned empty tree.
# Production packaging must never copy the gitignored binaries in audiocap/:
# their mtimes can be forged and speech-draft's developer build is deliberately
# fail-soft, which used to leave an older executable behind after a failed
# compile.
set -euo pipefail

SOURCE_DIR=""
OUTPUT_DIR=""
SWIFTC_BIN=""
CLANG_BIN=""
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --source) SOURCE_DIR="${2:-}"; shift 2 ;;
    --output) OUTPUT_DIR="${2:-}"; shift 2 ;;
    --swiftc) SWIFTC_BIN="${2:-}"; shift 2 ;;
    --clang) CLANG_BIN="${2:-}"; shift 2 ;;
    *) echo "helper build error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Never honor MALBIT_SWIFTC/MALBIT_CLANG environment overrides in production.
# The packaging caller supplies no tool path, so bind to Apple's fixed system
# compiler-driver shims. Explicit flags exist solely for the hermetic
# compiler-double regression below.
if [[ -z "$SWIFTC_BIN" ]]; then
  SWIFTC_BIN="/usr/bin/swiftc"
fi
if [[ -z "$CLANG_BIN" ]]; then
  CLANG_BIN="/usr/bin/clang"
fi
# Apple's driver shims may resolve through xcrun internally. Validate that each
# selected driver resolves to a real file, but invoke it by its driver name.
/usr/bin/python3 -c \
  'import pathlib,sys; p=pathlib.Path(sys.argv[1]).resolve(strict=True); raise SystemExit(0 if p.is_file() else 1)' \
  "$SWIFTC_BIN" || {
  echo "helper build error: trusted swiftc is missing or unsafe" >&2; exit 2;
}
/usr/bin/python3 -c \
  'import pathlib,sys; p=pathlib.Path(sys.argv[1]).resolve(strict=True); raise SystemExit(0 if p.is_file() else 1)' \
  "$CLANG_BIN" || {
  echo "helper build error: trusted clang is missing or unsafe" >&2; exit 2;
}
[[ -x "$SWIFTC_BIN" && -x "$CLANG_BIN" ]] || {
  echo "helper build error: trusted compiler is not executable" >&2; exit 2;
}

[[ -n "$SOURCE_DIR" && -d "$SOURCE_DIR" && ! -L "$SOURCE_DIR" ]] || {
  echo "helper build error: --source must be a real directory" >&2; exit 2;
}
[[ -n "$OUTPUT_DIR" && ! -L "$OUTPUT_DIR" ]] || {
  echo "helper build error: --output must not be a symlink" >&2; exit 2;
}
if [[ -e "$OUTPUT_DIR" ]]; then
  [[ -d "$OUTPUT_DIR" ]] || {
    echo "helper build error: --output exists and is not a directory" >&2; exit 2;
  }
  [[ -z "$(find "$OUTPUT_DIR" -mindepth 1 -print -quit)" ]] || {
    echo "helper build error: --output must be empty" >&2; exit 2;
  }
else
  mkdir -p "$OUTPUT_DIR"
fi
chmod 700 "$OUTPUT_DIR"

MACOS_FLOOR="${MALBIT_MACOS_FLOOR:-26.0}"
ARCH="${MALBIT_ARCH:-arm64}"
TARGET_BASE="${ARCH}-apple-macos${MACOS_FLOOR}"
TARGET_SCREEN_NAMES="${ARCH}-apple-macos14.0"
TARGET_SPEECH_DRAFT="${ARCH}-apple-macos26.0"

tap_ring_object="$(mktemp "${TMPDIR:-/tmp}/malbit-production-tap-ring.XXXXXX")"
trap 'rm -f "$tap_ring_object"' EXIT
"$CLANG_BIN" -O2 -target "$TARGET_BASE" -I "$SOURCE_DIR/AudioTapRing/include" \
  -c "$SOURCE_DIR/AudioTapRing/ring.c" -o "$tap_ring_object"

"$SWIFTC_BIN" -O -target "$TARGET_BASE" -I "$SOURCE_DIR/AudioTapRing/include" -parse-as-library \
  "$SOURCE_DIR/capture_protocol_v3.swift" \
  "$SOURCE_DIR/capture_spool.swift" \
  "$SOURCE_DIR/capture_ws_client.swift" \
  "$SOURCE_DIR/system_audio_capture.swift" \
  "$SOURCE_DIR/system_capture_policy.swift" "$SOURCE_DIR/process_tap_capture.swift" "$tap_ring_object" \
  -o "$OUTPUT_DIR/system-audio-capture" \
  -framework CoreAudio -framework ScreenCaptureKit -framework AVFoundation -framework CoreMedia \
  -framework AppKit -framework Foundation

"$SWIFTC_BIN" -O -target "$TARGET_BASE" -parse-as-library \
  "$SOURCE_DIR/capture_protocol_v3.swift" \
  "$SOURCE_DIR/capture_spool.swift" \
  "$SOURCE_DIR/capture_ws_client.swift" \
  "$SOURCE_DIR/mic_capture_policy.swift" \
  "$SOURCE_DIR/mic_capture.swift" \
  -o "$OUTPUT_DIR/mic-capture" \
  -framework AVFoundation -framework CoreAudio -framework AudioToolbox \
  -framework AppKit -framework Foundation

"$SWIFTC_BIN" -O -target "$TARGET_SCREEN_NAMES" \
  "$SOURCE_DIR/screen_names.swift" \
  -o "$OUTPUT_DIR/screen-names" \
  -framework ScreenCaptureKit -framework Vision -framework CoreGraphics \
  -framework Foundation

# Strict by design. The developer convenience build may run Whisper-only when
# the SDK lacks SpeechAnalyzer; a production generation must instead fail and
# must never retain/copy an older speech-draft executable.
"$SWIFTC_BIN" -O -target "$TARGET_SPEECH_DRAFT" \
  "$SOURCE_DIR/speech_draft.swift" \
  -o "$OUTPUT_DIR/speech-draft" \
  -framework AVFoundation -framework Speech -framework Foundation

"$CLANG_BIN" -fobjc-arc -O2 -target "$TARGET_BASE" \
  "$SOURCE_DIR/resource_monitor.m" \
  -o "$OUTPUT_DIR/resource-monitor" \
  -framework Foundation -framework IOKit

# Metadata only, opt-in at runtime. Compilation never starts the monitor.
"$SWIFTC_BIN" -O -target "$TARGET_BASE" \
  "$SOURCE_DIR/meeting_activity.swift" \
  -o "$OUTPUT_DIR/meeting-activity" \
  -framework CoreAudio -framework Foundation

for helper in \
  system-audio-capture mic-capture screen-names speech-draft resource-monitor meeting-activity
do
  [[ -f "$OUTPUT_DIR/$helper" && ! -L "$OUTPUT_DIR/$helper" \
    && -x "$OUTPUT_DIR/$helper" ]] || {
      echo "helper build error: compiler did not produce executable $helper" >&2
      exit 2
    }
  [[ "$(stat -f %l "$OUTPUT_DIR/$helper")" == "1" ]] || {
    echo "helper build error: compiler output has unsafe hardlink count: $helper" >&2
    exit 2
  }
done

echo "strict macOS helper generation compiled: $OUTPUT_DIR"
