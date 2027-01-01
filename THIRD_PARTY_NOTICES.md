# Third-party notices

Release automation must replace this development inventory with the generated
SBOM/license report. `scripts/generate_release_metadata.py` enforces a real
license-content gate, not just metadata presence: every dependency (cargo,
npm, and pypi) must declare a license, and that license must resolve to an
entry on the SBOM's allowed-license list (`_ALLOWED_LICENSES` — MIT,
BSD-2/3-Clause, Apache-2.0, ISC, PSF-2.0, MPL-2.0, Zlib, Unlicense, 0BSD,
CC0-1.0; an " OR " disjunction like "MIT OR Apache-2.0" passes if any branch
is allowed). A license missing entirely, or containing a denied marker
(GPL/AGPL/SSPL/NC/NonCommercial/research/proprietary), fails the release
build with `RuntimeError` naming every offending component. A specific,
reviewed exception can be granted per-component via
`--accept-license 'pkg@version=reason'`; there is no blanket bypass.

- Ollama runtime — MIT License. The release pins and records its source commit.
- whisper.cpp runtime — MIT License. The Windows release pins and records its
  source commit and acceleration build flags.
- rubato audio resampler — MIT License.
- Qwen3-8B model — Apache License 2.0.
- MLX / mlx-whisper — MIT License.
- CPython embedded runtime — Python Software Foundation License Version 2.
- FFmpeg — **not covered by the automated gate described above**, which reads
  cargo/npm/pypi metadata only. macOS resolves ffmpeg from the user's system
  (or `<resources>/ffmpeg/` if a build bundles one) and degrades to WAV-only
  when it is absent; `packaging/windows/runtime-inputs.template.json` stages it
  as a pinned Windows runtime input. The obligation is real and is currently
  enforced by review rather than by code: a distributable build must use an
  approved LGPL-compatible configuration and ship its exact configure flags and
  notices, and any release that actually bundles an FFmpeg binary must add a
  gate covering it first. Until 2026-08-02 this notice claimed the release gate
  already rejected an unknown or GPL/nonfree build unless Legal approved it. No
  such gate existed, and the false claim shipped inside the release output.
- sherpa-onnx code and CAM++ assets — declared Apache License 2.0, subject to
  the governed register's artifact-specific evidence and pending approvals.
- GTCRN-simple — original repository MIT, Copyright (c) 2024 Rong Xiaobin.
  Retained text and exact converted-artifact lineage are recorded in
  `packaging/model-notices/common/GTCRN-upstream-MIT.txt` and
  `GTCRN-simple-PROVENANCE.md`. Sherpa adds/replaces model metadata; its Apache
  exporter code license does not replace upstream weight terms. Repository-level
  weight coverage, historical conversion and training rights remain review
  conditions; legal approval is pending.
- The exact bundled Silero VAD v4 16 kHz export — MIT, Copyright (c)
  2020-present Silero Team. Full retained text and publisher/export limits:
  `packaging/model-notices/common/silero-vad-v4-LICENSE.txt` and
  `silero-vad-v4-PROVENANCE.md`; generated release notices include its full
  text and conversion attribution. This does not cover all Silero versions.
- The converted pyannote segmentation model includes its MIT notice. Every
  shipped model is hash-pinned and recorded in the release provenance.
- Tauri and its plugins — Apache-2.0 OR MIT.
- React and frontend dependencies — see the generated release SBOM.

No raw/private evaluation data, recordings, transcripts, corrections, or
glossary content are included in release artifacts.
