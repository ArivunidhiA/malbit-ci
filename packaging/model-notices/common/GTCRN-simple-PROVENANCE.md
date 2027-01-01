# GTCRN-simple upstream license and converted-artifact evidence

Evidence collected 2026-10-21. This document retains evidence for review and
does not approve redistribution, change the register, or qualify model runtime.

## Exact registered converted artifact

- Registered path: `sidecar/models/gtcrn_simple.onnx`.
- Registered SHA-256:
  `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534`.
- Local filesystem size observed without loading the model: 535638 bytes.
  The local model hash was read from the existing register/integrity pin, not
  newly computed from model bytes during this review.
- Official converter publisher: `csukuangfj/speech-enhancement-models`.
  Immutable publisher revision: `ccf4b25730940483dbb210d7d251d56e1531d0b4`.
- Publisher Git-LFS metadata at that revision identifies `gtcrn_simple.onnx`
  with size535638 and LFS OID exactly equal to the registered SHA-256:
  https://huggingface.co/api/models/csukuangfj/speech-enhancement-models/tree/ccf4b25730940483dbb210d7d251d56e1531d0b4?recursive=false&expand=false
- Official release asset236067657 has the same filename/size, uploader
  `csukuangfj`, created2025-03-10T03:29:49Z. GitHub's asset digest is null;
  do not invent a GitHub digest:
  https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/assets/236067657
- The publisher release's text checksum also matches the registered SHA-256:
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/checksum.txt
  This release-tag URL is mutable; the immutable HF revision above supplies
  the stronger exact-artifact identity evidence.

## Original upstream and full license

The official original project is `Xiaobin-Rong/gtcrn`. Its root LICENSE is MIT,
Copyright(c)2024 Rong Xiaobin. Exact retained text:
`GTCRN-upstream-MIT.txt`, 1069 bytes,
SHA-256 `c467165e5860b4a7494ef4a6e2788e4115d95b5b8989bb5f86287089adddf794`.
Its Git blob ID `39f9700cbb8e4e8a26de5f7cb6fafd12ac62d246` matches GitHub's
LICENSE metadata at the immutable upstream revision, verifying exact bytes:

- https://github.com/Xiaobin-Rong/gtcrn/blob/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/LICENSE
- https://api.github.com/repos/Xiaobin-Rong/gtcrn/contents/LICENSE?ref=502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73

The license was introduced at commit
`faf210c9309fcf11c150f8732c40551b202a5838`; the retained bytes also match that
immutable original LICENSE text. The official README at upstream502ebfab
identifies its provided pretrained checkpoints and streaming implementation,
and credits Fangjun Kuang for Sherpa integration:
https://github.com/Xiaobin-Rong/gtcrn/blob/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/README.md

Original model location, for provenance only, NOT a download instruction:
https://github.com/Xiaobin-Rong/gtcrn/blob/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/stream/onnx_models/gtcrn_simple.onnx

## Publisher transformation and attribution

Sherpa PR1975, Export gtcrn models to sherpa-onnx, merged as
`6e261ed63fa6a0e77e192201d7dc84c8d51c796e`; reviewed head
`4e16270a3d6ef323f1c257299faf360796134836`:
https://github.com/k2-fsa/sherpa-onnx/pull/1975

Its immutable sources establish the route:

- `scripts/gtcrn/README.md` names the original ONNX source.
- `scripts/gtcrn/run.sh` retrieves the original model and invokes metadata
  addition, rather than documenting a fresh training run.
- `scripts/gtcrn/add_meta_data.py`, Copyright2025 Xiaomi Corp., author Fangjun
  Kuang, clears/replaces ONNX metadata and saves the file. Fields include
  model_type=gtcrn, comment=gtcrn_simple, version=1, sample_rate=16000,
  maintainer=k2-fsa, original model_url and cache/FFT/window descriptions.
- `.github/workflows/export-gtcrn.yaml` copies the resulting model to
  `csukuangfj/speech-enhancement-models` and the Sherpa release tag.

Immutable source links:

https://github.com/k2-fsa/sherpa-onnx/blob/4e16270a3d6ef323f1c257299faf360796134836/scripts/gtcrn/README.md

https://github.com/k2-fsa/sherpa-onnx/blob/4e16270a3d6ef323f1c257299faf360796134836/scripts/gtcrn/run.sh

https://github.com/k2-fsa/sherpa-onnx/blob/4e16270a3d6ef323f1c257299faf360796134836/scripts/gtcrn/add_meta_data.py

https://github.com/k2-fsa/sherpa-onnx/blob/4e16270a3d6ef323f1c257299faf360796134836/.github/workflows/export-gtcrn.yaml

The separate C++ integration PR1977 merged as
`488a6e687cd56cb7c7a3331cab34f5771dbe5ba0`, names the same model release:
https://github.com/k2-fsa/sherpa-onnx/pull/1977

## Scope and remaining review question

The original upstream repository grant is MIT. Sherpa's Apache-2.0 code license
is NOT a replacement grant for original GTCRN weights. The original repository
includes the ONNX model under its root MIT license, which is materially stronger
evidence than the existing notice's undifferentiated Apache grouping.

No separately scoped weight-specific LICENSE/model card was found in the
official converted HF repository: its reviewed tree has only.gitattributes
and the ONNX file. The exporter metadata has no license field. The exact
converted identity and upstream repository-license chain are established;
this review does not invent a separate weight grant, reproduce conversion,
establish training-dataset rights, or claim Legal approval. Root must review
whether repository-level MIT coverage suffices for the register's weight
provenance question. Existing pending_legal remains binding until changed by
authorized review. Retain the complete upstream MIT text with any distribution
that relies on this evidence.
