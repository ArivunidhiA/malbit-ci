"""
Model integrity verification and offline-bundle support.

For air-gapped / enterprise deployments you can stage a local Whisper model
directory and pin its SHA-256 hashes in `<model_dir>/checksums.json`. When the
sidecar loads a local model directory it verifies every
listed file and refuses to start on mismatch, giving zero-egress provenance.

Generate a manifest after staging a model:
    python integrity.py /path/to/model_dir
"""

import hashlib
import json
import os
from pathlib import PureWindowsPath
import stat
import sys

def _launcher_requires_integrity() -> bool:
    from startup_context import get_startup_context

    return get_startup_context().models.asr_model is not None


MANIFEST_NAME = "checksums.json"

# Provenance for bundled, integrity-verified ONNX models that ship in
# sidecar/models/. Each entry is verified on load via verify_dir(MODEL_DIR),
# which reads sidecar/models/checksums.json. Listed here for documentation /
# auditing of the zero-egress model supply chain.
#   - 3dspeaker CAM++ bilingual (zh/en) speaker-embedding extractor (~28MB),
#     192-dim, from k2-fsa/sherpa-onnx release "speaker-recongition-models".
KNOWN_MODELS = {
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx": {
        "sha256": "aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2",
        "source": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/"
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
        ),
        "purpose": "speaker diarization embedding (cosine identity)",
    },
    "silero_vad.onnx": {
        "sha256": "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        "source": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/silero_vad.onnx"
        ),
        "purpose": "MALBIT_VAD=silero speech gate (accept quiet speech, reject silence)",
    },
    "gtcrn_simple.onnx": {
        "sha256": "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534",
        "source": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speech-enhancement-models/gtcrn_simple.onnx"
        ),
        "purpose": "MALBIT_ENHANCE=gtcrn streaming denoiser (far-field capture only; "
                   "A/B verdict 2026-07-17: stays OFF for close-field)",
    },
    "sherpa-onnx-pyannote-segmentation-3-0/model.onnx": {
        "sha256": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        "source": "https://huggingface.co/pyannote/segmentation-3.0",
        "purpose": "post-session speaker diarization segmentation",
    },
    # Found by implementation/licensing/redistribution-register.json (SEC.010,
    # 2026-08-02): the sherpa-onnx-pyannote-segmentation-3-0 directory is copied
    # wholesale into every macOS/Windows bundle, so this int8-quantized sibling
    # of the float32 model above ships in every release alongside it -- but no
    # code path currently loads it (nothing in sidecar/ references
    # "model.int8.onnx"), so it shipped with its bytes unverified at startup.
    # Hash independently recomputed from the on-disk file before pinning here,
    # not copied from the register unread.
    "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx": {
        "sha256": "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
        "source": "https://huggingface.co/pyannote/segmentation-3.0",
        "purpose": "unused by any current loader; pinned because it ships in every "
                   "bundle regardless, so its bytes should not go unverified",
    },
}

# Local opt-in experiments retain per-load tamper checks without becoming
# required production assets. DPDFNet's measured NO-GO excludes it from bundles.
EXPERIMENTAL_MODELS = {
    "silero_vad_v6.onnx": {
        "sha256": "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
        "source": (
            "https://raw.githubusercontent.com/snakers4/silero-vad/"
            "5cd7945676eb32225748052e2e6a0580e4686a08/"
            "src/silero_vad/data/silero_vad.onnx"
        ),
        "purpose": "HL-26 optional direct ONNX v6.2.3; acoustic acceptance pending",
    },
    "dpdfnet2.onnx": {
        "sha256": "ce35d6025fc71df0ef10d1540e1b7916837bbfe5f6896deb744508d2cad487a9",
        "source": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speech-enhancement-models/dpdfnet2.onnx"
        ),
        "purpose": "MALBIT_ENHANCE=dpdfnet optional denoiser; "
                   "A/B verdict 2026-08-19: NO-GO, remains disabled by default",
    },
}


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    def generation(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns)

    # Follow cache symlinks, then check the target generation throughout the
    # hash. Later model loader opens have their own custody boundary.
    before = os.stat(path)
    if not stat.S_ISREG(before.st_mode):
        raise RuntimeError(f"[integrity] Regular model file required: {path!r}")
    expected = generation(before)
    h = hashlib.sha256()
    with open(path, "rb", opener=lambda name, flags: os.open(
        name, flags | getattr(os, "O_NONBLOCK", 0),
    )) as f:
        opened = generation(os.fstat(f.fileno()))
        # Windows (Python 3.12): stat() gives the creation time as st_ctime and fstat()
        # the change time, so only that field is left out when comparing the two.
        shared = slice(None, -1) if os.name == "nt" else slice(None)
        if opened[shared] != expected[shared]:
            raise RuntimeError(f"[integrity] Model file changed during verification: {path!r}")
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
        if (generation(os.fstat(f.fileno())) != opened
                or generation(os.stat(path)) != expected):
            raise RuntimeError(f"[integrity] Model file changed during verification: {path!r}")
    return h.hexdigest()


def generate_manifest(model_dir: str) -> dict:
    manifest = {}
    for name in sorted(os.listdir(model_dir)):
        full = os.path.join(model_dir, name)
        if os.path.isfile(full) and name != MANIFEST_NAME:
            manifest[name] = sha256_file(full)
    with open(os.path.join(model_dir, MANIFEST_NAME), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def verify_known_model(path: str) -> None:
    """Per-file fail-closed check for a bundled model, rooted in KNOWN_MODELS
    (SHA-256 committed to source — the root of trust, independent of any
    checksums.json that could be stripped or tampered). No-op when the file's
    basename is not a KNOWN_MODELS or EXPERIMENTAL_MODELS entry (nothing pinned
    to check against) or the
    file is absent (the dependent feature degrades on its own). Raises
    RuntimeError when a PRESENT bundled model does not match its pinned hash.

    P0-9/integrity (Jul 21 FOLLOW-UP audit): the model loaders (Silero VAD,
    GTCRN enhance, CAM++ diarization) previously loaded their .onnx with no
    verification at all — a modified bundled model ran silently. Call this before
    building each detector so a tampered model fails closed (the loader's own
    try/except then degrades to the safe fallback with a loud reason)."""
    normalized = os.path.normpath(path)
    model_name = next(
        (name for name in (*KNOWN_MODELS, *EXPERIMENTAL_MODELS)
         if normalized.endswith(os.path.normpath(name))),
        os.path.basename(path),
    )
    if model_name in KNOWN_MODELS and model_name in EXPERIMENTAL_MODELS:
        raise RuntimeError(f"[integrity] conflicting production/experimental model pin: {model_name}")
    meta = KNOWN_MODELS.get(model_name) or EXPERIMENTAL_MODELS.get(model_name)
    if not meta or not os.path.isfile(path):
        return
    want = meta.get("sha256", "")
    if want and sha256_file(path) != want:
        raise RuntimeError(
            f"[integrity] TAMPER: {os.path.basename(path)} checksum mismatch — "
            f"refusing to load a modified bundled model."
        )


def verify_known_models(model_dir: str, strict: bool | None = None) -> list[str]:
    """Fail-closed verification of every bundled model in `model_dir` against the
    hashes pinned in KNOWN_MODELS. Called once at sidecar startup so supply-chain
    tampering is caught centrally, BEFORE any model is loaded, without depending
    on a machine-generated checksums.json (which a fresh checkout may lack and an
    attacker could strip). Returns the list of verified filenames.

    - A PRESENT bundled model whose hash does not match its pinned value ALWAYS
      raises (tampering/corruption is fatal regardless of `strict`).
    - A bundled model that is simply ABSENT raises only when `strict`
      (launcher model integrity is required) — otherwise the dependent optional
      feature just degrades.
    """
    if strict is None:
        strict = _launcher_requires_integrity()
    verified: list[str] = []
    for name, meta in KNOWN_MODELS.items():
        full = os.path.join(model_dir, name)
        if not os.path.isfile(full):
            if strict:
                raise RuntimeError(
                    f"[integrity] launcher model integrity is required but bundled "
                    f"model {name} is missing from {model_dir}."
                )
            continue
        want = meta.get("sha256", "")
        try:
            got = sha256_file(full)
        except Exception as e:
            if strict:
                raise RuntimeError(f"[integrity] cannot read {name}: {e}")
            print(f"[integrity] WARN: could not verify {name} ({e})")
            continue
        if want and got != want:
            raise RuntimeError(
                f"[integrity] TAMPER: {name} sha256 {got[:12]}… != pinned "
                f"{want[:12]}… — refusing to run with a modified bundled model."
            )
        verified.append(name)
    if verified:
        print(f"[integrity] verified {len(verified)} bundled model(s) against pinned hashes")
    return verified


def verify_dir(model_dir: str) -> bool:
    """Verify files in model_dir against its checksums.json.

    Returns True when verified. An ad-hoc development directory can omit the
    manifest. A launcher-selected model requires it. A checksum mismatch or
    missing file listed in the manifest always raises RuntimeError.
    """
    manifest_path = os.path.join(model_dir, MANIFEST_NAME)
    if not os.path.isfile(manifest_path):
        if _launcher_requires_integrity():
            raise RuntimeError(
                f"[integrity] launcher model integrity is required but no "
                f"{MANIFEST_NAME} in {model_dir} — refusing to load an "
                f"unverified model."
            )
        print(f"[integrity] No {MANIFEST_NAME} in {model_dir}; skipping verification")
        return False

    with open(manifest_path) as f:
        manifest = json.load(f)

    # Reject lexical traversal under both separator conventions.
    # A Windows anchor also includes drive-relative paths.
    for name in manifest:
        member = PureWindowsPath(name)
        if member.anchor or any(part.rstrip(" ") == ".." for part in member.parts):
            raise RuntimeError(f"[integrity] Unsafe model manifest path: {name!r}")

    for name, expected in manifest.items():
        full = os.path.join(model_dir, name)
        if not os.path.isfile(full):
            raise RuntimeError(f"[integrity] Missing model file: {name}")
        actual = sha256_file(full)
        if actual != expected:
            raise RuntimeError(
                f"[integrity] Checksum mismatch for {name}: expected {expected[:12]}…, got {actual[:12]}…"
            )
    print(f"[integrity] Verified {len(manifest)} model files in {model_dir}")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python integrity.py <model_dir>")
        sys.exit(1)
    out = generate_manifest(sys.argv[1])
    print(f"Wrote {MANIFEST_NAME} with {len(out)} entries")
