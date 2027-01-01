"""Prepare the four public acceptance clips without opening an audio device."""

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from eval.build_fleurs_public_control import build_manifest
from eval.run_fleurs_public_control import ParquetAudioResolver


ROOT = Path(__file__).resolve().parents[1]
FLEURS_CASES = ("fleurs-test-1828-ko-to-en", "fleurs-test-1828-en-to-ko")
TERM_CASES = ("public-01", "public-02")


@dataclass(frozen=True)
class InputClip:
    path: Path
    direction: str
    source: str
    terms: tuple[str, ...]
    translation_reference: str = ""
    kind: str = "speech"
    pier_reference: str = ""
    loanwords: tuple[tuple[str, str], ...] = ()


def convert_replay_wav(source: Path | bytes, destination: Path) -> None:
    input_file = "pipe:0" if isinstance(source, bytes) else str(source)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", input_file,
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination)],
        input=source if isinstance(source, bytes) else None,
        check=True,
    )


def prepare_inputs(
    directory: Path, *, public_only: bool = False, full_fleurs: bool = False,
) -> list[InputClip]:
    manifest = build_manifest()
    cases = {case["case_id"]: case for case in manifest["cases"]}
    public_cases = manifest["cases"] if full_fleurs else [cases[case_id] for case_id in FLEURS_CASES]
    resolve_audio = ParquetAudioResolver({"cases": public_cases})
    clips = []
    for case in public_cases:
        path = directory / (case["case_id"] + ".wav")
        samples = resolve_audio(case)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))
        if not 0 < rms <= peak:
            raise ValueError(f"{case['case_id']}: invalid public audio level")
        # Lift barely audible recordings above the capture gate. Leave the
        # original level of usable recordings intact.
        if rms < 0.004:
            samples = samples * min(0.035 / rms, 0.85 / peak)
        soundfile.write(
            path, samples, case["audio"]["sample_rate_hz"], subtype="PCM_16",
        )
        clips.append(InputClip(path, case["direction"], case["source_text"], (), case["reference_text"]))

    if public_only:
        return clips
    fixtures = json.loads((ROOT / "eval/fixtures/public_smoke_12.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in fixtures}
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        speech = Path(scratch) / "speech.aiff"
        for case_id in TERM_CASES:
            row = rows[case_id]
            path = directory / (case_id + ".wav")
            subprocess.run(
                ["/usr/bin/say", "-v", "Fred", "-o", str(speech), row["transcript"]],
                check=True,
            )
            convert_replay_wav(speech, path)
            if soundfile.info(path).frames == 0:
                raise ValueError(f"{case_id}: speech synthesis produced an empty recording")
            clips.append(InputClip(path, row["direction"], row["transcript"], tuple(row["required_words"])))
    return clips
