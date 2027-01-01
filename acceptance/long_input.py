"""Rebuild the fixed ten-minute public scoreboard recording without playback."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile

from eval.build_fleurs_public_control import build_manifest
from eval.run_fleurs_public_control import ParquetAudioResolver
from scripts.fetch_acceptance_fleurs import PINS, ROOT, acquire


NAME = "fleurs-bilingual-10m"
SHA256 = "0a77157932a5c154c465b8c298b37764bc490952681a83ee339023014aec387e"
RATE = 16000
SECONDS = 600


def assemble(path, cases, resolve_audio, *, rate, frames):
    """Interleave the two manifest directions with half a second between clips."""
    korean = (case for case in cases if case["direction"] == "ko-en")
    english = (case for case in cases if case["direction"] == "en-ko")
    intervals = []
    cursor = 0
    with soundfile.SoundFile(path, "w", samplerate=rate, channels=1, subtype="PCM_16") as wav:
        for pair in zip(korean, english, strict=True):
            for case in pair:
                samples = resolve_audio(case)
                remaining = frames - cursor
                used = min(len(samples), remaining)
                if used:
                    wav.write(samples[:used])
                    interval = {"case": case["case_id"], "start_frame": cursor, "end_frame": cursor + used}
                    if used < len(samples):
                        interval["trimmed"] = True
                    intervals.append(interval)
                    cursor += used
                silence = min(rate // 2, frames - cursor)
                if silence:
                    wav.write(np.zeros(silence, dtype=np.int16))
                    cursor += silence
                if cursor == frames:
                    return intervals
    raise ValueError("the pinned speech corpus does not cover the fixed benchmark duration")


def prepare(output):
    # FLEURS provisioning verifies the source hashes before resolving samples.
    data = ROOT / "eval/data/fleurs-ko-en"
    for relative, (digest, size) in PINS.items():
        acquire(data / relative, relative, digest, size)
    manifest = build_manifest()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        wav = Path(temporary) / f"{NAME}.wav"
        intervals = assemble(wav, manifest["cases"], ParquetAudioResolver(manifest),
                             rate=RATE, frames=SECONDS * RATE)
        with wav.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != SHA256:
            raise ValueError("fixed scoreboard recording does not match its expected SHA-256")
        record = Path(temporary) / f"{NAME}.json"
        record.write_text(json.dumps({
            "audio_sha256": digest, "audio_seconds": SECONDS, "license": "CC-BY-4.0",
            "source": "https://huggingface.co/datasets/google/fleurs", "cases": intervals,
        }, indent=2) + "\n", encoding="utf-8")
        staged = (wav, record)
        for file in staged:
            destination = output / file.name
            if destination.is_symlink() or (
                destination.exists() and destination.read_bytes() != file.read_bytes()
            ):
                raise ValueError(f"existing benchmark output differs: {destination.name}")
        for file in staged:
            destination = output / file.name
            if not destination.exists():
                destination.hardlink_to(file)
    return len(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval/data/scoreboard-baseline")
    args = parser.parse_args()
    count = prepare(args.output_dir)
    print(f"Verified {SECONDS} seconds from {count} pinned clips, SHA-256 {SHA256}")


if __name__ == "__main__":
    main()
