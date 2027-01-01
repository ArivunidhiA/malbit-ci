#!/usr/bin/env python3
"""Acquire only the pinned public FLEURS test artifacts used by acceptance."""

import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd"
PINS = {
    "data/ko_kr/test.tsv": (
        "cf2f7c8765f6203e3c46ef620d5e936d3f331b6e8865455557777dd1347517f5", 211844,
    ),
    "data/en_us/test.tsv": (
        "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca", 367864,
    ),
    "parquet-data/ko_kr/test-00000-of-00001.parquet": (
        "1a8319fc61c7996e8c15acde633786de97054e28ae1e463eb13901716176a7ec", 291159866,
    ),
    "parquet-data/en_us/test-00000-of-00001.parquet": (
        "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d", 401722686,
    ),
}


def fetch(relative):
    return urlopen(f"{BASE}/{relative}", timeout=60)


def acquire(target, relative, expected_sha, expected_size, *, fetch=fetch):
    if target.is_symlink():
        raise ValueError(f"{relative}: pinned artifact cannot be a symlink")
    if target.exists():
        if target.is_file() and target.stat().st_size == expected_size:
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha:
                    return
        raise ValueError(f"{relative}: existing artifact does not match its pin")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        staged = Path(folder) / "download"
        size = 0
        digest = hashlib.sha256()
        with fetch(relative) as source, staged.open("xb") as stream:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > expected_size:
                    raise ValueError(f"{relative}: exceeds pinned size")
                digest.update(chunk)
                stream.write(chunk)
        if size != expected_size or digest.hexdigest() != expected_sha:
            raise ValueError(f"{relative}: download does not match its pin")
        target.hardlink_to(staged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "eval/data/fleurs-ko-en")
    args = parser.parse_args()
    for relative, (digest, size) in PINS.items():
        acquire(args.data_root / relative, relative, digest, size)
        print(f"Verified public FLEURS artifact: {relative}")


if __name__ == "__main__":
    main()
