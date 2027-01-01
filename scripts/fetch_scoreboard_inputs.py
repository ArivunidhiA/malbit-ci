#!/usr/bin/env python3
"""Provision the pinned public code-switching and environmental-noise inputs."""

from urllib.request import urlopen

from .fetch_acceptance_fleurs import ROOT, acquire


HIKE_SOURCE = "https://huggingface.co/datasets/thetaone-ai/HiKE/resolve/255609b24005e1fcce3f8b3a452260aaf2872cc9"
ESC_SOURCE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
HIKE_FILE = "hike-test/test-00000-of-00001.parquet"
ESC_FILES = (
    ("1-17367-A-10.wav", "d732acd2e0c7c40405968010f49f250740c86998fc416eff2ed5330fc8c89dea",
     "Rain, cognito perceptu, CC0"),
    ("1-17150-A-12.wav", "3d278bc2034dfb83881491a8eec97de6f1239f0a5b8a7c02be46b5aab0a51609",
     "Crackling fire, lgarrett, CC BY"),
    ("1-28135-A-11.wav", "4d04b84d490c4d9ab28a52c4c96d1b14c2f8b132fc4be38166197ae814920742",
     "Sea waves, HerbertBoland, CC BY"),
)


def provision():
    data = ROOT / "eval/data"
    acquire(
        data / HIKE_FILE, HIKE_FILE,
        "cc807d5e31c92df85a46445b28df2b239f7fb33943a35502161af61c1ee8b4d0", 235089121,
        fetch=lambda _: urlopen(f"{HIKE_SOURCE}/data/test-00000-of-00001.parquet", timeout=60),
    )
    print("Verified pinned HiKE test shard (Apache-2.0).")
    for name, digest, attribution in ESC_FILES:
        acquire(
            data / "esc10-test" / name, name, digest, 441044,
            fetch=lambda relative: urlopen(f"{ESC_SOURCE}/audio/{relative}", timeout=60),
        )
        print(f"Verified pinned ESC-10 clip {name} ({attribution}).")


if __name__ == "__main__":
    provision()
