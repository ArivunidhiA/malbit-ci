#!/usr/bin/env python3
"""Retrieve the pinned speech detector for offline acceptance replay."""

from urllib.request import urlopen

from sidecar.integrity import KNOWN_MODELS

from .fetch_acceptance_fleurs import ROOT, acquire


MODEL = "silero_vad.onnx"
MODEL_SIZE = 643_854


def main():
    metadata = KNOWN_MODELS[MODEL]
    destination = ROOT / "sidecar" / "models" / MODEL
    acquire(destination, MODEL, metadata["sha256"], MODEL_SIZE,
            fetch=lambda _: urlopen(metadata["source"], timeout=60))
    print(f"Verified acceptance model: {MODEL}")


if __name__ == "__main__":
    main()
