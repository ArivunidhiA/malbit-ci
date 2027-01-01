"""Platform-neutral ASR backend boundary."""

from .backend import ASRBackend, ASRCapabilities, build_backend, capabilities_for_engine

__all__ = ["ASRBackend", "ASRCapabilities", "build_backend", "capabilities_for_engine"]
