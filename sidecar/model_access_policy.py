"""Fail-closed process-boundary guard for tests that forbid real models.

``sidecar/conftest.py`` can monkeypatch sockets and MLX calls only inside the
pytest process. Subprocesses inherit ``MALBIT_FORBID_REAL_MODELS=1`` and this
module enforces the same intent at product-owned model seams. Production is
unchanged unless that explicit test variable is present.
"""

from __future__ import annotations

import os
import urllib.parse
from collections.abc import Callable


def real_loopback_service(target: str, default_port: int) -> bool:
    """Whether *target* names the app's real well-known loopback service.

    Tests use ephemeral loopback servers extensively.  Those are controlled
    fakes and must remain reachable; only the product ports are real services.
    """
    try:
        parsed = urllib.parse.urlparse(target)
        return (
            parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            and (parsed.port or default_port) == default_port
        )
    except ValueError:
        return False


def refuse_real_model(kind: str, target: str, *, real: bool = True) -> None:
    if real and os.environ.get("MALBIT_FORBID_REAL_MODELS") == "1":
        raise RuntimeError(
            "MALBIT_FORBID_REAL_MODELS=1 forbids loading or connecting to "
            f"the real {kind} model ({target}). Inject a fake backend or mark "
            "the test allow_real_models."
        )


def standard_library_io(callback: Callable[..., object], module: str, name: str) -> bool:
    """True only for the un-replaced I/O callable owned by the stdlib.

    Unit tests commonly replace ``urllib.request.urlopen`` with an in-memory
    recorder while intentionally keeping the production endpoint string.  The
    subprocess guard must distinguish that controlled fake from a real wire
    call; otherwise the guard makes the tests less truthful by forcing them to
    bypass the product adapter.
    """
    return (
        getattr(callback, "__module__", None) == module
        and getattr(callback, "__name__", None) == name
    )
