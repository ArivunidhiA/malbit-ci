"""Resolve the ffmpeg binary robustly, including when the sidecar is spawned by
a Finder-launched .app.

A macOS app bundle launched from Finder inherits a minimal PATH
(/usr/bin:/bin:/usr/sbin:/sbin) that does NOT include Homebrew's bin dir, so a
bare `subprocess.run(["ffmpeg", ...])` raises FileNotFoundError inside the
packaged app even though ffmpeg is installed. That silently broke `audio.mp3`
production for every packaged session (the mp3 encode failed and only
`audio.wav` was written). This mirrors how the Rust shell resolves the Ollama
binary (`find_ollama_bin()` in src-tauri/src/lib.rs) by probing the known
Homebrew locations in addition to PATH. 100% local, no network.
"""
import os
import shutil

from startup_context import get_startup_context
from platform_paths import executable_name, refuse_isolated_owner_path

# Common macOS ffmpeg install locations, in priority order:
#   /opt/homebrew/bin  — Apple-Silicon Homebrew (the primary target machine)
#   /usr/local/bin     — Intel Homebrew
#   /opt/local/bin     — MacPorts
_CANDIDATE_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin")

_MISSING_SENTINEL = "__MALBIT_BUNDLED_FFMPEG_MISSING__"

_cached: str | None = None


def find_ffmpeg() -> str:
    """Return an absolute path to ffmpeg, or the bare name 'ffmpeg' as a last
    resort (preserving the original behaviour if nothing is found). Result is
    cached for the process.

    Packaging (PKG-10): a release bundle that ships without ffmpeg degrades
    every session to WAV-only (no audio.mp3) — every call site that consumes
    `_MISSING_SENTINEL` (e.g. `main.py`'s `_encode_mp3`) hits a
    FileNotFoundError and logs it as a per-encode, per-session "mp3 encode
    skipped" message, which buries the real, install-wide cause. Because the
    result here is cached for the life of the process (the `if _cached is not
    None` short-circuit above), logging the degradation at the point the
    sentinel is chosen — instead of leaving it to each downstream caller —
    means it is reported exactly ONCE per process (effectively at startup,
    since this resolves on first use, well before any session's audio would
    exist to encode), not once per session.
    """
    global _cached
    if _cached is not None:
        return _cached

    resource_root = get_startup_context().resource_dir
    if resource_root:
        bundled = os.path.join(resource_root, "ffmpeg", executable_name("ffmpeg"))
        try:
            refuse_isolated_owner_path(bundled)
        except OSError:
            pass
        else:
            if os.path.isfile(bundled) and os.access(bundled, os.X_OK):
                _cached = bundled
                return _cached

    production = os.environ.get("MALBIT_PRODUCTION") == "1"
    found = None if production else shutil.which("ffmpeg")
    if found:
        _cached = found
        return _cached

    for d in (() if production else _CANDIDATE_DIRS):
        cand = os.path.join(d, "ffmpeg")
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            _cached = cand
            return _cached

    if production:
        # Logged exactly once for the process (see the `_cached` short-circuit
        # above) instead of leaving each caller to discover and log a bare
        # FileNotFoundError per session — see docstring above and PKG-10.
        print(
            "[ffmpeg] WARNING: no bundled ffmpeg found in this packaged build "
            "(the bundled ffmpeg executable is missing). Every session for "
            "the rest of this process's lifetime will store audio.wav only — "
            "no audio.mp3 will be produced. See USER_GUIDE.md.",
            flush=True,
        )
        _cached = _MISSING_SENTINEL
    else:
        _cached = "ffmpeg"
    return _cached
