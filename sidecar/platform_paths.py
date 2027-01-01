"""Cross-platform filesystem and artifact naming for Malbit.

The production privacy boundary is one per-user application-data directory.
Nothing in this module performs I/O or network access beyond resolving paths,
which keeps it usable by the installer, sidecar, diagnostics and tests.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from startup_context import get_startup_context


# Private stores whose path overrides can otherwise survive a
# development or pytest redirect of the application data root.
PRIVATE_STORE_PATH_OVERRIDES = (
    ("MALBIT_GLOSSARY_OVERRIDE_DIR", "glossary"),
    ("MALBIT_PURGE_TOMBSTONE_DB", "purge-tombstones.sqlite3"),
    ("MALBIT_MEETING_MEMORY_PATH", "meeting-memory.db"),
    ("MALBIT_SEARCH_INDEX_PATH", "search-index.db"),
    ("MALBIT_KNOWLEDGE_BASE_DIR", "knowledge-base"),
    ("MALBIT_MT_MEMORY_PATH", "translation-memory.jsonl"),
    ("MALBIT_GLOSSARY_DIR", "base-glossary"),
    ("MALBIT_RESOURCE_DIR", "resources"),
)

# Files read by the base and machine-local glossary loaders. Directory aliases
# need leaf identity checks because hardlinking one file does not alias its parent.
_GLOSSARY_FILES = (
    "protected_terms.json", "domain_glossary.json", "source_side_ko_only.json",
    "user_dictionary.json", "user_vocabulary.json", "candidates.json",
    "protected_terms.local.json", "domain_glossary.local.json",
    "source_side_ko_only.local.json", "user_dictionary.local.json",
    "learned_rewrites.json", "correction_learning_candidates.local.json",
    "approved_translation_memory.local.jsonl", "user_vocabulary.local.json",
)
_ISOLATION_OWNER_ROOTS: set[Path] = set()
_ISOLATION_OWNER_GLOSSARY_IDENTITIES: set[tuple[int, int]] = set()
_ISOLATION_OWNER_METADATA_UNAVAILABLE = False
_TEST_OWNER_ROOTS: set[Path] = set()
_TEST_OWNER_POSIX_PREFIXES: tuple[str, ...] = ()


def guard_test_owner_io(*roots: Path) -> None:
    """Block Python file and SQLite opens into owner data, including aliases."""
    global _TEST_OWNER_POSIX_PREFIXES
    if not _TEST_OWNER_ROOTS:
        sys.addaudithook(_audit_test_owner_io)
    for root in roots:
        _TEST_OWNER_ROOTS.update((root.absolute(), root.resolve()))
    if os.name == "posix":
        _TEST_OWNER_POSIX_PREFIXES = tuple(str(root).rstrip("/") + "/" for root in _TEST_OWNER_ROOTS)


def _audit_test_owner_io(event, args):
    if event not in {"open", "sqlite3.connect"} or not isinstance(args[0], (str, bytes)):
        return
    name = os.fsdecode(args[0])
    if event == "sqlite3.connect":
        if name in {"", ":memory:"}:
            return
        if name.startswith("file:"):
            uri = urlsplit(name)
            name = unquote(uri.path)
            if os.name == "nt" and name.startswith("/") and name[2:3] == ":":
                name = name[1:]
            if uri.netloc and uri.netloc.lower() != "localhost":
                name = "//" + uri.netloc + name
    name = os.path.abspath(name)
    if _TEST_OWNER_POSIX_PREFIXES:
        if (name.rstrip("/") + "/").startswith(_TEST_OWNER_POSIX_PREFIXES):
            raise RuntimeError("owner data is unavailable in test mode")
        # Resolve each open independently. A path may be redirected by a
        # symlink installed after an earlier open completed.
        try:
            resolved_name = os.path.realpath(name)
        except (OSError, RuntimeError, ValueError):
            return
        if (resolved_name.rstrip("/") + "/").startswith(_TEST_OWNER_POSIX_PREFIXES):
            raise RuntimeError("owner data is unavailable in test mode")
        return

    path = Path(name)
    if any(path.is_relative_to(root) for root in _TEST_OWNER_ROOTS):
        raise RuntimeError("owner data is unavailable in test mode")
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return
    if any(resolved.is_relative_to(root) for root in _TEST_OWNER_ROOTS):
        raise RuntimeError("owner data is unavailable in test mode")


_OWNER_IDENTITY_PATHS = (
    "config.json",
    "config.json.capture-batching.json",
    "config.json.counterparty.local.json",
    *(
        os.path.join(directory, name)
        for directory in ("glossary", "base-glossary", os.path.join("resources", "glossary"))
        for name in _GLOSSARY_FILES
    ),
)


def _owner_glossary_identities(root: Path):
    root_path = os.fspath(root)
    for relative in _OWNER_IDENTITY_PATHS:
        try:
            info = os.stat(os.path.join(root_path, relative))
        except FileNotFoundError:
            continue
        yield info.st_dev, info.st_ino


def register_isolation_owner_root(root: Path) -> None:
    """Retain owner provenance before test/development HOME redirection."""
    global _ISOLATION_OWNER_METADATA_UNAVAILABLE
    root = root.resolve()
    try:
        _ISOLATION_OWNER_GLOSSARY_IDENTITIES.update(_owner_glossary_identities(root))
    except OSError:
        # Optional owner state must not stop scratch startup. Refuse the
        # isolated local reader if its finite identity scan is incomplete.
        _ISOLATION_OWNER_METADATA_UNAVAILABLE = True
    _ISOLATION_OWNER_ROOTS.add(root)


def refuse_isolated_owner_glossary(stream) -> None:
    """Check the opened descriptor without reopening its mutable pathname."""
    if not _ISOLATION_OWNER_ROOTS:
        return
    if _ISOLATION_OWNER_METADATA_UNAVAILABLE:
        raise ValueError("owner glossary identity is unavailable in isolated development")
    info = os.fstat(stream.fileno())
    identity = info.st_dev, info.st_ino
    if identity in _ISOLATION_OWNER_GLOSSARY_IDENTITIES:
        raise ValueError("owner glossary is unavailable in isolated development")
    for root in _ISOLATION_OWNER_ROOTS:
        if identity in set(_owner_glossary_identities(root)):
            raise ValueError("owner glossary is unavailable in isolated development")


def refuse_isolated_owner_path(path: str | Path) -> None:
    """Refuse owner ancestry even when the target leaf does not exist yet."""
    for root in _ISOLATION_OWNER_ROOTS:
        if path_relative_to_root(Path(path), root) is not None:
            raise OSError("owner path is unavailable in isolated development")


def platform_id(system: str | None = None, machine: str | None = None) -> str:
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    aliases = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}
    architecture = aliases.get(machine, machine)
    if system == "darwin":
        return f"macos-{architecture}"
    if system == "windows":
        return f"windows-{architecture}"
    return f"{system}-{architecture}"


def application_data_override() -> str | None:
    return os.environ.get("MALBIT_APPLICATION_SUPPORT_DIR") or (
        get_startup_context().transport.application_support_dir
    )


def application_data_root(
    *,
    system: str | None = None,
    environ: dict[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    override = application_data_override() if environ is None else env.get("MALBIT_APPLICATION_SUPPORT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    system = (system or platform.system()).lower()
    home = home or Path.home()
    if system == "windows":
        local = env.get("LOCALAPPDATA")
        if local:
            return Path(local) / "Malbit"
        return home / "AppData" / "Local" / "Malbit"
    if system == "darwin":
        return home / "Library" / "Application Support" / "Malbit"
    xdg = env.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else home / ".local" / "share") / "malbit"


def recordings_override() -> str | None:
    return os.environ.get("MALBIT_RECORDINGS_DIR") or get_startup_context().transport.recordings_dir


def legacy_recordings_root() -> str:
    return recordings_override() or str(Path(__file__).absolute().parents[1] / "recordings")


def sessions_root() -> str:
    return recordings_override() or str(application_data_root() / "sessions")


def speaker_registry_path() -> str:
    return str(application_data_root() / "speakers")


def search_index_path() -> str:
    return str(application_data_root() / "search-index.db")


def test_owner_roots() -> tuple[Path, ...]:
    """Protect both the inherited platform location and its conventional default."""
    env = dict(os.environ)
    env.pop("MALBIT_APPLICATION_SUPPORT_DIR", None)
    return application_data_root(environ=env), application_data_root(environ={})


if get_startup_context().isolate_owner_data:
    guard_test_owner_io(*test_owner_roots())
elif "PYTEST_CURRENT_TEST" in os.environ:
    inherited = tuple(Path(path) for path in json.loads(
        os.environ.get("_MALBIT_PYTEST_OWNER_ROOTS", "[]")
    ))
    guard_test_owner_io(*(inherited or test_owner_roots()))


def path_relative_to_root(path: Path, root: Path) -> Path | None:
    """Recognize paths resolving into, or passing through, the owner root."""
    resolved_path, root = path.resolve(), root.resolve()
    # External hardlinks have no owner directory in their resolved ancestry.
    # Only multiply linked files need the finite private-leaf identity scan.
    try:
        if resolved_path.samefile(root / path.name):
            return Path(path.name)
    except OSError:
        pass
    try:
        if resolved_path.is_file() and resolved_path.stat().st_nlink > 1:
            for leaf in ("config.json", *(leaf for _, leaf in PRIVATE_STORE_PATH_OVERRIDES)):
                try:
                    if resolved_path.samefile(root / leaf):
                        return Path(leaf)
                except OSError:
                    continue
    except OSError:
        pass
    if resolved_path.is_dir():
        for child in (resolved_path, resolved_path / "glossary"):
            for name in _GLOSSARY_FILES:
                candidate = child / name
                try:
                    if not candidate.is_file() or candidate.stat().st_nlink < 2:
                        continue
                except OSError:
                    continue
                for owner in (root / "glossary", root / "base-glossary", root / "resources/glossary"):
                    # A hardlink can expose an owner leaf under another
                    # loader filename, so compare the finite known leaf set.
                    for owner_name in _GLOSSARY_FILES:
                        try:
                            if candidate.samefile(owner / owner_name):
                                return owner.relative_to(root)
                        except OSError:
                            continue
    # A configured owner store can itself link to a different volume. Keep
    # checking its parent spelling when resolving the whole path escapes root.
    path = Path(os.path.abspath(path))
    for prefix in (path, *path.parents):
        resolved = resolved_path if prefix == path else prefix.resolve()
        for candidate in (resolved, *resolved.parents):
            try:
                if candidate == root or candidate.samefile(root):
                    return resolved.relative_to(candidate) / path.relative_to(prefix)
            except OSError:
                continue
    return None


def executable_name(base: str, *, system: str | None = None) -> str:
    return f"{base}.exe" if (system or platform.system()).lower() == "windows" else base


def bundled_python_relative(*, system: str | None = None) -> Path:
    if (system or platform.system()).lower() == "windows":
        return Path("runtime") / "python" / "python.exe"
    return Path("runtime") / "python" / "bin" / "python3"
