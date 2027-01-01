"""Prepare sidecar paths before config and model modules consume them."""

from contextlib import redirect_stdout
import os
from pathlib import Path
import sys
import tempfile

from platform_paths import (
    PRIVATE_STORE_PATH_OVERRIDES,
    application_data_root,
    path_relative_to_root,
    recordings_override,
    refuse_isolated_owner_glossary,
    register_isolation_owner_root,
)
from startup_context import get_startup_context


class DevelopmentDataIsolation:
    def __init__(self):
        self._temporary = None
        owner_env = dict(os.environ)
        owner_env.pop("MALBIT_APPLICATION_SUPPORT_DIR", None)
        self._owner_root = application_data_root(environ=owner_env).resolve()
        register_isolation_owner_root(self._owner_root)

    def _scratch(self):
        if self._temporary is None:
            self._temporary = tempfile.TemporaryDirectory(
                prefix="malbit-dev-sidecar-", dir=Path(tempfile.gettempdir()).resolve(),
            )
        return Path(self._temporary.name)

    def _inside_owner_root(self, value, child=None):
        if not value:
            return False
        try:
            path = Path(value).expanduser()
            return path_relative_to_root(path / child if child else path, self._owner_root) is not None
        except (OSError, RuntimeError, ValueError):
            return True

    @staticmethod
    def _owner_config_alias(value):
        if not value or not Path(value).is_file():
            return False
        try:
            with open(value, encoding="utf-8") as stream:
                refuse_isolated_owner_glossary(stream)
        except ValueError:
            return True
        except OSError:
            return False
        return False

    def _owner_override(self, name, value):
        return self._inside_owner_root(value) or (
            name == "MALBIT_RESOURCE_DIR" and self._inside_owner_root(value, "glossary")
        )

    def isolate_inherited_paths(self):
        try:
            support = application_data_root()
        except (OSError, RuntimeError, ValueError):
            support = None
        recordings = recordings_override()
        move_support = not support or self._inside_owner_root(support)
        if support and not move_support:
            move_support = any(
                self._inside_owner_root(support / leaf)
                for leaf in (
                    "config.json", "recordings", "sessions", "sessions-v3", "speakers",
                    *(leaf for _, leaf in PRIVATE_STORE_PATH_OVERRIDES),
                )
            )
        if move_support:
            os.environ["MALBIT_APPLICATION_SUPPORT_DIR"] = str(self._scratch())
        if self._inside_owner_root(recordings) or (move_support and not recordings):
            os.environ["MALBIT_RECORDINGS_DIR"] = str(self._scratch() / "recordings")

        config_path = os.environ.get("MALBIT_CONFIG_PATH")
        if self._inside_owner_root(config_path) or self._owner_config_alias(config_path):
            os.environ["MALBIT_CONFIG_PATH"] = str(self._scratch() / "config.json")
        self.isolate_config_paths(os.environ)

    def isolate_config_paths(self, applied):
        for name, directory in (
            ("MALBIT_RECORDINGS_DIR", "recordings"),
            *PRIVATE_STORE_PATH_OVERRIDES,
        ):
            if self._owner_override(name, applied.get(name)):
                os.environ[name] = str(self._scratch() / directory)

    def isolate_managed_recordings(self):
        if self._inside_owner_root(recordings_override()):
            os.environ["MALBIT_RECORDINGS_DIR"] = str(self._scratch() / "recordings")


def _configure_environment(*, direct_development):
    """Protect owner data before reading any direct-development config."""
    isolation = DevelopmentDataIsolation() if direct_development else None
    if isolation:
        isolation.isolate_inherited_paths()

    # Cap native model thread pools before importing NumPy or inference modules.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    from config import load

    applied = load()
    if isolation:
        isolation.isolate_config_paths(applied)
    return isolation


def configure_sidecar_environment(*, direct_development):
    # The fixed launcher forwards script arguments. Take the text-only mode
    # before main imports the recorder, models, or socket server.
    if sys.argv[1:2] != ["--malbit-dictation-cleanup-v1"]:
        return _configure_environment(direct_development=direct_development)
    startup = get_startup_context()
    if (
        sys.argv[2:] not in ([], ["--use-prod-data"])
        or not startup.base_glossary_dir
        or not startup.transport.application_support_dir
    ):
        raise SystemExit(2)
    reply = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        _configure_environment(direct_development=direct_development)
        from terminology import run_dictation_cleanup
        raise SystemExit(run_dictation_cleanup(sys.stdin.buffer, reply))
