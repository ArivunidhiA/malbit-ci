"""`D0M.001` — macOS Application Support / session integration for format v3.

Acceptance: *"Start/Stop/recovery and storage semantics pass on APFS."* This is
the module that puts `storage_v3`, `job_journal`, `pcm_chunks` and
`session_stop` onto a real filesystem and drives a real session through
Start → capture → Stop → finalize → recovery.

## The one design decision that matters most

v3 sessions live in **`<Application Support>/Malbit/sessions-v3/`**, a
different directory from v2's `sessions/`.

That is not tidiness. `session_recovery.py`'s v2 recorder currently holds
users' real meeting recordings and its own crash-recovery pass
(`recover_durable_sessions`) walks `sessions/` and acts on what it finds. If
v3 sessions were written into the same tree, that v2 recovery pass would meet
directories it does not understand *while looking for work to redo*. Keeping
the trees disjoint means a v3 bug cannot reach a v2 recording, and v2's
recovery cannot reach a v3 session — which is the property that makes it safe
to develop this layer at all while the old one is still the shipped default.

The v3 mirror stays off by default. Nothing here changes that;
`v3_enabled()` merely reports whether the operator opted in.

## APFS specifics this exercises

* directory entries fsynced after create/rename (APFS will happily give you a
  file whose name is not durable);
* `0o700` on the session directory, because Application Support is inside the
  user's home and inherits a permissive umask otherwise;
* atomic `os.replace` for every projection and record;
* case-insensitivity is not relied on anywhere — every filename in this layer
  is lowercase and distinct regardless of case folding.
"""
from __future__ import annotations

import json
import os
import stat
import uuid
from dataclasses import dataclass, field
from typing import Iterable

import job_journal
import pcm_chunks
import session_stop
import storage_codec
import storage_v3
import session_lifecycle
from job_journal import JobJournal
from pcm_chunks import ChunkedPCMWriter
from platform_paths import application_data_root
from storage_codec import StorageCodec
from storage_v3 import (
    SessionStorageError,
    SingleWriterAppendLog,
    canonical_json_bytes,
)

# Deliberately NOT "sessions" — see the module docstring.
V3_DIRNAME = "sessions-v3"
LIFECYCLE_LOG_NAME = "events.v3"
PCM_SUFFIX = ".pcm.v3"


def sessions_root(base: str | None = None) -> str:
    """Where v3 sessions live. `MALBIT_APPLICATION_SUPPORT_DIR` (already the
    documented test/override hook used across this codebase) redirects it."""
    if base:
        return os.path.abspath(base)
    return os.path.join(str(application_data_root()), V3_DIRNAME)


def v3_enabled() -> bool:
    """True only when the operator explicitly opted in. Default is v2."""
    from startup_context import get_startup_context

    return get_startup_context().session_v3_mirror


def remediate_legacy_session_permissions(
    root: str | None = None, *, recursive: bool = True,
) -> None:
    """Backfill 0o700/0o600 onto session directories/files written before
    `start()` began chmod'ing on create -- a stale APFS umask leaves those at
    0o755/0o644, world-readable, including real meeting audio.

    Files are always inspected, even inside an already-0o700 directory:
    an earlier version of this function skipped a directory's files
    whenever the directory itself was already 0o700, on the assumption
    that the two are always hardened together. That assumption is false in
    practice -- a directory created 0o700 by `start()` can still gain files
    at 0o644 later (this function's own dry run against the owner's real
    tree found 2,082 such files, all under already-0o700 directories, so a
    world-traversable path never actually exposed them today -- but the
    file mode itself was still wrong, and defense-in-depth means it should
    not depend on every ancestor directory staying 0o700 forever). An exact
    mode comparison is required before chmod: even a same-mode chmod changes
    ctime on supported filesystems, invalidating descriptor-bound publication
    authority for a successfully prepared post-job.

    Permissions only -- never touches file content, never deletes, never
    follows a symlink (an unrelated file a symlink happens to point at must
    never have its mode changed just because something inside a session
    directory links to it). Never raises: a single unreadable or
    unchmoddable entry is skipped rather than aborting the walk, because a
    permissions repair must never be the reason the sidecar fails to boot.
    """
    if os.name == "nt":  # no POSIX modes; new files get their DACL at creation
        return
    root = sessions_root(root)
    if os.path.islink(root) or not os.path.isdir(root):
        return
    if recursive:
        walker = os.walk(root)
    else:
        try:
            filenames = [
                entry.name for entry in os.scandir(root)
                if entry.is_file(follow_symlinks=False)
            ]
        except OSError:
            filenames = []
        walker = ((root, (), filenames),)
    for dirpath, dirnames, filenames in walker:
        # Never descend through a directory symlink.  ``os.walk`` does not
        # follow them by default, but pruning also prevents a later refactor
        # from accidentally changing this authority boundary.
        if isinstance(dirnames, list):
            dirnames[:] = [
                name for name in dirnames
                if not os.path.islink(os.path.join(dirpath, name))
            ]
        try:
            directory_info = os.lstat(dirpath)
            if (stat.S_ISDIR(directory_info.st_mode)
                    and stat.S_IMODE(directory_info.st_mode) != 0o700):
                os.chmod(dirpath, 0o700, follow_symlinks=False)
        except OSError:
            pass
        for name in filenames:
            path = os.path.join(dirpath, name)
            try:
                file_info = os.lstat(path)
                if (not stat.S_ISREG(file_info.st_mode)
                        or stat.S_IMODE(file_info.st_mode) == 0o600):
                    continue
                os.chmod(path, 0o600, follow_symlinks=False)
            except OSError:
                continue


@dataclass
class SessionPaths:
    directory: str
    record: str
    lifecycle_log: str
    jobs_log: str
    pcm: dict[str, str] = field(default_factory=dict)

    @classmethod
    def for_session(cls, root: str, session_id: str) -> "SessionPaths":
        directory = os.path.join(root, session_id)
        return cls(
            directory=directory,
            record=os.path.join(directory, storage_v3.V3_RECORD_NAME),
            lifecycle_log=os.path.join(directory, LIFECYCLE_LOG_NAME),
            jobs_log=os.path.join(directory, job_journal.JOBS_LOG_NAME),
            pcm={channel: os.path.join(directory, f"{channel}{PCM_SUFFIX}")
                 for channel in storage_v3.CHANNELS},
        )


class SessionStoreV3:
    """One v3 session on disk, from Start to a terminal state.

    Not wired into the live capture path. `main.py`/`session_recovery.py` are
    untouched; this is the component a future cutover would call, proven
    end to end on its own first.
    """

    def __init__(self, *, root: str | None = None,
                 codec: StorageCodec | None = None,
                 chunk_samples: int = pcm_chunks.DEFAULT_CHUNK_SAMPLES):
        self.root = sessions_root(root)
        self.codec = codec or storage_codec.select_codec()
        self.chunk_samples = chunk_samples
        self.paths: SessionPaths | None = None
        self.record: dict | None = None
        self._lifecycle: SingleWriterAppendLog | None = None
        self._jobs: JobJournal | None = None
        self._pcm: dict[str, ChunkedPCMWriter] = {}
        self._state = "starting"
        self._capture_epoch = 1
        self._frames_authorized = False
        self._lifecycle_producer_lease = None

    # -- start -----------------------------------------------------------
    @classmethod
    def reopen(cls, directory: str, *, codec: StorageCodec | None = None
               ) -> "SessionStoreV3":
        """Re-attach to a session already on disk, for crash recovery.

        Deliberately NOT a second `start()`: it never creates a directory,
        never writes a record, and leaves `_frames_authorized` False, so a
        recovery pass physically cannot append new audio to a meeting that is
        over. The exclusive `flock` on the lifecycle and job logs is what makes
        this safe to call at startup — a session a LIVE sidecar still owns
        raises `WriterConflict` here rather than being recovered underneath it.
        """
        store = cls(root=os.path.dirname(os.path.abspath(directory)),
                    codec=codec)
        session_id = os.path.basename(os.path.abspath(directory))
        try:
            store._lifecycle_producer_lease = (
                session_lifecycle.acquire_artifact_producer(session_id)
            )
        except (
            session_lifecycle.SessionPurged,
            session_lifecycle.SessionWorkBusy,
        ) as error:
            raise SessionStorageError(
                "purged session identity cannot be recovered"
            ) from error
        paths = SessionPaths.for_session(store.root,
                                         session_id)
        try:
            record = storage_v3.read_session_record(
                paths.directory, codec=store.codec
            )
        except BaseException:
            store.close()
            raise
        store.paths = paths
        store.record = record
        try:
            store._lifecycle = SingleWriterAppendLog(paths.lifecycle_log,
                                                     store.codec)
            store._jobs = JobJournal(paths.directory, store.codec)
        except BaseException:
            # Either lock can be the one a live sidecar still holds. Give back
            # whichever was acquired: a half-open store would keep an exclusive
            # lock on a session this call has already decided not to touch.
            store.close()
            raise
        try:
            # The append-only lifecycle log is the AUTHORITY, not the record.
            # The record is only rewritten at stop/finalize, so a session
            # killed while recording still has `"starting"` in it — replaying
            # the log is the difference between recovery seeing a session it
            # can seal and recovery refusing a `starting -> stop` transition
            # that is not in the table.
            state, epoch = record["lifecycle_state"], int(
                record.get("capture_epoch", 1) or 1)
            payloads, _repair = storage_v3.read_log(
                paths.lifecycle_log, store.codec)
            for payload in payloads:
                try:
                    row = json.loads(payload.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):   # pragma: no cover
                    continue
                if row.get("applied"):
                    state = row.get("to_state") or state
                    epoch = int(row.get("capture_epoch") or epoch)
            store._state = state
            store._capture_epoch = epoch
            store._frames_authorized = False
            return store
        except BaseException:
            # Recovery acquired three independent owners above: the lifecycle
            # producer lease and both append-log writer locks.  A corrupt but
            # decodable applied row can fail while folding state, after all
            # three are live.  The caller never receives ``store`` in that
            # case, so this method is the only owner able to release them.
            store.close()
            raise

    def start(self, session_id: str | None = None, *, mode: str = "meeting",
              language_policy: str = "auto", **context) -> str:
        """Create the session and make it durable BEFORE accepting audio.

        Ordering is the point: the directory, the record and the lifecycle
        journal are all fsynced before `_frames_authorized` flips. A frame
        accepted before the journal exists is a frame with nowhere to go.
        """
        if self.paths is not None:
            # Idempotent reconnect: never replace an active session.
            return self.record["session_id"]
        session_id = session_id or str(uuid.uuid4())
        lease = None
        try:
            lease = session_lifecycle.acquire_artifact_producer(session_id)
            self._lifecycle_producer_lease = lease
            return self._start_admitted(
                session_id,
                mode=mode,
                language_policy=language_policy,
                **context,
            )
        except (
            session_lifecycle.SessionPurged,
            session_lifecycle.SessionWorkBusy,
        ) as error:
            if lease is not None:
                lease.close()
            self._lifecycle_producer_lease = None
            raise SessionStorageError(
                "purged session identity cannot be reused"
            ) from error
        except BaseException:
            # Close every partial log/writer before releasing the producer
            # lease; retain the directory for startup recovery, but revoke
            # this failed object generation permanently.
            self.close()
            self.paths = None
            self.record = None
            self._state = "failed_start"
            raise

    def _start_admitted(
        self,
        session_id: str,
        *,
        mode: str,
        language_policy: str,
        **context,
    ) -> str:
        os.makedirs(self.root, mode=0o700, exist_ok=True)
        paths = SessionPaths.for_session(self.root, session_id)
        if os.path.exists(paths.directory):
            raise SessionStorageError(
                f"session directory already exists: {paths.directory}")
        os.makedirs(paths.directory, mode=0o700, exist_ok=False)
        try:
            os.chmod(paths.directory, 0o700)
        except OSError:                        # pragma: no cover - platform
            pass
        storage_v3.fsync_dir(self.root)

        # storage_profile names the PROFILE, not the codec, because that is
        # what a reader passes back to `select_codec()` to get the same codec.
        record = storage_v3.new_session_record(
            session_id=session_id, mode=mode, language_policy=language_policy,
            storage_profile=("encrypted" if self.codec.info.confidential
                             else "plaintext"),
            **context)
        storage_v3.write_session_record(paths.directory, record,
                                        codec=self.codec)

        self.paths = paths
        self.record = record
        self._lifecycle = SingleWriterAppendLog(paths.lifecycle_log, self.codec)
        self._jobs = JobJournal(paths.directory, self.codec)
        self._state = "starting"
        self._append_lifecycle("start")
        self._frames_authorized = True
        return session_id

    def _append_lifecycle(self, command: str) -> storage_v3.LifecycleOutcome:
        outcome = storage_v3.apply_lifecycle(self._state, command,
                                             capture_epoch=self._capture_epoch)
        # Rejected commands are journaled too. "We refused a stop because the
        # session was already sealed" is exactly the kind of fact an incident
        # investigation needs and that a silent no-op destroys.
        self._lifecycle.append(canonical_json_bytes({
            "command": command,
            "from_state": self._state,
            "to_state": outcome.state,
            "applied": outcome.applied,
            "reason": outcome.reason,
            "detail": outcome.detail,
            "capture_epoch": outcome.capture_epoch,
        }))
        self._state, self._capture_epoch = outcome.state, outcome.capture_epoch
        return outcome

    # -- capture ---------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def session_id(self) -> str | None:
        return self.record["session_id"] if self.record else None

    @property
    def jobs(self) -> JobJournal:
        if self._jobs is None:
            raise SessionStorageError("no active session")
        return self._jobs

    def add_audio(self, channel: str, samples) -> int:
        """Append audio. Silently ignores frames once authorization is
        revoked — the Stop path revokes BEFORE waiting for EOS, and a helper
        that keeps sending must not be able to extend the session."""
        if not self._frames_authorized or self.paths is None:
            return 0
        if channel not in storage_v3.CHANNELS:
            raise SessionStorageError(f"unknown channel: {channel!r}")
        writer = self._pcm.get(channel)
        if writer is None:
            writer = ChunkedPCMWriter(self.paths.pcm[channel], self.codec,
                                      chunk_samples=self.chunk_samples)
            self._pcm[channel] = writer
        return writer.add_samples(samples)

    def durable_sample_counts(self) -> dict[str, int]:
        return {channel: writer.samples_written
                for channel, writer in self._pcm.items()}

    @property
    def active_channels(self) -> tuple[str, ...]:
        """Channels this session has actually written PCM for.

        A caller narrowing `stop(channels=...)` to the channels a *session*
        declared must still include these, or sealing would write a 0 sample
        count over a channel whose `.pcm.v3` is sitting right there on disk.
        """
        return tuple(sorted(self._pcm))

    # -- stop ------------------------------------------------------------
    def stop_controller(self, *, channels: Iterable[str] | None = None,
                        eos_probe=None, flush_channel=None,
                        **budgets) -> session_stop.StopController:
        """Build a `StopController` bound to THIS session's durable handles.

        The one public place the injection seam is assembled. `stop()` below
        uses it, and so does the crash-recovery supervisor — which reopens a
        session whose `ChunkedPCMWriter`s died with the process and therefore
        has to supply its own `flush_channel` that reads the durable on-disk
        index instead. Everything else (revoke, pending-span persist, the
        lifecycle journal) is identical between the two, which is the point:
        recovery seals a session through exactly the same controller the live
        Stop path does, not a lookalike.
        """
        return session_stop.StopController(
            channels=(storage_v3.CHANNELS if channels is None else channels),
            eos_probe=eos_probe or (lambda channel: True),
            flush_channel=flush_channel or self._flush_channel,
            revoke_frames=self._revoke_frames,
            persist_pending=self._persist_pending,
            record_transition=self._record_transition,
            **budgets)

    def stop(self, requested_session_id: str | None = None, *,
             eos_probe=None, controller: session_stop.StopController | None = None,
             channels: Iterable[str] | None = None
             ) -> session_stop.StopOutcome:
        """Seal the session. Returns the truthful `StopOutcome` (D0.008)."""
        if self.paths is None or self.record is None:
            raise SessionStorageError("stop without an active session")
        active = self.record["session_id"]
        requested = requested_session_id or active
        controller = controller or self.stop_controller(
            channels=channels, eos_probe=eos_probe)
        outcome = controller.stop(requested, active,
                                  lifecycle_state=self._state)
        if not outcome.performed:
            # Stale id or idempotent second Stop: `outcome.channels` is empty
            # and writing it back would zero a real session's sample counts.
            return outcome
        self.record["channel_sample_counts"] = {
            channel: 0 for channel in storage_v3.CHANNELS}
        for seal in outcome.channels:
            self.record["channel_sample_counts"][seal.channel] = seal.end_sample
        self.record["capture_faults"] = list(outcome.faults)
        self.record["stop_reason_code"] = outcome.reason_code
        self.record["lifecycle_state"] = self._state
        self.record["content_version"] += 1
        self._write_record()
        return outcome

    def _revoke_frames(self) -> None:
        self._frames_authorized = False

    def _flush_channel(self, channel: str) -> int:
        writer = self._pcm.get(channel)
        if writer is None:
            return 0
        writer.flush()
        return writer.samples_written

    def _persist_pending(self) -> None:
        if self._jobs is not None:
            self._jobs.commit_projection()

    def _record_transition(self, state: str) -> None:
        command = {"quiescing": "stop", "sealed": "seal"}.get(state)
        if command:
            self._append_lifecycle(command)

    def _write_record(self) -> None:
        assert self.paths is not None and self.record is not None
        storage_v3.atomic_write_record(
            self.paths.record, canonical_json_bytes(self.record), self.codec)

    # -- finalize --------------------------------------------------------
    def finalize(self, outcome: session_stop.StopOutcome, *,
                 write_wav: bool = True, write_mp3: bool = False) -> dict:
        """sealed -> finalizing -> complete / complete_degraded / failed.

        The terminal state comes from `outcome.terminal_state_hint`, i.e. from
        what Stop actually observed, so a session with a capture discontinuity
        reports `complete_degraded` even though every subsequent step
        succeeded. Reporting `complete` there would be the exact untruthfulness
        D0.008 forbids.
        """
        if self.paths is None or self.record is None:
            raise SessionStorageError("finalize without a session")
        self._append_lifecycle("finalize")
        artifacts = self.record["artifact_status"]
        if write_wav:
            try:
                present = {channel: path
                           for channel, path in self.paths.pcm.items()
                           if os.path.isfile(path)}
                frames = 0
                if len(present) > 1:
                    frames = pcm_chunks.stream_mix_wav(
                        present, os.path.join(self.paths.directory, "audio.wav"),
                        self.codec)
                elif present:
                    channel, path = next(iter(present.items()))
                    frames = pcm_chunks.stream_wav(
                        path, os.path.join(self.paths.directory, "audio.wav"),
                        self.codec)
                if write_mp3 and frames:
                    pcm_chunks.export_mp3(
                        os.path.join(self.paths.directory, "audio.wav"),
                        os.path.join(self.paths.directory, "audio.mp3"))
            except Exception as exc:
                # Audio export failing must not lose the PCM. Name it and
                # carry on to a truthful degraded terminal state.
                self.record["processing_faults"] = list(
                    self.record.get("processing_faults") or []) + [
                        f"audio_export_failed:{exc}"]

        terminal = outcome.terminal_state_hint
        command = {"complete": "complete", "complete_degraded": "degrade",
                   "failed": "fail"}[terminal]
        self._append_lifecycle(command)
        self.record["lifecycle_state"] = self._state
        self.record["phase"] = "capture" if terminal == "failed" else "audio_encode"
        self.record["recoverable_work"] = _recoverable_work(artifacts)
        self.record["content_version"] += 1
        self._write_record()
        return dict(self.record)

    def close(self) -> None:
        for writer in self._pcm.values():
            try:
                writer.close()
            except Exception:                  # pragma: no cover - defensive
                pass
        self._pcm.clear()
        if self._jobs is not None:
            self._jobs.close()
            self._jobs = None
        if self._lifecycle is not None:
            self._lifecycle.close()
            self._lifecycle = None
        self._frames_authorized = False
        lease, self._lifecycle_producer_lease = (
            self._lifecycle_producer_lease,
            None,
        )
        if lease is not None:
            lease.close()

    def __enter__(self) -> "SessionStoreV3":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _recoverable_work(artifacts: dict) -> list[str]:
    """Which artifacts a later run could still produce.

    Only names work that is genuinely resumable. `disabled` is not recoverable
    (nobody asked for it) and `failed` is not resumable without new input, so
    listing either would promise the user a retry that will not happen.
    """
    return sorted(name for name, entry in artifacts.items()
                  if entry.get("status") in ("pending", "in_progress", "deferred"))


# --------------------------------------------------------------------------
# Recovery.
# --------------------------------------------------------------------------

@dataclass
class SessionRecovery:
    session_id: str
    directory: str
    state: str
    torn_journal_bytes: int = 0
    torn_pcm_bytes: dict[str, int] = field(default_factory=dict)
    durable_samples: dict[str, int] = field(default_factory=dict)
    resume: list[str] = field(default_factory=list)
    error: str | None = None
    directory_identity: tuple[int, int] | None = field(
        default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id, "directory": self.directory,
            "state": self.state, "torn_journal_bytes": self.torn_journal_bytes,
            "torn_pcm_bytes": dict(self.torn_pcm_bytes),
            "durable_samples": dict(self.durable_samples),
            "resume": list(self.resume), "error": self.error,
        }


def scan_for_recovery(root: str | None = None, *,
                      codec: StorageCodec | None = None,
                      current_boot_id: str | None = None,
                      session_names: object | None = None,
                      ) -> list[SessionRecovery]:
    """Find every v3 session that did not reach a terminal state.

    Read-only. It reports what recovery WOULD do and never mutates a session
    directory, so it is safe to run on startup before anything is known about
    the machine's state — and so a bug here cannot damage a recording.
    """
    root = sessions_root(root)
    codec = codec or storage_codec.select_codec()
    boot = current_boot_id or storage_v3._boot_id()
    results: list[SessionRecovery] = []
    if not os.path.isdir(root):
        return results
    names = (
        sorted(os.listdir(root))
        if session_names is None
        else tuple(session_names)
    )
    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or os.path.basename(name) != name
            or name in {".", ".."}
        ):
            continue
        if session_lifecycle.is_tombstoned(name):
            continue
        directory = os.path.join(root, name)
        try:
            directory_metadata = os.lstat(directory)
        except OSError:
            continue
        if (
            not stat.S_ISDIR(directory_metadata.st_mode)
            or stat.S_ISLNK(directory_metadata.st_mode)
            or int(getattr(directory_metadata, "st_reparse_tag", 0) or 0) != 0
        ):
            continue
        entry = SessionRecovery(session_id=name, directory=directory,
                                state="unknown", directory_identity=(
                                    int(directory_metadata.st_dev),
                                    int(directory_metadata.st_ino),
                                ))
        try:
            record = storage_v3.read_session_record(directory, codec=codec)
            entry.state = record["lifecycle_state"]
        except Exception as exc:
            entry.error = f"unreadable_session_record:{exc}"
            results.append(entry)
            continue
        if entry.state in storage_v3.TERMINAL_STATES:
            continue
        _payloads, repair = storage_v3.read_log(
            os.path.join(directory, LIFECYCLE_LOG_NAME), codec)
        entry.torn_journal_bytes = repair.dropped_bytes
        for channel in storage_v3.CHANNELS:
            path = os.path.join(directory, f"{channel}{PCM_SUFFIX}")
            if not os.path.isfile(path):
                continue
            index = pcm_chunks.read_pcm_index(path, codec)
            entry.durable_samples[channel] = index.total_samples
            if index.torn_bytes:
                entry.torn_pcm_bytes[channel] = index.torn_bytes
        try:
            with JobJournal(directory, codec, writable=False) as journal:
                plan = session_stop.plan_recovery(journal.rebuild(),
                                                  current_boot_id=boot)
            entry.resume = [item.job_id for item in plan.resume]
        except Exception as exc:               # pragma: no cover - defensive
            entry.error = f"job_journal_unreadable:{exc}"
        results.append(entry)
    return results
