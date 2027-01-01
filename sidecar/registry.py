"""Persistent speaker registry — voiceprints of recurring colleagues (V20,
Meeting Plan V2 — see docs/research/2026-07-14/02-diarization.md §3).

Blind clustering rediscovers "who is here" every meeting from scratch; with a
handful of known colleagues, open-set IDENTIFICATION against enrolled voiceprints
turns most of the problem into verification (7 = 7 becomes "5 knowns matched + 2
unknowns minted"). This module owns the local store and the open-set matcher;
embeddings are always PASSED IN (never computed here), so it is fully numpy/json
and unit-testable without any ONNX model.

Storage: `~/Library/Application Support/Malbit/speakers/` (Application Support,
NOT the repo — voiceprints are personal biometric data that must never ride a
synced/shared repo). `registry.json` = metadata; `spk_NNNN.npz` = per-language
embedding banks. 100% local, zero network, deletable per speaker.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import threading
import zipfile

import numpy as np
from platform_paths import speaker_registry_path

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None

_PROV_PREFIX = "prov::"   # ADR-010 npz key namespace
BANK_MAX = 50          # keep the K most-recent diverse embeddings per language
DEDUPE_COS = 0.97      # skip a new bank row if it's ~identical to an existing one
DRIFT_ALPHA_CAP = 0.3  # cap the EMA fold-in weight (a session can't dominate)
QUARANTINE_COS = 0.9   # a drift update moving the centroid more than this = suspicious

ID_Z = 2.5         # open-set z-score gate
ID_MIN_SIM = 0.45  # raw cosine floor
_REGISTRY_THREAD_LOCK = threading.RLock()
REGISTRY_MAX_BYTES = 1024 * 1024
REGISTRY_MAX_SPEAKERS = 10_000
REGISTRY_MAX_TOP_LEVEL_ENTRIES = 32
NPZ_MAX_BYTES = 16 * 1024 * 1024
NPZ_MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
NPZ_MAX_ARRAYS = 32
NPZ_MAX_EMBEDDING_DIM = 4096
REGISTRY_MAX_DIRECTORY_ENTRIES = 20_000
REGISTRY_MAX_EXPANDED_BYTES = 128 * 1024 * 1024
REGISTRY_MAX_LOADED_ARRAYS = 4096
REGISTRY_MAX_EMBEDDING_ROWS = 100_000


class RegistryLoadError(ValueError):
    """Speaker metadata or banks exceed their trusted local-store bounds."""


def _read_registry_metadata(path: str) -> dict:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    descriptor: int | None = None
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode):
            raise RegistryLoadError("registry metadata is not a regular file")
        if before.st_size > REGISTRY_MAX_BYTES:
            raise RegistryLoadError("registry metadata exceeds the byte limit")
        descriptor = os.open(path, flags)
        info = os.fstat(descriptor)
        if (
            info.st_dev != before.st_dev
            or info.st_ino != before.st_ino
            or info.st_mode != before.st_mode
            or info.st_size != before.st_size
        ):
            raise RegistryLoadError("registry metadata changed before bounded read")
        with os.fdopen(descriptor, "rb") as source:
            descriptor = None
            payload = source.read(REGISTRY_MAX_BYTES + 1)
        if len(payload) > REGISTRY_MAX_BYTES:
            raise RegistryLoadError("registry metadata exceeds the byte limit")
        metadata = json.loads(payload)
    except RegistryLoadError:
        raise
    except (OSError, RecursionError, UnicodeError, ValueError) as error:
        raise RegistryLoadError(f"registry metadata cannot be read: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)

    return _validate_registry_metadata(metadata)


def _validate_registry_metadata(metadata: object) -> dict:
    if not isinstance(metadata, dict) or len(metadata) > REGISTRY_MAX_TOP_LEVEL_ENTRIES:
        raise RegistryLoadError("registry metadata root is invalid or too large")
    speakers = metadata.get("speakers")
    if not isinstance(speakers, list) or len(speakers) > REGISTRY_MAX_SPEAKERS:
        raise RegistryLoadError("registry speaker list is invalid or too large")
    seen: set[str] = set()
    for speaker in speakers:
        speaker_id = speaker.get("id") if isinstance(speaker, dict) else None
        if (
            not isinstance(speaker_id, str)
            or not speaker_id
            or len(speaker_id) > 128
            or os.path.basename(speaker_id) != speaker_id
            or speaker_id in {".", ".."}
            or speaker_id in seen
        ):
            raise RegistryLoadError("registry contains an invalid speaker id")
        seen.add(speaker_id)
    return metadata


def _speaker_npz_payload(
    banks: dict[str, np.ndarray], provenance: dict[str, list[str]]
) -> bytes:
    payload = dict(banks)
    for lang, tags in provenance.items():
        payload[_PROV_PREFIX + lang] = np.array(tags, dtype=np.str_)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for key, array in payload.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asanyarray(array), allow_pickle=False)
            archive.writestr(f"{key}.npy", member.getvalue())
    encoded = output.getvalue()
    if len(encoded) > NPZ_MAX_BYTES:
        raise RegistryLoadError("speaker bank exceeds the byte limit")
    _npz_member_shapes(encoded)
    return encoded


def _validate_registry_publish(
    metadata: dict,
    banks_by_speaker: dict[str, dict[str, np.ndarray]],
    provenance_by_speaker: dict[str, dict[str, list[str]]],
) -> None:
    checked = _validate_registry_metadata(metadata)
    metadata_bytes = json.dumps(
        checked, ensure_ascii=False, indent=2
    ).encode("utf-8")
    if len(metadata_bytes) > REGISTRY_MAX_BYTES:
        raise RegistryLoadError("registry metadata exceeds the byte limit")
    speaker_ids = {speaker["id"] for speaker in checked["speakers"]}
    bank_ids = set(banks_by_speaker)
    if bank_ids - speaker_ids:
        raise RegistryLoadError("speaker banks are absent from registry metadata")
    if speaker_ids - bank_ids:
        raise RegistryLoadError("registry metadata names a missing speaker bank")
    totals = {"bytes": 0, "arrays": 0, "rows": 0}
    for speaker_id in sorted(banks_by_speaker):
        banks = banks_by_speaker[speaker_id]
        provenance = provenance_by_speaker.get(speaker_id, {})
        for lang, tags in provenance.items():
            bank = banks.get(lang)
            if bank is None or len(bank) != len(tags):
                raise RegistryLoadError("voiceprint bank/provenance length mismatch")
        shapes = _npz_member_shapes(_speaker_npz_payload(banks, provenance))
        totals["bytes"] += sum(
            int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            for shape, dtype in shapes.values()
        )
        totals["arrays"] += len(shapes)
        totals["rows"] += sum(
            shape[0]
            for key, (shape, _) in shapes.items()
            if not key.startswith(_PROV_PREFIX)
        )
        if (
            totals["bytes"] > REGISTRY_MAX_EXPANDED_BYTES
            or totals["arrays"] > REGISTRY_MAX_LOADED_ARRAYS
            or totals["rows"] > REGISTRY_MAX_EMBEDDING_ROWS
        ):
            raise RegistryLoadError("speaker registry exceeds its aggregate limits")


def _npz_member_shapes(payload: bytes) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    shapes: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) > NPZ_MAX_ARRAYS:
            raise RegistryLoadError("speaker bank has too many arrays")
        if any(member.is_dir() for member in members):
            raise RegistryLoadError("speaker bank contains a directory member")
        if sum(member.file_size for member in members) > NPZ_MAX_UNCOMPRESSED_BYTES:
            raise RegistryLoadError("speaker bank expands beyond the byte limit")
        for member in members:
            if (
                not member.filename.endswith(".npy")
                or os.path.basename(member.filename) != member.filename
            ):
                raise RegistryLoadError("speaker bank contains an invalid member")
            key = member.filename[:-4]
            if not key or key in shapes:
                raise RegistryLoadError("speaker bank contains duplicate arrays")
            with archive.open(member) as source:
                version = np.lib.format.read_magic(source)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(source)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(source)
                else:
                    raise RegistryLoadError("speaker bank uses an unsupported array format")
                header_bytes = source.tell()
            dtype = np.dtype(dtype)
            if dtype.hasobject:
                raise RegistryLoadError("speaker bank contains an object array")
            if key.startswith(_PROV_PREFIX):
                if len(shape) != 1 or shape[0] > BANK_MAX:
                    raise RegistryLoadError("speaker provenance has invalid dimensions")
            elif (
                len(shape) != 2
                or shape[0] > BANK_MAX
                or shape[1] <= 0
                or shape[1] > NPZ_MAX_EMBEDDING_DIM
                or dtype.kind not in "fiu"
            ):
                raise RegistryLoadError("speaker embedding bank has invalid dimensions")
            value_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            if value_bytes > NPZ_MAX_UNCOMPRESSED_BYTES:
                raise RegistryLoadError("speaker array exceeds the expanded byte limit")
            if header_bytes + value_bytes != member.file_size:
                raise RegistryLoadError("speaker array payload size is invalid")
            shapes[key] = (tuple(int(value) for value in shape), dtype)
    return shapes


def _strict_npz_inventory(directory: str, speaker_ids: set[str]) -> None:
    """Reject unlisted crash-residue banks before privacy-sensitive reads."""
    expected = {f"{speaker_id}.npz" for speaker_id in speaker_ids}
    found: set[str] = set()
    try:
        with os.scandir(directory) as entries:
            for count, entry in enumerate(entries, start=1):
                if count > REGISTRY_MAX_DIRECTORY_ENTRIES:
                    raise RegistryLoadError(
                        "speaker registry directory exceeds its entry limit"
                    )
                if entry.name == "registry.json.tmp":
                    raise RegistryLoadError(
                        "speaker registry contains unpublished metadata"
                    )
                if not entry.name.endswith(".npz"):
                    continue
                if entry.name not in expected or not entry.is_file(follow_symlinks=False):
                    raise RegistryLoadError(
                        f"speaker registry contains unlisted bank {entry.name!r}"
                    )
                found.add(entry.name)
    except RegistryLoadError:
        raise
    except OSError as error:
        raise RegistryLoadError(
            f"speaker registry inventory cannot be read: {error}"
        ) from error
    missing = expected - found
    if missing:
        raise RegistryLoadError(
            f"speaker registry is missing bank {min(missing)!r}"
        )


def _read_speaker_npz(
    path: str, *, budget: dict[str, int] | None = None
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    descriptor: int | None = None
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode):
            raise RegistryLoadError("speaker bank is not a regular file")
        if before.st_size > NPZ_MAX_BYTES:
            raise RegistryLoadError("speaker bank exceeds the byte limit")
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags)
        opened = os.fstat(descriptor)
        if (
            opened.st_dev != before.st_dev
            or opened.st_ino != before.st_ino
            or opened.st_mode != before.st_mode
            or opened.st_size != before.st_size
        ):
            raise RegistryLoadError("speaker bank changed before bounded read")
        with os.fdopen(descriptor, "rb") as source:
            descriptor = None
            payload = source.read(NPZ_MAX_BYTES + 1)
        if len(payload) > NPZ_MAX_BYTES:
            raise RegistryLoadError("speaker bank exceeds the byte limit")
        expected = _npz_member_shapes(payload)
        expanded_bytes = sum(
            int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            for shape, dtype in expected.values()
        )
        embedding_rows = sum(
            shape[0]
            for key, (shape, _) in expected.items()
            if not key.startswith(_PROV_PREFIX)
        )
        if budget is not None:
            next_bytes = budget["bytes"] + expanded_bytes
            next_arrays = budget["arrays"] + len(expected)
            next_rows = budget["rows"] + embedding_rows
            if (
                next_bytes > REGISTRY_MAX_EXPANDED_BYTES
                or next_arrays > REGISTRY_MAX_LOADED_ARRAYS
                or next_rows > REGISTRY_MAX_EMBEDDING_ROWS
            ):
                raise RegistryLoadError("speaker registry exceeds its aggregate limits")

        banks: dict[str, np.ndarray] = {}
        provenance: dict[str, list[str]] = {}
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if set(data.files) != set(expected):
                raise RegistryLoadError("speaker bank inventory changed during load")
            for key in data.files:
                array = data[key]
                expected_shape, expected_dtype = expected[key]
                if array.shape != expected_shape or array.dtype != expected_dtype:
                    raise RegistryLoadError("speaker array differs from its bounded header")
                if key.startswith(_PROV_PREFIX):
                    provenance[key[len(_PROV_PREFIX):]] = [str(value) for value in array]
                    continue
                banks[key] = array
        if budget is not None:
            budget.update(bytes=next_bytes, arrays=next_arrays, rows=next_rows)
        return banks, provenance
    except RegistryLoadError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise RegistryLoadError(f"speaker bank cannot be read: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


@contextlib.contextmanager
def registry_transaction(directory: str):
    """Serialize registry load/modify/save across threads and processes."""
    canonical = os.path.realpath(directory)
    os.makedirs(canonical, mode=0o700, exist_ok=True)
    lock_path = os.path.join(canonical, ".registry.lock")
    with _REGISTRY_THREAD_LOCK:
        descriptor = os.open(
            lock_path,
            os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        try:
            if _fcntl is not None:
                _fcntl.flock(descriptor, _fcntl.LOCK_EX)
            elif _msvcrt is not None:
                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                    os.fsync(descriptor)
                os.lseek(descriptor, 0, os.SEEK_SET)
                _msvcrt.locking(descriptor, _msvcrt.LK_LOCK, 1)
            else:
                raise OSError("speaker registry has no process-lock backend")
            yield
        finally:
            try:
                if _fcntl is not None:
                    _fcntl.flock(descriptor, _fcntl.LOCK_UN)
                elif _msvcrt is not None:
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    _msvcrt.locking(descriptor, _msvcrt.LK_UNLCK, 1)
            finally:
                os.close(descriptor)


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_l2(a), _l2(b)))


class SpeakerRegistry:
    def __init__(self, directory: str | None = None, embedding_model: str = ""):
        self.dir = directory or speaker_registry_path()
        self.embedding_model = embedding_model
        self.meta = {"version": 1, "embedding_model": embedding_model, "speakers": []}
        self._banks: dict[str, dict[str, np.ndarray]] = {}  # spk_id -> {lang: [K,D]}
        # ADR-010: spk_id -> {lang: [K]} source session id per bank row, kept
        # in lockstep with _banks by _append_bank. Persisted inside the same
        # .npz under a "prov::<lang>" key, so a bank and its provenance can
        # never be separated by a partial write.
        self._prov: dict[str, dict[str, list[str]]] = {}

    # --- persistence ---

    def load(self, *, strict: bool = False) -> "SpeakerRegistry":
        """Load persisted banks; strict mode is for privacy-sensitive purge."""
        path = os.path.join(self.dir, "registry.json")
        try:
            metadata_info = os.lstat(path)
        except FileNotFoundError:
            if strict and os.path.isdir(self.dir):
                _strict_npz_inventory(self.dir, set())
            return self
        except OSError:
            if strict:
                raise
            return self
        if not stat.S_ISREG(metadata_info.st_mode):
            if strict:
                raise RegistryLoadError("registry metadata is not a regular file")
            return self
        try:
            self.meta = _read_registry_metadata(path)
            if not self.embedding_model:
                loaded_model = self.meta.get("embedding_model")
                if isinstance(loaded_model, str):
                    self.embedding_model = loaded_model
        except Exception:
            self.meta = {"version": 1, "embedding_model": self.embedding_model, "speakers": []}
            if strict:
                raise
            return self
        speaker_ids = {speaker["id"] for speaker in self.meta.get("speakers", [])}
        if strict:
            _strict_npz_inventory(self.dir, speaker_ids)
        budget = {"bytes": 0, "arrays": 0, "rows": 0}
        for spk in self.meta.get("speakers", []):
            npz = os.path.join(self.dir, f"{spk['id']}.npz")
            if os.path.isfile(npz):
                try:
                    banks, provenance = _read_speaker_npz(npz, budget=budget)
                    self._banks[spk["id"]] = banks
                    self._prov[spk["id"]] = provenance
                except Exception:
                    if strict:
                        raise
                    self._banks[spk["id"]] = {}
                    self._prov[spk["id"]] = {}
            elif strict:
                raise RegistryLoadError(
                    f"speaker registry is missing bank {spk['id']!r}"
                )
        return self

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        self.meta["embedding_model"] = self.embedding_model
        _validate_registry_publish(self.meta, self._banks, self._prov)
        for spk_id, banks in self._banks.items():
            self._save_speaker_atomic(spk_id, banks)
        self._save_metadata_atomic()

    def _save_speaker_atomic(self, spk_id: str, banks: dict) -> None:
        payload = dict(banks)
        for lang, tags in self._prov.get(spk_id, {}).items():
            # Unicode dtype, never object: an object array needs pickle to
            # reload, np.load refuses that by default, and the resulting
            # exception was silently emptying every bank on load.
            payload[_PROV_PREFIX + lang] = np.array(tags, dtype=np.str_)
        target = os.path.join(self.dir, f"{spk_id}.npz")
        temporary = target + ".tmp.npz"
        try:
            np.savez(temporary, **payload)
            os.replace(temporary, target)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def _save_metadata_atomic(self) -> None:
        tmp = os.path.join(self.dir, "registry.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(self.dir, "registry.json"))

    def save_speakers(self, speaker_ids) -> None:
        """Atomically publish only explicitly changed banks plus metadata."""
        os.makedirs(self.dir, exist_ok=True)
        self.meta["embedding_model"] = self.embedding_model
        _validate_registry_publish(self.meta, self._banks, self._prov)
        for spk_id in sorted(set(speaker_ids)):
            banks = self._banks.get(spk_id)
            target = os.path.join(self.dir, f"{spk_id}.npz")
            if banks is None:
                try:
                    os.unlink(target)
                except FileNotFoundError:
                    pass
            else:
                self._save_speaker_atomic(spk_id, banks)
        self._save_metadata_atomic()

    # --- lookup helpers ---

    def _speaker(self, spk_id: str) -> dict | None:
        for s in self.meta["speakers"]:
            if s["id"] == spk_id:
                return s
        return None

    def _centroids(self, spk_id: str) -> dict[str, np.ndarray]:
        """{lang: L2-normed centroid} for a speaker, from its per-language bank."""
        out = {}
        for lang, bank in self._banks.get(spk_id, {}).items():
            if bank is not None and len(bank):
                out[lang] = _l2(bank.mean(axis=0))
        return out

    def _raw_score(self, query: np.ndarray, spk_id: str, lang: str | None) -> float:
        cents = self._centroids(spk_id)
        if not cents:
            return -1.0
        if lang and lang in cents:
            return _cos(query, cents[lang])
        return max(_cos(query, c) for c in cents.values())

    # --- matching (open-set, adaptive s-norm) ---

    def match(self, query: np.ndarray, lang: str | None = None,
              cohort_extra: list[np.ndarray] | None = None) -> dict:
        """Open-set match of a query centroid (a session-cluster centroid, or a
        confident live utterance embedding) against enrolled speakers.

        Returns {"id": spk_id|None, "z": float, "raw": float, "name": str|None}.
        Accepts an identity iff z >= MALBIT_SPK_ID_Z AND raw >= MALBIT_SPK_ID_MIN_SIM.
        `cohort_extra` = other session-cluster centroids, folded into the s-norm
        cohort so the z-score reflects THIS room/mic (adaptive s-norm)."""
        speakers = [s["id"] for s in self.meta["speakers"]]
        if not speakers:
            return {"id": None, "z": 0.0, "raw": 0.0, "name": None}
        scores = {sid: self._raw_score(query, sid, lang) for sid in speakers}
        best_id = max(scores, key=lambda k: scores[k])
        best_raw = scores[best_id]

        cohort = [s for sid, s in scores.items() if sid != best_id and s > -1.0]
        if cohort_extra:
            cohort += [_cos(query, c) for c in cohort_extra]
        if cohort:
            mu = float(np.mean(cohort))
            sigma = float(np.std(cohort))
            z = (best_raw - mu) / max(sigma, 1e-3)
        else:
            # Only one enrolled speaker and no session cohort: can't z-normalize,
            # so fall back to the raw floor alone (z reported as inf).
            z = float("inf")

        accepted = z >= ID_Z and best_raw >= ID_MIN_SIM
        spk = self._speaker(best_id)
        return {
            "id": best_id if accepted else None,
            "z": z,
            "raw": best_raw,
            "name": (spk.get("display_name") if (accepted and spk) else None),
        }

    # --- enrollment + drift ---

    @staticmethod
    def _append_bank(bank: np.ndarray | None, embeddings: np.ndarray,
                     provenance: list[str] | None = None,
                     session_id: str = "") -> tuple[np.ndarray, list[str]]:
        """Append L2-normed rows, skipping near-duplicates, keeping the newest
        BANK_MAX. `embeddings` is [N, D].

        ADR-010: returns the bank AND a parallel list naming the session each
        surviving row came from. The two must move in LOCKSTEP through both
        filters below -- the dedupe skip and the BANK_MAX truncation -- because
        a provenance array that drifts out of alignment with its bank would
        make `forget_session` delete the wrong person's voice. That is the
        specific hazard the ADR's own required_inputs called out, and it is why
        provenance is appended and sliced in exactly the same places, never
        recomputed afterwards.

        An untagged row (`""`) is a row written before this existed. It is
        never matched by `forget_session`: without provenance we cannot know
        which meeting contributed it, and guessing would delete biometric data
        on a hunch.
        """
        rows = [_l2(e) for e in np.atleast_2d(embeddings)]
        existing = [] if bank is None or not len(bank) else [r for r in bank]
        tags = list(provenance or [])
        # An older npz carries a bank with no provenance; pad rather than
        # discard, so pre-ADR-010 rows stay usable and stay honestly untagged.
        if len(tags) < len(existing):
            tags = [""] * (len(existing) - len(tags)) + tags
        for r in rows:
            if any(_cos(r, e) >= DEDUPE_COS for e in existing):
                continue
            existing.append(r)
            tags.append(session_id)
        keep = slice(max(0, len(existing) - BANK_MAX), None)
        arr = (np.stack(existing[keep]).astype(np.float32)
               if existing else np.zeros((0,), np.float32))
        return arr, tags[keep]

    def _next_id(self) -> str:
        n = 1
        existing = {s["id"] for s in self.meta["speakers"]}
        while f"spk_{n:04d}" in existing:
            n += 1
        return f"spk_{n:04d}"

    def enroll(self, embeddings: np.ndarray, lang: str = "unknown",
               display_name: str | None = None, sec: float = 0.0,
               created: str | None = None, session_id: str = "") -> str:
        """Create a new registry speaker from a bank of embeddings. Returns the
        new spk id. `display_name` is only ever set by a human (never auto)."""
        spk_id = self._next_id()
        bank, tags = self._append_bank(None, embeddings, None, session_id)
        self._banks[spk_id] = {lang: bank}
        self._prov[spk_id] = {lang: tags}
        self.meta["speakers"].append({
            "id": spk_id,
            "display_name": display_name,
            "created": created or "",
            "last_seen": created or "",
            "meetings": 1,
            "total_sec": float(sec),
            "threshold_offset": 0.0,
        })
        return spk_id

    def add_to_speaker(self, spk_id: str, embeddings: np.ndarray, lang: str = "unknown",
                       sec: float = 0.0, session_id: str = "") -> dict:
        """Drift update: fold new embeddings into an existing speaker's bank
        with a quarantine guard. Returns {"quarantined": bool, "moved_cos": float}.
        A quarantined update is REJECTED (bank unchanged) and the caller should
        flag the speaker for re-confirmation (voice/mic changed, or a bad merge)."""
        spk = self._speaker(spk_id)
        if spk is None:
            raise KeyError(spk_id)
        old_cents = self._centroids(spk_id)
        banks = self._banks.setdefault(spk_id, {})
        provs = self._prov.setdefault(spk_id, {})
        proposed, proposed_tags = self._append_bank(
            banks.get(lang), embeddings, provs.get(lang), session_id)
        # Quarantine: how far did this language's centroid move?
        moved_cos = 1.0
        if lang in old_cents and len(proposed):
            new_cent = _l2(proposed.mean(axis=0))
            moved_cos = _cos(old_cents[lang], new_cent)
            if moved_cos < QUARANTINE_COS:
                return {"quarantined": True, "moved_cos": moved_cos}
        banks[lang] = proposed
        provs[lang] = proposed_tags
        spk["meetings"] = int(spk.get("meetings", 0)) + 1
        spk["total_sec"] = float(spk.get("total_sec", 0.0)) + float(sec)
        return {"quarantined": False, "moved_cos": moved_cos}

    def rename(self, spk_id: str, name: str):
        spk = self._speaker(spk_id)
        if spk is None:
            raise KeyError(spk_id)
        spk["display_name"] = name

    def delete(self, spk_id: str):
        self.meta["speakers"] = [s for s in self.meta["speakers"] if s["id"] != spk_id]
        self._banks.pop(spk_id, None)
        self._prov.pop(spk_id, None)
        npz = os.path.join(self.dir, f"{spk_id}.npz")
        if os.path.isfile(npz):
            try:
                os.remove(npz)
            except Exception:
                pass

    def list_speakers(self) -> list[dict]:
        return list(self.meta["speakers"])

    # --- ADR-010: unwind one meeting's contribution --------------------------

    def forget_session(self, session_id: str) -> dict:
        """Remove every bank row this session contributed. Returns a report.

        Approved 2026-08-06 (ADR-010, choice 1). `session_purge` deletes a
        meeting's audio and transcript, but the voiceprints that meeting's
        audio taught survived it -- so a purged meeting kept contributing to a
        colleague's biometric bank with no way to unwind just that
        contribution. This is that way.

        The centroid needs no explicit recompute: `_centroids` derives it from
        the bank on every call, so dropping rows is the recompute.

        Two honest limits, both named in the ADR and neither fixable here:

          * an untagged row (written before provenance existed) is never
            removed -- we cannot know which meeting produced it, and deleting
            biometric data on a guess is worse than keeping it;
          * a later session's near-duplicate that DEDUPE_COS silently rejected
            BECAUSE it matched this session's row was never stored anywhere.
            Removing this row cannot resurrect it. The bank ends up slightly
            sparser than if the purged meeting had never happened -- a real
            limit of the design, not a defect in it.

        A speaker left with zero rows in EVERY language is deleted outright,
        including its registry.json entry: leaving a named husk behind would
        keep a real person's display name in a biometric store that no longer
        has any biometric data justifying it.
        """
        removed_rows = 0
        touched: list[str] = []
        emptied: list[str] = []
        for spk_id in list(self._banks):
            banks = self._banks.get(spk_id, {})
            provs = self._prov.get(spk_id, {})
            changed = False
            for lang in list(banks):
                tags = provs.get(lang) or []
                bank = banks[lang]
                if bank is None or not len(bank) or not tags:
                    continue
                keep = [i for i, tag in enumerate(tags) if tag != session_id]
                if len(keep) == len(tags):
                    continue
                removed_rows += len(tags) - len(keep)
                changed = True
                if keep:
                    banks[lang] = np.stack([bank[i] for i in keep]).astype(np.float32)
                    provs[lang] = [tags[i] for i in keep]
                else:
                    banks.pop(lang, None)
                    provs.pop(lang, None)
            if changed:
                touched.append(spk_id)
                if not any(b is not None and len(b) for b in banks.values()):
                    emptied.append(spk_id)
        for spk_id in emptied:
            self.meta["speakers"] = [
                speaker for speaker in self.meta["speakers"]
                if speaker["id"] != spk_id
            ]
            self._banks.pop(spk_id, None)
            self._prov.pop(spk_id, None)
        return {"rows_removed": removed_rows, "speakers_touched": touched,
                "speakers_deleted": emptied}
