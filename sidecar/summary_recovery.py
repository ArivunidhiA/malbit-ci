"""Read saved summaries and refuse retired candidate recovery requests."""
import hashlib
import json
import os
from pathlib import Path
import stat

SCHEMA = "malbit.summary-recovery.v1"
MARKER = "_malbit_summary_publication"
MAX_BYTES = 16 * 1024**2


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def recovery_supported():
    """Capability refusal only; never treats unread recovery metadata as absent."""
    return (os.name == "posix" and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW")
            and os.open in getattr(os, "supports_dir_fd", ())
            and os.stat in getattr(os, "supports_dir_fd", ()))


def read_member(directory, name, maximum=MAX_BYTES):
    if not recovery_supported():
        raise ValueError("summary recovery is unavailable on this platform")
    root = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fd = None
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
        stamp = os.fstat(fd)
        if not stat.S_ISREG(stamp.st_mode) or stamp.st_nlink != 1 or not 0 < stamp.st_size <= maximum:
            raise ValueError("summary member is not bounded regular content")
        raw = bytearray()
        while len(raw) <= maximum:
            block = os.read(fd, min(65536, maximum + 1 - len(raw)))
            if not block:
                break
            raw.extend(block)
        named = os.stat(name, dir_fd=root, follow_symlinks=False)
        identity = lambda row: (row.st_dev,row.st_ino,row.st_size,row.st_mtime_ns,row.st_ctime_ns)
        if len(raw) != stamp.st_size or identity(stamp) != identity(os.fstat(fd)) or identity(stamp) != identity(named):
            raise ValueError("summary member changed")
        current = os.stat(directory, follow_symlinks=False)
        if (current.st_dev,current.st_ino) != (os.fstat(root).st_dev,os.fstat(root).st_ino):
            raise ValueError("summary directory changed")
        return bytes(raw)
    finally:
        if fd is not None:
            os.close(fd)
        os.close(root)


def transcript_snapshot(directory):
    import summarize
    directory = Path(directory)
    selected = Path(summarize.preferred_transcript_path(str(directory)))
    if selected.parent.resolve() != directory.resolve() or selected.name not in {"transcript.txt", "transcript_archive.txt"}:
        raise ValueError("summary transcript selection unavailable")
    raw = read_member(directory, selected.name)
    text = raw.decode("utf-8")
    if not text.strip():
        raise ValueError("summary transcript unavailable")
    return selected.name, hashlib.sha256(raw).hexdigest(), text


def recovery_receipt(directory, state, request_id, *, retry=False):
    raise ValueError("summary recovery for retired capture backends is unavailable")


def assert_owner(directory, state, receipt):
    raise ValueError("summary recovery for retired capture backends is unavailable")


def publication(receipt, text, structured):
    payload = (text.rstrip() + "\n").encode()
    # Always replace JSON, including TXT-only fallback. Never inherit old JSON.
    structured_json = canonical(structured).decode("utf-8")
    return payload, dict(structured_json=structured_json, **{MARKER:dict(owner=receipt,
        text_sha256=hashlib.sha256(payload).hexdigest(),
        structured_sha256=hashlib.sha256(structured_json.encode("utf-8")).hexdigest())})


def read_pair(directory, state):
    receipt = state.get("summary_recovery")
    if receipt is None:  # Ordinary valid summaries retain their existing shape.
        text = read_member(directory,"summary.txt").decode("utf-8")
        try:
            structured = json.loads(read_member(directory,"summary.json"))
        except (OSError, ValueError):
            structured = None
        return text, structured
    assert_owner(directory,state,receipt)
    raw = read_member(directory,"summary.txt")
    paired = json.loads(read_member(directory,"summary.json"))
    marker = paired.get(MARKER) if type(paired) is dict else None
    structured_json = paired.get("structured_json") if type(paired) is dict else None
    if type(structured_json) is not str:
        raise ValueError("summary structured bytes unavailable")
    if (type(marker) is not dict or marker.get("owner") != receipt
            or marker.get("text_sha256") != hashlib.sha256(raw).hexdigest()
            or marker.get("structured_sha256") != hashlib.sha256(structured_json.encode("utf-8")).hexdigest()):
        raise ValueError("summary publication pair unavailable")
    return raw.decode("utf-8"), json.loads(structured_json)


def attempt_identity(directory, state):
    stamp = os.stat(directory, follow_symlinks=False)
    return dict(session_id=state.get("session_id"), recorder_incarnation=state.get("recorder_incarnation"),
        directory_identity=[stamp.st_dev,stamp.st_ino], receipt=state.get("summary_recovery"))
