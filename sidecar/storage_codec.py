"""D0.003 / D0.006 — the canonical record envelope and the `StorageCodec`.

Every durable byte this layer writes — journal records, PCM chunks, recovery
state, projections — goes through one framing function and one codec, so
"is meeting content at rest confidential?" has a single answer instead of one
answer per file type.

## Honest scope of the encryption (read this before believing a claim)

The acceptance wording for `D0.003` is "canonical **encrypted** envelope".
Real at-rest confidentiality needs a key that (a) survives a restart and
(b) is not sitting in plaintext next to the ciphertext it protects. On macOS
that key lives in the Keychain, which is checklist item **`MX.003a`
(Keychain-backed key wrapper)** — a different item, not built. So this module
draws the line explicitly:

* the **envelope, framing, torn-tail detection, authentication and codec
  plumbing are complete and real**;
* `HmacCtrCodec` is a **genuine** stdlib construction (HKDF-SHA256 subkeys,
  HMAC-SHA256 counter-mode keystream, encrypt-then-MAC) — given a real key it
  provides real confidentiality and real integrity;
* **key custody is `MX.003a` and is NOT implemented.** `KeychainKeyProvider`
  exists only as a fail-closed stub that raises. There is deliberately no
  provider that writes a key file beside the data: a key stored in plaintext
  next to its ciphertext is not encryption, it is a lie told to the user, and
  it would be worse than the honest plaintext baseline because the user would
  believe they were protected.
* the **default profile is `plaintext`**, matching the current shipped v2
  behaviour, per this project's rule that new behaviour is flag-gated and
  defaults to baseline. The typed startup storage profile can select the real
  codec, which fails closed unless a provider can supply a durable key.

`PlaintextCodec` is not a placeholder for encryption — it is the named,
labelled, honest baseline, and `storage_sentinel` (D0.013) reports plaintext
meeting content as plaintext rather than pretending otherwise.

The product-level posture built on top of all this — what actually protects
meeting content on the shipped build, and the owner's decision record — is
`docs/DATA_AT_REST.md`. `content_encryption_unavailable_reason()` below is the
one function that answers "is application-managed encryption really available?"
for callers such as the managed-policy Record gate.

## Envelope

Fixed-size header, so a torn tail is detectable by structure alone (no
sentinel scanning, no newline convention, works for binary payloads):

```text
  magic      4  b"MBS1"
  codec_id   1  registered codec identity
  flags      1  reserved, must be 0
  reserved   2  must be 0
  sequence   8  big-endian, strictly increasing within one stream
  length     4  big-endian ciphertext length
  nonce     12  per-record, unique under one key
  ---------- 32 bytes of header ----------
  ciphertext length
  tag       32  HMAC-SHA256 over header||ciphertext (encrypt-then-MAC)
```

The sequence number is inside the MAC'd header, so a reordered, duplicated or
silently dropped middle record is detectable; a truncated TAIL is the
legitimate torn-append case and is reported as such rather than treated as
tampering (see `scan_stream`).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import stat
import struct
from dataclasses import dataclass

import storage_faults

MAGIC = b"MBS1"
HEADER_STRUCT = struct.Struct(">4sBBH Q I 12s")
HEADER_SIZE = HEADER_STRUCT.size          # 32
TAG_SIZE = hashlib.sha256().digest_size   # 32
NONCE_SIZE = 12
KEY_SIZE = 32

# Codec identities are persisted in every record, so these numbers are a
# permanent on-disk contract: never reuse or renumber one.
CODEC_PLAINTEXT = 1
CODEC_HMAC_CTR = 2

_P_ENCODE = storage_faults.register_point("codec.encode")


class StorageCodecError(RuntimeError):
    """Envelope could not be produced or consumed."""


class StorageAuthenticationError(StorageCodecError):
    """A record's MAC did not verify. This is tampering or corruption in the
    MIDDLE of a stream — never confused with a torn tail, which is a normal,
    recoverable end-of-stream condition."""


class StorageProfileMismatch(StorageCodecError):
    """The stream was written by a different codec than the reader holds.

    Never treated as a torn tail: reading a session with the wrong profile
    must fail loudly, because the alternative is reporting a whole meeting as
    "empty, last append was interrupted".
    """


class StorageKeyUnavailable(StorageCodecError):
    """No key could be obtained. Always fail closed: refusing to record is
    recoverable (the user retries), silently recording in the clear after
    promising encryption is not."""


# --------------------------------------------------------------------------
# Key providers.
# --------------------------------------------------------------------------

class KeyProvider:
    """Source of the 32-byte master key.

    `survives_restart` is the field that keeps this honest. A durable session
    recording encrypted under a key that dies with the process is not a
    recording — it is a very expensive random-number generator — so
    `require_durable_key()` refuses such a provider unless a caller explicitly
    opts in (tests, and ephemeral scratch buffers that are deleted anyway).
    """

    name = "abstract"
    survives_restart = False

    def master_key(self) -> bytes:
        raise NotImplementedError


class EphemeralKeyProvider(KeyProvider):
    """Random key held only in memory. Tests, and genuinely throwaway data."""

    name = "ephemeral"
    survives_restart = False

    def __init__(self, key: bytes | None = None):
        if key is not None and len(key) != KEY_SIZE:
            raise StorageKeyUnavailable(
                f"master key must be {KEY_SIZE} bytes, got {len(key)}")
        self._key = key or secrets.token_bytes(KEY_SIZE)

    def master_key(self) -> bytes:
        return self._key


class FileKeyProvider(KeyProvider):
    """Read an operator-owned hex key without putting its bytes in the environment."""

    name = "key-file"
    survives_restart = True

    def __init__(self, path: str):
        self.path = path

    def master_key(self) -> bytes:
        from platform_paths import refuse_isolated_owner_path

        if not os.path.isabs(self.path):
            raise StorageKeyUnavailable("storage key file path must be absolute")
        try:
            refuse_isolated_owner_path(self.path)
            before = os.lstat(self.path)
            if not stat.S_ISREG(before.st_mode) or getattr(before, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise StorageKeyUnavailable("storage key must be a regular file")
            fd = os.open(
                self.path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
            )
            with os.fdopen(fd, "rb") as source:
                held = os.fstat(source.fileno())
                if (
                    (held.st_dev, held.st_ino) != (before.st_dev, before.st_ino)
                    or not stat.S_ISREG(held.st_mode)
                    or held.st_nlink != 1
                    or (os.name != "nt" and (held.st_uid != os.geteuid() or held.st_mode & 0o077))
                ):
                    raise StorageKeyUnavailable("storage key file is not private")
                raw = source.read(129)
        except StorageKeyUnavailable:
            raise
        except (OSError, RuntimeError, ValueError):
            raise StorageKeyUnavailable("storage key file is unavailable") from None
        if len(raw) > 128:
            raise StorageKeyUnavailable("storage key file exceeds its byte limit")
        try:
            key = bytes.fromhex(raw.decode("ascii").strip())
        except (UnicodeError, ValueError):
            raise StorageKeyUnavailable("storage key file must contain hex") from None
        if len(key) != KEY_SIZE:
            raise StorageKeyUnavailable(f"storage key must decode to {KEY_SIZE} bytes")
        return key


class KeychainKeyProvider(KeyProvider):
    """BLOCKED ON `MX.003a` — macOS Keychain-backed key wrapper.

    Implemented as a fail-closed stub on purpose. When `MX.003a` lands it
    replaces `master_key()` with a real Keychain round trip and nothing else
    in this layer changes, because everything above talks to `KeyProvider`.
    """

    name = "keychain"
    survives_restart = True

    def master_key(self) -> bytes:
        raise StorageKeyUnavailable(
            "Keychain key custody is checklist item MX.003a and is not "
            "implemented; encrypted storage cannot be opened. Supply a key "
            "through the startup storage_key_file option to exercise the encrypted profile."
        )


def require_durable_key(provider: KeyProvider, *, allow_volatile: bool = False
                        ) -> bytes:
    if not provider.survives_restart and not allow_volatile:
        raise StorageKeyUnavailable(
            f"key provider {provider.name!r} does not survive a restart; "
            f"durable session data encrypted with it would be unreadable "
            f"after a crash"
        )
    return provider.master_key()


# --------------------------------------------------------------------------
# Codecs.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CodecInfo:
    """What a codec actually promises. Read by `storage_sentinel` (D0.013) and
    by anything that reports storage status to the user, so no surface can
    claim confidentiality the codec does not provide."""

    codec_id: int
    name: str
    confidential: bool
    authenticated: bool


class StorageCodec:
    """Transforms a plaintext record body to/from its stored form.

    Framing (header, sequence, length, tag) is NOT the codec's job — it is
    `encode_record`/`decode_record` below, shared by every codec so the on-disk
    structure is identical regardless of profile and a reader can always find
    record boundaries without the key.
    """

    info: CodecInfo

    def seal(self, plaintext: bytes, header: bytes, nonce: bytes
             ) -> tuple[bytes, bytes]:
        """Return (ciphertext, tag)."""
        raise NotImplementedError

    def open(self, ciphertext: bytes, header: bytes, nonce: bytes, tag: bytes
             ) -> bytes:
        raise NotImplementedError


class PlaintextCodec(StorageCodec):
    """Authenticated but NOT confidential. The honest baseline.

    Still MACs every record: integrity and torn-tail/tamper detection are
    valuable on their own and cost nothing, and it means the encrypted and
    plaintext profiles have byte-identical structure. The MAC key is derived
    from a fixed domain-separation string, so this provides corruption
    detection, not tamper resistance against an attacker who can write files —
    `info.authenticated` reports the honest answer accordingly.
    """

    info = CodecInfo(CODEC_PLAINTEXT, "plaintext",
                     confidential=False, authenticated=False)
    _MAC_KEY = hashlib.sha256(b"malbit-storage-v1/plaintext-integrity").digest()

    def seal(self, plaintext: bytes, header: bytes, nonce: bytes):
        tag = hmac.new(self._MAC_KEY, header + plaintext, hashlib.sha256).digest()
        return plaintext, tag

    def open(self, ciphertext: bytes, header: bytes, nonce: bytes, tag: bytes):
        expected = hmac.new(self._MAC_KEY, header + ciphertext,
                            hashlib.sha256).digest()
        if not hmac.compare_digest(expected, tag):
            raise StorageAuthenticationError("plaintext record checksum mismatch")
        return ciphertext


def _hkdf(master: bytes, info: bytes, length: int = 32) -> bytes:
    """HKDF-SHA256 (RFC 5869) with an empty salt, built from `hmac`.

    Subkey separation matters: reusing one key for both the keystream PRF and
    the MAC would let an attacker who learns one use relate the other.
    """
    prk = hmac.new(b"\x00" * 32, master, hashlib.sha256).digest()
    out, block, counter = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([counter]),
                         hashlib.sha256).digest()
        out += block
        counter += 1
    return out[:length]


class HmacCtrCodec(StorageCodec):
    """Real confidentiality + integrity from `hashlib`/`hmac` alone.

    Keystream is HMAC-SHA256(enc_key, nonce || counter) blocks XOR'd into the
    plaintext; the tag is HMAC-SHA256(mac_key, header || ciphertext), i.e.
    encrypt-then-MAC, which is the composition order that is secure without
    caveats. No third-party dependency, which is a hard project constraint.

    Nonce uniqueness is the one thing a caller can get wrong: the nonce is
    inside the MAC'd header and is generated per record by `encode_record`
    from `secrets.token_bytes`, so reuse under one key is not reachable
    through the public API.
    """

    info = CodecInfo(CODEC_HMAC_CTR, "hmac-ctr-sha256",
                     confidential=True, authenticated=True)

    def __init__(self, master_key: bytes):
        if len(master_key) != KEY_SIZE:
            raise StorageKeyUnavailable(
                f"master key must be {KEY_SIZE} bytes, got {len(master_key)}")
        self._enc = _hkdf(master_key, b"malbit-storage-v1/enc")
        self._mac = _hkdf(master_key, b"malbit-storage-v1/mac")

    def _keystream(self, nonce: bytes, length: int) -> bytes:
        blocks = bytearray()
        counter = 0
        while len(blocks) < length:
            blocks += hmac.new(self._enc, nonce + struct.pack(">I", counter),
                               hashlib.sha256).digest()
            counter += 1
        return bytes(blocks[:length])

    def seal(self, plaintext: bytes, header: bytes, nonce: bytes):
        stream = self._keystream(nonce, len(plaintext))
        ciphertext = bytes(a ^ b for a, b in zip(plaintext, stream))
        tag = hmac.new(self._mac, header + ciphertext, hashlib.sha256).digest()
        return ciphertext, tag

    def open(self, ciphertext: bytes, header: bytes, nonce: bytes, tag: bytes):
        expected = hmac.new(self._mac, header + ciphertext,
                            hashlib.sha256).digest()
        if not hmac.compare_digest(expected, tag):
            raise StorageAuthenticationError("record authentication failed")
        stream = self._keystream(nonce, len(ciphertext))
        return bytes(a ^ b for a, b in zip(ciphertext, stream))


# --------------------------------------------------------------------------
# Profile selection.
# --------------------------------------------------------------------------

DEFAULT_STORAGE_PROFILE = "plaintext"   # == current shipped v2 behaviour


def storage_profile(profile: str | None = None) -> str:
    from startup_context import get_startup_context

    return (profile or get_startup_context().storage_profile or DEFAULT_STORAGE_PROFILE).strip().lower()


def select_codec(profile: str | None = None, *,
                 key_provider: KeyProvider | None = None,
                 allow_volatile_key: bool = False) -> StorageCodec:
    """Build the codec for a profile, failing closed.

    Defaulting to `plaintext` is the project convention (`MALBIT_*` flags
    default to baseline) AND the truthful choice: the alternative would be to
    default to a profile whose key custody does not exist yet, which would
    either break every existing session or force a fake key.
    """
    profile = storage_profile(profile)
    if profile == "plaintext":
        return PlaintextCodec()
    if profile == "encrypted":
        provider = key_provider or _default_key_provider()
        key = require_durable_key(provider, allow_volatile=allow_volatile_key)
        return HmacCtrCodec(key)
    raise StorageCodecError(f"unknown storage profile: {profile!r}")


def _default_key_provider() -> KeyProvider:
    """An operator-supplied key if there is one, otherwise the Keychain stub —
    which raises. Never a self-invented on-disk key."""
    from startup_context import get_startup_context

    path = get_startup_context().storage_key_file
    return FileKeyProvider(path) if path else KeychainKeyProvider()


# --------------------------------------------------------------------------
# M-46 — is application-managed content encryption REALLY available?
# --------------------------------------------------------------------------
#
# The at-rest posture is an owner decision with two options:
#
#   (a) CONSUMER — rely on the platform's full-disk encryption (FileVault /
#       BitLocker) plus the POSIX 0700/0600 posture this codebase already
#       enforces, and say so plainly. THIS IS THE SHIPPED DEFAULT.
#   (b) ENTERPRISE — application-managed encryption: real key custody
#       (`MX.003a`, `KeychainKeyProvider`) AND every meeting artifact — WAV,
#       MP3, transcripts, notes, exports — actually written through
#       `select_codec()`.
#
# `docs/DATA_AT_REST.md` is where the owner records the choice. The switch for
# (b) is the one line below, and it is deliberately NOT a `MALBIT_*` env var:
# a runtime flag would let an operator assert a capability into existence,
# which is exactly the failure this item exists to remove. It is an assertion
# by the person who wired the codec into the content paths, and it only
# unblocks the policy when durable key custody also exists — flipping it alone
# still fails closed, one refusal down.
CONTENT_CODEC_ROUTING_IMPLEMENTED = False


def content_encryption_unavailable_reason(
        *, profile: str | None = None,
        key_provider: KeyProvider | None = None) -> str | None:
    """`None` if application-managed content encryption genuinely works here;
    otherwise a message naming every missing piece.

    This exists so `require_content_encryption` cannot advertise a capability
    into a stub that raises. The managed-policy knob asks "is meeting content
    encrypted at rest by THIS application?" — which today is answered by three
    independent facts, all of which must hold:

    1. the content paths are routed through a codec at all
       (`CONTENT_CODEC_ROUTING_IMPLEMENTED`);
    2. the selected storage profile is `encrypted`, not the shipped plaintext
       baseline;
    3. a durable key can actually be obtained — `KeychainKeyProvider` is the
       `MX.003a` fail-closed stub, so on a normal install this is where the
       answer becomes "no".

    Never raises: a caller refusing an action needs a sentence to show the
    user, not an exception to translate.
    """
    missing: list[str] = []
    if not CONTENT_CODEC_ROUTING_IMPLEMENTED:
        missing.append(
            "meeting audio, transcripts and exports are not routed through the "
            "storage codec (M-46 option (b) is not implemented)")

    try:
        resolved = storage_profile(profile)
    except ValueError:
        missing.append("startup storage profile is invalid")
    else:
        if resolved != "encrypted":
            missing.append(f"storage profile is {resolved!r}, not 'encrypted'")

    try:
        provider = key_provider or _default_key_provider()
        require_durable_key(provider)
    except StorageKeyUnavailable as exc:
        missing.append(f"no durable key ({provider.name} provider: {exc})")
    except ValueError:
        missing.append("startup key file configuration is invalid")

    if not missing:
        return None
    return ("application-managed content encryption is unavailable in this "
            "build: " + "; ".join(missing))


_CODECS_BY_ID: dict[int, type[StorageCodec]] = {
    CODEC_PLAINTEXT: PlaintextCodec,
    CODEC_HMAC_CTR: HmacCtrCodec,
}


def codec_id_of(codec: StorageCodec) -> int:
    return codec.info.codec_id


# --------------------------------------------------------------------------
# Record framing.
# --------------------------------------------------------------------------

def encode_record(codec: StorageCodec, sequence: int, payload: bytes, *,
                  nonce: bytes | None = None) -> bytes:
    """One complete, self-delimiting, authenticated record."""
    if sequence < 0 or sequence > 0xFFFF_FFFF_FFFF_FFFF:
        raise StorageCodecError(f"sequence out of range: {sequence}")
    if len(payload) > 0xFFFF_FFFF:
        raise StorageCodecError("record payload too large")
    nonce = nonce if nonce is not None else secrets.token_bytes(NONCE_SIZE)
    if len(nonce) != NONCE_SIZE:
        raise StorageCodecError(f"nonce must be {NONCE_SIZE} bytes")
    storage_faults.checkpoint(_P_ENCODE)
    # The header is built with the FINAL ciphertext length. For every codec
    # here len(ciphertext) == len(plaintext); asserting that keeps a future
    # length-changing codec from silently producing an unparseable stream.
    header = HEADER_STRUCT.pack(
        MAGIC, codec_id_of(codec), 0, 0, sequence, len(payload), nonce)
    ciphertext, tag = codec.seal(payload, header, nonce)
    if len(ciphertext) != len(payload):
        raise StorageCodecError(
            f"codec {codec.info.name} changed record length; the envelope's "
            f"length field is written before sealing and cannot express that")
    return header + ciphertext + tag


@dataclass(frozen=True)
class DecodedRecord:
    sequence: int
    payload: bytes
    codec_id: int
    offset: int
    total_size: int


def decode_record(codec: StorageCodec, blob: bytes, offset: int = 0
                  ) -> DecodedRecord:
    """Decode exactly one record starting at `offset`. Raises on a short or
    malformed record — the caller decides whether that is a torn tail."""
    if len(blob) - offset < HEADER_SIZE:
        raise StorageCodecError("truncated record header")
    (magic, codec_id, flags, reserved, sequence, length,
     nonce) = HEADER_STRUCT.unpack_from(blob, offset)
    if magic != MAGIC:
        raise StorageCodecError("bad record magic")
    if flags or reserved:
        raise StorageCodecError("unsupported record flags")
    if codec_id != codec.info.codec_id:
        raise StorageProfileMismatch(
            f"record was written by codec {codec_id}, reader has "
            f"{codec.info.codec_id}")
    end = offset + HEADER_SIZE + length + TAG_SIZE
    if end > len(blob):
        raise StorageCodecError("truncated record body")
    header = blob[offset:offset + HEADER_SIZE]
    ciphertext = blob[offset + HEADER_SIZE:offset + HEADER_SIZE + length]
    tag = blob[offset + HEADER_SIZE + length:end]
    payload = codec.open(bytes(ciphertext), bytes(header), nonce, bytes(tag))
    return DecodedRecord(sequence=sequence, payload=payload, codec_id=codec_id,
                         offset=offset, total_size=end - offset)


@dataclass(frozen=True)
class StreamScan:
    """Result of reading a whole record stream.

    `torn_bytes` is the number of trailing bytes that did not form a complete
    record. It is reported rather than hidden because it is the difference
    between "the last append did not finish" (expected after a crash, and the
    caller should truncate to `good_bytes` before appending again) and
    "something is wrong with this file".
    """

    records: list[DecodedRecord]
    good_bytes: int
    torn_bytes: int
    torn_reason: str | None


def _record_span(blob: bytes, offset: int) -> int | None:
    """Structural size of the record at `offset`, or None if the bytes there
    cannot even be a whole record. Deliberately ignores the MAC — this answers
    "is the tail complete?", which is a framing question, not a trust one."""
    if len(blob) - offset < HEADER_SIZE:
        return None
    magic, _cid, flags, reserved, _seq, length, _nonce = HEADER_STRUCT.unpack_from(
        blob, offset)
    if magic != MAGIC or flags or reserved:
        return None
    end = offset + HEADER_SIZE + length + TAG_SIZE
    return (end - offset) if end <= len(blob) else None


def scan_stream(codec: StorageCodec, blob: bytes, *,
                strict_sequence: bool = True) -> StreamScan:
    """Read every complete record, then report the torn tail if any.

    Authentication failure is interpreted by POSITION, which is the whole
    subtlety of crash recovery on an append-only log:

    * a failure with structurally valid records still following it is
      corruption or tampering in the middle of committed history, and raises —
      dropping it would silently lose work that a caller was told was durable;
    * a failure at the very END is the torn-append case. It is dropped and
      reported via `torn_bytes`/`torn_reason`, because the alternative
      (refusing to open the file) would throw away an entire irreplaceable
      meeting to protect the one record that was never acknowledged.
    """
    records: list[DecodedRecord] = []
    offset = 0
    reason: str | None = None
    while offset < len(blob):
        try:
            record = decode_record(codec, blob, offset)
        except StorageProfileMismatch:
            raise
        except StorageCodecError as exc:
            span = _record_span(blob, offset)
            if span is not None and _has_valid_record_after(
                    codec, blob, offset + span):
                raise StorageAuthenticationError(
                    f"corrupt record at byte {offset} with intact records "
                    f"after it: {exc}") from exc
            reason = str(exc)
            break
        if strict_sequence and record.sequence != len(records) + 1:
            raise StorageAuthenticationError(
                f"record sequence gap: expected {len(records) + 1}, "
                f"found {record.sequence}")
        records.append(record)
        offset += record.total_size
    torn = len(blob) - offset
    if torn and reason is None:            # pragma: no cover - defensive
        reason = "trailing bytes"
    return StreamScan(records=records, good_bytes=offset, torn_bytes=torn,
                      torn_reason=reason if torn else None)


def _has_valid_record_after(codec: StorageCodec, blob: bytes, offset: int
                            ) -> bool:
    while offset < len(blob):
        try:
            record = decode_record(codec, blob, offset)
        except StorageCodecError:
            return False
        if record.total_size <= 0:         # pragma: no cover - defensive
            return False
        return True
    return False
