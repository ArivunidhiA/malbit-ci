"""MX.003c — where an export is allowed to go, and a record of every one.

Malbit's whole promise is that meeting content never leaves the machine. The
export paths are the one place that promise is under the user's own control,
and today they are unguarded in exactly the two ways that matter:
`export_transcript` writes to a hardcoded `~/Downloads`, and
`diagnostics_export` accepts ANY destination string the caller hands it.

The failure this module prevents is quiet and total. A user picks
`~/Library/Mobile Documents/com~apple~CloudDocs/Meetings/` — or, far more
likely, `~/Desktop`, on a Mac where "Desktop & Documents Folders" iCloud
syncing is on and `~/Desktop` is really a symlink into that same folder — and
the transcript of a manufacturing meeting is uploaded to Apple within seconds.
Nobody sees it happen. Nothing in the app said it would. The same applies to a
Dropbox/Google Drive/OneDrive/Box folder, an SMB share on the plant network, or
a USB stick that walks out of the building in someone's pocket.

Three properties carry the weight, mirroring the house pattern in
`eval/harness/access_ledger.py`:

* **Classified, after resolution.** A destination is resolved through symlinks
  and `..` FIRST and classified SECOND. Classifying the string the user typed
  is worthless: `~/Desktop` and `~/notes/../Desktop` and a symlink named
  `~/local-only` can all land inside iCloud Drive.
* **Consent-gated, reusing one vocabulary.** The gate is
  `session_context`'s existing `export` capability — the one the consent UI
  already describes — not a second, driftable notion of permission. That
  capability currently has ZERO production call sites; this is the thing that
  is supposed to read it. Risky destinations need a second, destination-
  specific acknowledgement on top, because agreeing that a transcript may be
  exported is not agreeing that it may be uploaded to Dropbox.
* **Append-only and tamper-evident.** Every decision, ALLOWED AND REFUSED, is
  chained into an audit log. A log you can quietly rewrite is not evidence, and
  a log that only records successes cannot answer "did anyone try?".

Two deliberate design choices worth defending:

* **Unknown fails closed, and consent cannot rescue it.** If we cannot say what
  a destination is, we cannot tell the user what they are agreeing to, and a
  confirmation dialog for an unnameable risk is not informed consent — it is a
  liability shield. So `unknown` is REFUSED outright rather than prompted for.
* **A policy refusal is recorded; a malformed CALL is not.** Refusing to export
  to iCloud is an event worth keeping (it is the evidence that the guard fired).
  A call with no actor is a programming error, and inventing an anonymous entry
  for it would put un-attributable rows in the very log whose value is
  attribution. Those are rejected before anything is written.

Deliberately NOT here: this decides and records. It does not open, write, or
copy a single byte, and it does not know what a transcript is. Wiring it into
the Tauri `export_transcript` / `diagnostics_export` commands is a separate
step; building the engine first is what makes that step reviewable.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from dataclasses import dataclass, asdict
from pathlib import Path

from platform_paths import application_data_root
from session_context import CONSENT_CAPABILITIES, is_allowed

AUDIT_SCHEMA_VERSION = 1

# The capability this module enforces. Named from session_context rather than
# re-typed, so deleting or renaming it there breaks HERE at import time instead
# of silently leaving the export path ungated.
EXPORT_CAPABILITY = "export"
assert EXPORT_CAPABILITY in CONSENT_CAPABILITIES

# --- destination classes --------------------------------------------------
#
# Ordered least- to most-exposed. `unknown` is last because it is not "no risk
# found" — it is "we looked and could not tell", which is the riskiest answer
# of all and is treated as such below.
APP_PRIVATE = "app_private"          # inside Malbit's own application-data dir
USER_LOCAL = "user_local"            # this device, this user's home, local disk
REMOVABLE_MEDIA = "removable_media"  # USB stick, SD card, external disk
NETWORK_VOLUME = "network_volume"    # SMB/AFP/NFS/WebDAV — leaves the Mac
CLOUD_SYNC = "cloud_sync"            # iCloud/Dropbox/Drive/OneDrive/Box — uploads
UNKNOWN = "unknown"                  # unresolvable, or a place we cannot name

DESTINATION_CLASSES = (
    APP_PRIVATE, USER_LOCAL, REMOVABLE_MEDIA, NETWORK_VOLUME, CLOUD_SYNC,
    UNKNOWN,
)

# --- outcomes -------------------------------------------------------------
ALLOW = "allow"
REQUIRE_EXPLICIT_CONSENT = "require_explicit_consent"
REFUSE = "refuse"
OUTCOMES = (ALLOW, REQUIRE_EXPLICIT_CONSENT, REFUSE)

# --- consent states -------------------------------------------------------
#
# Three states, not two. The middle one is the entire point: a session may have
# granted `export` in general while nobody has been told that THIS destination
# uploads to a third party.
CONSENT_DENIED = "denied"
CONSENT_GRANTED = "granted"
CONSENT_GRANTED_WITH_DESTINATION_ACK = "granted_with_destination_ack"
CONSENT_STATES = (
    CONSENT_DENIED, CONSENT_GRANTED, CONSENT_GRANTED_WITH_DESTINATION_ACK,
)

# The policy matrix's destination axis. The consent axis is applied in
# `evaluate_export`: no `export` consent refuses everything, and a destination
# acknowledgement upgrades REQUIRE_EXPLICIT_CONSENT (and only that) to ALLOW.
#
# This table is the ONLY source for both the enforcement decision and the
# sentence the UI shows (`describe_destination`), for the same reason
# `session_context.describe_policy` is generated rather than written: a warning
# that has drifted from the code is worse than no warning.
POLICY: dict[str, str] = {
    APP_PRIVATE: ALLOW,
    USER_LOCAL: ALLOW,
    REMOVABLE_MEDIA: REQUIRE_EXPLICIT_CONSENT,
    NETWORK_VOLUME: REQUIRE_EXPLICIT_CONSENT,
    CLOUD_SYNC: REQUIRE_EXPLICIT_CONSENT,
    UNKNOWN: REFUSE,
}

GENESIS_DIGEST = "0" * 64

# Serialises the read-then-append in `ExportAudit.record`.
#
# 2026-08-06 audit (S-1b). When this module was written its only caller was one
# WS command on the event loop, so a read-modify-write with no lock was safe by
# construction. S-1b gave it four more callers on BACKGROUND THREADS -- the
# seal path, the summary post-job, the minutes post-job -- and two of them
# genuinely overlap (`meeting_export.project_session` runs at seal and again
# when the summary job finishes). Two threads computing `seq` and
# `previous_digest` from the same snapshot would both write row N, and the
# chain would fail `verify()` from then on: the tamper-evidence would report
# tampering that never happened, which is the one failure an audit log must
# not have.
#
# Module-level rather than per-instance because every ExportAudit in the
# process points at the same file; the instances are cheap handles, not owners.
# Held only around the read-and-append, which is microseconds of small-file I/O.
_AUDIT_WRITE_LOCK = threading.Lock()

# Only for artifacts that genuinely belong to no meeting — a diagnostics
# bundle, say. Spelled out and greppable rather than defaulted to, so "which
# session?" is answered by a human decision and never by a missing argument.
SESSION_NONE = "no-session"


class ExportRefused(RuntimeError):
    """A destination the policy will not write to (or not yet).

    Carries the decision and, when one was written, the audit entry, so the UI
    can raise the right prompt — "this folder syncs to Dropbox, continue?" —
    instead of a generic failure.
    """

    def __init__(self, message: str, *, decision: "ExportDecision | None" = None,
                 entry: "ExportAuditEntry | None" = None):
        super().__init__(message)
        self.decision = decision
        self.entry = entry


class AuditRejected(ValueError):
    """A malformed audit call: no actor, no session, no artifact.

    Distinct from ExportRefused on purpose — this is a caller bug, not a policy
    event, and it must never produce a row in the log.
    """


class AuditTampered(RuntimeError):
    """The chain does not verify. The audit is not evidence any more."""


# --- cloud-sync detection -------------------------------------------------
#
# Detected by real macOS path shapes, not by asking any daemon whether it is
# running. A folder inside Dropbox is a cloud destination whether or not the
# Dropbox app happens to be launched right now.
#
# Two container directories cover the modern cases wherever they appear:
#   ~/Library/Mobile Documents/       iCloud Drive, incl. every app container
#                                     and the Desktop/Documents sync target
#   ~/Library/CloudStorage/           macOS 12+ File Provider mounts:
#                                     Dropbox-Personal, GoogleDrive-<account>,
#                                     OneDrive-<tenant>, Box-Box, ProtonDrive-…
ICLOUD_CONTAINER = ("library", "mobile documents")
CLOUDSTORAGE_CONTAINER = ("library", "cloudstorage")

# Classic top-of-home folders the older clients still create. Matched on the
# FIRST component under a home directory (or a volume root) only — a project
# subdirectory that happens to be called "box" is not a cloud folder.
#
# Business variants suffix the account: "Dropbox (Acme Inc)",
# "OneDrive - Contoso", "Google Drive File Stream". `_cloud_root_name` matches
# a bare name or a name followed by a separator, so those are caught too.
CLOUD_HOME_ROOTS = (
    "dropbox",
    "google drive",
    "googledrive",
    "onedrive",
    "box",
    "box sync",
    "icloud drive",
    "pcloud drive",
    "creative cloud files",
    "nextcloud",
    "owncloud",
    "mega",
    "megasync",
    "seafile",
    "tresorit",
    "sync",           # Resilio/Sync.com default folder
    "syncthing",
    "yandex.disk",
    "jottacloud",
)

# Filesystem types that mean "not this Mac". `f_flags & MNT_LOCAL == 0` is the
# primary signal; this list catches the FUSE-backed clients that lie about it.
NETWORK_FSTYPES = frozenset({
    "nfs", "smbfs", "cifs", "afpfs", "webdav", "ftp", "sshfs", "fusefs",
    "osxfuse", "macfuse", "acfs", "gpfs", "lustre", "cephfs", "davfs",
})

# Path prefixes that are network mounts by construction on macOS.
NETWORK_PATH_PREFIXES = ("/net/", "/Network/")

# URL schemes a UI could plausibly hand us. Not filesystem paths at all — if
# one ever reaches here, the answer must not be "resolves to nothing, therefore
# harmless".
REMOTE_SCHEMES = (
    "smb://", "afp://", "nfs://", "cifs://", "ftp://", "ftps://", "sftp://",
    "http://", "https://", "webdav://", "webdavs://", "dav://", "davs://",
    "ssh://", "scp://",
)

# Mount points that are the startup disk under a different name. A path under
# /Volumes normally means external media, but the boot volume is visible there
# too and must not be reported as a USB stick.
ROOT_MOUNT_POINTS = ("/", "/System/Volumes/Data")

# macOS <sys/mount.h>. Best-effort: if these ever drift, classification falls
# back to the path patterns above rather than becoming permissive.
MNT_REMOVABLE = 0x00000200
MNT_LOCAL = 0x00001000


@dataclass(frozen=True)
class VolumeInfo:
    """What the kernel says about the volume a path lives on.

    `probed_path` is which path the answer is actually ABOUT. The file being
    exported usually does not exist yet, so the probe walks up to the deepest
    directory that does — and if it walks clear out of the volume in question
    (an unmounted /Volumes/BACKUP walks up to /Volumes, which is on the startup
    disk) the answer describes the wrong volume. Callers compare this against
    the path they asked about before trusting the mount point.
    """

    mount_point: str
    fstype: str
    local: bool
    removable: bool
    probed_path: str = ""


@dataclass(frozen=True)
class Destination:
    """A resolved destination and what it is.

    `requested` is kept alongside `path` because the difference between them is
    itself evidence: "you asked for ~/Desktop, that is really iCloud Drive" is
    the sentence a user needs to see.
    """

    requested: str
    path: str
    destination_class: str
    reason: str
    provider: str | None = None
    volume: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ExportDecision:
    outcome: str
    destination: Destination
    consent_state: str
    reason: str
    warning: str

    @property
    def allowed(self) -> bool:
        return self.outcome == ALLOW


@dataclass(frozen=True)
class ExportAuditEntry:
    schema: int
    seq: int
    actor: str
    session_id: str
    artifact: str
    destination_class: str
    destination_path: str
    requested_path: str
    outcome: str
    consent_state: str
    reason: str
    decided_at: float
    previous_digest: str
    digest: str

    def to_dict(self) -> dict:
        return asdict(self)


# --- resolution -----------------------------------------------------------

def _expand(value: str, home: str | None) -> str:
    """Expand a leading `~` against the GIVEN home, never the process's.

    Tests run with a fake home; if `~` silently resolved through os.environ the
    suite would classify against the developer's real Library folder.
    """
    if not value.startswith("~"):
        return value
    base = home if home is not None else str(Path.home())
    if value in ("~", "~/"):
        return base
    if value.startswith("~/"):
        return os.path.join(base, value[2:])
    return value  # ~otheruser/... — left alone; realpath will handle or fail


def _real(value: str, home: str | None = None) -> str:
    """Resolve symlinks and `..`, on BOTH sides of every comparison.

    Both sides matters more than it looks: on macOS the temp directory is
    /var/folders/... which is itself a symlink into /private/var/folders/....
    Resolving only the candidate path would leave every prefix check against an
    unresolved home silently false — i.e. every destination would classify as
    `unknown`, and the policy would look strict while being merely broken.
    """
    return os.path.realpath(_expand(str(value), home))


def _within(child: str, parent: str | None) -> bool:
    """Containment test that survives a case-varied prefix.

    macOS volumes are case-insensitive by default, so `~/dropbox/x` and
    `~/Dropbox/x` are the same directory. A case-sensitive prefix check would
    let the first one through as `user_local`.
    """
    if not parent:
        return False
    parent = parent.rstrip(os.sep) or os.sep
    child_key, parent_key = child.casefold(), parent.casefold()
    if child_key == parent_key:
        return True
    prefix = parent_key if parent_key.endswith(os.sep) else parent_key + os.sep
    return child_key.startswith(prefix)


def _remote_scheme(value: str) -> str | None:
    lowered = value.strip().casefold()
    for scheme in REMOTE_SCHEMES:
        if lowered.startswith(scheme):
            return scheme[:-3]
    return None


def _network_prefix(value: str) -> str | None:
    """Network mounts identifiable from the path shape alone."""
    for prefix in NETWORK_PATH_PREFIXES:
        if value.startswith(prefix) or value.rstrip(os.sep) == prefix.rstrip(
                os.sep):
            return (f"under {prefix}, which on macOS is an automounted "
                    f"network share")
    if value.startswith("//") and not value.startswith("///"):
        return "a UNC-style network share path"
    return None


def _cloud_root_name(component: str) -> str | None:
    """Match `Dropbox`, `Dropbox (Acme Inc)`, `OneDrive - Contoso`, ….

    A bare name, or the name followed by a separator character. `Dropboxes/`
    and `boxes/` must NOT match; a false positive here only costs a
    confirmation prompt, but a false negative is a silent upload, so the
    matching leans generous within those bounds.
    """
    lowered = component.strip().casefold()
    for name in CLOUD_HOME_ROOTS:
        if lowered == name:
            return name
        for separator in (" (", " - ", " ", "-", "_", "."):
            if lowered.startswith(name + separator):
                return name
    return None


def _cloud_match(resolved: str, home: str | None) -> tuple[str, str] | None:
    """Return (provider, why) if the resolved path sits in a sync folder.

    Scans components rather than prefix-matching one known home, so a path
    through another account's home (`/Users/someone-else/Dropbox/...`) or a
    cloud folder mounted at a volume root is caught as well.
    """
    parts = resolved.split(os.sep)
    home_real = home.rstrip(os.sep) if home else None

    # File Provider can sync these without a symlink into Mobile Documents.
    # With no authoritative local-only proof, automatic exports must refuse
    # them; manual exports retain the destination-specific acknowledgement.
    if home_real:
        for folder in ("Desktop", "Documents"):
            if _within(resolved, os.path.join(home_real, folder)):
                return ("a cloud service", f"inside {folder}, which may sync to a cloud service")

    for index, component in enumerate(parts):
        lowered = component.casefold()
        parent = os.sep.join(parts[:index]) or os.sep

        # The two container directories, wherever a Library folder lives.
        if lowered == ICLOUD_CONTAINER[0] and index + 1 < len(parts):
            following = parts[index + 1].casefold()
            if following == ICLOUD_CONTAINER[1]:
                return ("iCloud Drive",
                        "inside Library/Mobile Documents, which is iCloud "
                        "Drive (this is also where Desktop & Documents "
                        "syncing puts those folders)")
            if following == CLOUDSTORAGE_CONTAINER[1]:
                provider = (parts[index + 2] if index + 2 < len(parts)
                            else "a cloud provider")
                return (provider.split("-")[0] or provider,
                        f"inside Library/CloudStorage/{provider}, a "
                        f"cloud-sync mount")

        # Classic top-of-home / top-of-volume folders.
        if index and _cloud_root_name(component):
            at_home = (home_real is not None
                       and parent.casefold() == home_real.casefold())
            # /Users/<anyone> — another account's home, same exposure.
            at_any_home = len(parts[:index]) == 3 and parts[1] == "Users"
            at_volume_root = parent in ("/Volumes", os.sep)
            if at_home or at_any_home or at_volume_root:
                return (component.strip(),
                        f"inside {component.strip()}, a folder a desktop "
                        f"sync client uploads from")
    return None


def probe_volume(path: str) -> VolumeInfo | None:
    """Ask the kernel what volume `path` is on. Never raises.

    Returns None when the answer is unavailable (non-macOS, ctypes blocked,
    path gone). A missing answer must not read as "local" — callers fall
    through to the path patterns, which are conservative.
    """
    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        import ctypes.util

        class _StatFS(ctypes.Structure):
            # macOS struct statfs, 64-bit-inode layout (sys/mount.h).
            _fields_ = [
                ("f_bsize", ctypes.c_uint32),
                ("f_iosize", ctypes.c_int32),
                ("f_blocks", ctypes.c_uint64),
                ("f_bfree", ctypes.c_uint64),
                ("f_bavail", ctypes.c_uint64),
                ("f_files", ctypes.c_uint64),
                ("f_ffree", ctypes.c_uint64),
                ("f_fsid", ctypes.c_int32 * 2),
                ("f_owner", ctypes.c_uint32),
                ("f_type", ctypes.c_uint32),
                ("f_flags", ctypes.c_uint32),
                ("f_fssubtype", ctypes.c_uint32),
                ("f_fstypename", ctypes.c_char * 16),
                ("f_mntonname", ctypes.c_char * 1024),
                ("f_mntfromname", ctypes.c_char * 1024),
                ("f_flags_ext", ctypes.c_uint32),
                ("f_reserved", ctypes.c_uint32 * 7),
            ]

        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        # Intel builds export the 64-bit-inode variant under a $ symbol.
        entry = getattr(libc, "statfs$INODE64", None) or getattr(
            libc, "statfs", None)
        if entry is None:
            return None
        buffer = _StatFS()
        probe_target = path
        while probe_target and not os.path.exists(probe_target):
            # The file being exported does not exist yet; the VOLUME question is
            # about the deepest directory that does.
            parent = os.path.dirname(probe_target)
            if parent == probe_target:
                return None
            probe_target = parent
        if entry(probe_target.encode("utf-8"), ctypes.byref(buffer)) != 0:
            return None
        return VolumeInfo(
            mount_point=buffer.f_mntonname.decode("utf-8", "replace"),
            fstype=buffer.f_fstypename.decode("utf-8", "replace").casefold(),
            local=bool(buffer.f_flags & MNT_LOCAL),
            removable=bool(buffer.f_flags & MNT_REMOVABLE),
            probed_path=probe_target,
        )
    except Exception:
        # A classification helper must never be the reason an export crashes.
        return None


def classify_destination(
    path,
    *,
    home: str | None = None,
    app_data_root: str | None = None,
    environ: dict[str, str] | None = None,
    probe=probe_volume,
) -> Destination:
    """Name what a destination really is, after resolving it.

    Checks run most-exposed first on purpose. A Malbit data directory that has
    been relocated into Dropbox is a cloud destination, not `app_private`; a
    home directory served over SMB is a network destination, not `user_local`.
    Whenever two classes could apply, the riskier one wins.
    """
    requested = "" if path is None else str(path)

    if not requested.strip():
        return Destination(requested, "", UNKNOWN,
                           "no destination was given")

    scheme = _remote_scheme(requested)
    if scheme:
        return Destination(
            requested, requested, NETWORK_VOLUME,
            f"a remote {scheme} URL, not a location on this device",
            provider=scheme)

    try:
        expanded = _expand(requested, home)
        if not os.path.isabs(expanded):
            # A relative destination means "wherever this process happens to be
            # standing", which is not something a user can consent to.
            return Destination(
                requested, "", UNKNOWN,
                "not an absolute path, so the real destination depends on the "
                "process working directory")
        # Checked BEFORE resolution, and only because it can only make the
        # answer stricter. /net is an autofs trigger on macOS: calling
        # realpath() on /net/<host>/... asks the automounter to go find that
        # host, which blocks the export decision on a DNS/NFS timeout. Rules
        # that could RELAX the classification (app_private, user_local) must
        # never run on an unresolved string — those stay below.
        early = _network_prefix(expanded)
        if early:
            return Destination(requested, expanded, NETWORK_VOLUME, early)
        resolved = os.path.realpath(expanded)
    except (ValueError, OSError) as exc:
        return Destination(requested, "", UNKNOWN,
                           f"the path could not be resolved: {exc}")

    home_real = _real(home) if home is not None else _real(str(Path.home()))
    if app_data_root is None:
        app_root_real = _real(str(application_data_root(
            environ=environ,
            home=Path(home) if home is not None else None)))
    else:
        app_root_real = _real(app_data_root)

    environment = os.environ if environ is None else environ
    for key in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        root = environment.get(key)
        if root and os.path.isabs(root) and _within(resolved, _real(root)):
            return Destination(
                requested, resolved, CLOUD_SYNC,
                "inside an account's configured OneDrive sync root",
                provider="OneDrive",
            )
    cloud = _cloud_match(resolved, home_real)
    if cloud:
        provider, why = cloud
        return Destination(requested, resolved, CLOUD_SYNC,
                           f"{why} — anything written here is uploaded "
                           f"automatically", provider=provider)

    try:
        volume = probe(resolved) if probe else None
    except Exception:
        # A volume that disappeared mid-decision must not crash the export;
        # losing the kernel's answer only means falling back to the path
        # patterns below, which are the conservative ones.
        volume = None
    if volume is not None:
        if not volume.local or volume.fstype in NETWORK_FSTYPES:
            return Destination(
                requested, resolved, NETWORK_VOLUME,
                f"on a {volume.fstype or 'network'} volume mounted at "
                f"{volume.mount_point}, so the file is copied off this device",
                volume=volume.mount_point)
        if volume.removable:
            return Destination(
                requested, resolved, REMOVABLE_MEDIA,
                f"on removable media mounted at {volume.mount_point}",
                volume=volume.mount_point)

    late = _network_prefix(resolved)
    if late:
        # Reached when a symlink inside the home folder points at a network
        # mount — the string looked local, the destination is not.
        return Destination(requested, resolved, NETWORK_VOLUME, late)

    if _within(resolved, "/Volumes") and resolved.rstrip(os.sep) != "/Volumes":
        # Best effort: without a kernel answer we cannot tell a USB stick from
        # an SMB share here. Both need the same explicit consent, so naming it
        # removable rather than unknown does not weaken the decision — and
        # saying "removable disk" to a user looking at /Volumes/BACKUP is more
        # useful than saying "unidentifiable".
        #
        # The startup-disk exemption is only honoured when the probe actually
        # looked INSIDE this volume. Otherwise an unmounted /Volumes/BACKUP —
        # where the probe walked up to /Volumes and answered about the boot
        # disk — would be waved through as an ordinary local path. (On modern
        # macOS the boot disk's own /Volumes/Macintosh HD entry is a symlink to
        # /, so realpath has already collapsed it long before here.)
        mount = os.sep.join(resolved.split(os.sep)[:3])
        probed_inside = bool(volume and volume.probed_path
                             and _within(volume.probed_path, mount))
        if not (volume and probed_inside
                and volume.mount_point in ROOT_MOUNT_POINTS):
            return Destination(
                requested, resolved, REMOVABLE_MEDIA,
                f"on the mounted volume {mount}; its exact type could not be "
                f"probed, so it is treated as removable", volume=mount)

    if _within(resolved, app_root_real):
        return Destination(requested, resolved, APP_PRIVATE,
                           "inside Malbit's own application-data folder on "
                           "this device")
    if _within(resolved, home_real):
        return Destination(requested, resolved, USER_LOCAL,
                           "in your home folder on this device's local disk")

    return Destination(
        requested, resolved, UNKNOWN,
        "outside your home folder and outside any volume Malbit can identify, "
        "so who can read it cannot be determined")


def require_private_data_destination(path, *, home=None, app_data_root=None, environ=None):
    """Admit an automatic recording or private application data directory."""
    result = classify_destination(
        path, home=home, app_data_root=app_data_root, environ=environ,
    )
    if result.destination_class not in {APP_PRIVATE, USER_LOCAL}:
        raise OSError("automatic meeting data requires a private local destination")


def describe_destination(destination) -> str:
    """The sentence the export UI must show, generated from POLICY.

    Same discipline as `session_context.describe_policy`: the warning and the
    enforcement read the same table, so a policy change cannot leave the dialog
    making a promise the code no longer keeps.
    """
    if isinstance(destination, Destination):
        klass, provider = destination.destination_class, destination.provider
    else:
        klass, provider = str(destination), None
    if klass not in POLICY:
        raise ValueError(f"unknown destination class: {klass!r}")

    named = {
        APP_PRIVATE: "Malbit's own folder on this device",
        USER_LOCAL: "a folder on this device",
        REMOVABLE_MEDIA: "a removable disk",
        NETWORK_VOLUME: "a network volume",
        CLOUD_SYNC: f"a folder that syncs to {provider or 'a cloud service'}",
        UNKNOWN: "a location Malbit cannot identify",
    }[klass]

    consequence = {
        ALLOW: "It stays on this device.",
        REQUIRE_EXPLICIT_CONSENT: (
            "This meeting's content would leave this device. Malbit will not "
            "write there until you confirm it."),
        REFUSE: (
            "Malbit will not write there, because it cannot tell you where the "
            "content would end up."),
    }[POLICY[klass]]
    return f"This export would write meeting content to {named}. {consequence}"


def consent_state(capability_granted: bool,
                  destination_acknowledged: bool) -> str:
    if not capability_granted:
        return CONSENT_DENIED
    return (CONSENT_GRANTED_WITH_DESTINATION_ACK if destination_acknowledged
            else CONSENT_GRANTED)


def evaluate_export(
    path,
    *,
    capability_granted: bool | None = None,
    context: dict | None = None,
    destination_acknowledged: bool = False,
    home: str | None = None,
    app_data_root: str | None = None,
    environ: dict[str, str] | None = None,
    probe=probe_volume,
) -> ExportDecision:
    """The policy matrix: destination class x consent state -> outcome.

    `context` is a session_context record; when given, the `export` capability
    is read through `is_allowed` so this path and the consent screen cannot
    disagree. Passing neither `context` nor `capability_granted` is treated as
    "not granted" — a missing answer is not a yes.
    """
    if capability_granted is None:
        capability_granted = (is_allowed(context, EXPORT_CAPABILITY)
                              if context is not None else False)
    capability_granted = bool(capability_granted)
    destination = classify_destination(
        path, home=home, app_data_root=app_data_root, environ=environ,
        probe=probe)
    state = consent_state(capability_granted, destination_acknowledged)
    base = POLICY[destination.destination_class]

    if not capability_granted:
        outcome = REFUSE
        reason = ("this session has not consented to export; the `export` "
                  "capability is not granted")
    elif base == REFUSE:
        # Deliberately NOT rescuable by an acknowledgement. See the module
        # docstring: consent to an unnameable risk is not informed consent.
        outcome = REFUSE
        reason = (f"the destination is {destination.reason}; an "
                  f"unidentifiable destination is refused rather than "
                  f"confirmed")
    elif base == REQUIRE_EXPLICIT_CONSENT and not destination_acknowledged:
        outcome = REQUIRE_EXPLICIT_CONSENT
        reason = (f"the destination is {destination.reason}; this needs an "
                  f"explicit, destination-specific confirmation")
    else:
        outcome = ALLOW
        reason = (f"the destination is {destination.reason}"
                  + ("; the user confirmed this destination specifically"
                     if base == REQUIRE_EXPLICIT_CONSENT else ""))

    return ExportDecision(
        outcome=outcome,
        destination=destination,
        consent_state=state,
        reason=reason,
        warning=describe_destination(destination),
    )


def _entry_digest(payload: dict) -> str:
    """Digest over the entry's content AND its predecessor's digest.

    Chaining is what makes a deletion detectable: removing entry N leaves N+1
    pointing at a digest that is no longer there.
    """
    body = {key: value for key, value in payload.items() if key != "digest"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def default_audit_directory(*, environ: dict[str, str] | None = None,
                            home: Path | None = None) -> str:
    """Where the audit lives in production. Computes a path; creates nothing."""
    return str(application_data_root(environ=environ, home=home))


class ExportAudit:
    """Append-only, chained record of every export decision.

    Refusals are recorded too. A log of successes answers "what did we export?"
    but not "did anything try to leave, and did the guard hold?" — and the
    second question is the one an incident starts with.
    """

    FILENAME = "export-audit.jsonl"

    def __init__(self, directory: str):
        self.directory = str(directory)
        self.path = os.path.join(self.directory, self.FILENAME)

    def entries(self) -> list[ExportAuditEntry]:
        """Every well-formed entry. A line that will not parse is SKIPPED.

        2026-08-06 audit (S-1b). This used to let `json.loads` and the dataclass
        constructor raise, which was survivable while the only writer was one WS
        command: the worst case was a failed export. S-1b put four
        End-of-Meeting writers on this path, and `record()` calls `verify()`,
        which calls this — so a single torn trailing line, the ordinary result
        of a crash or a full disk mid-append, would raise here forever and take
        minutes, notes, transcript and summary down with it for every future
        meeting, with no repair path short of editing the file by hand.

        Skipping is not a hole in the tamper-evidence. A removed or edited
        entry in the MIDDLE still breaks the chain, because the next entry's
        `previous_digest` no longer matches and `verify()` raises. What
        skipping forgives is a truncated TAIL, which the class docstring
        already concedes is indistinguishable from "fewer exports happened".
        `external_artifacts.read()` makes the same trade for the same reason.
        """
        if not os.path.isfile(self.path):
            return []
        out: list[ExportAuditEntry] = []
        with open(self.path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(ExportAuditEntry(**json.loads(line)))
                except (ValueError, TypeError) as exc:
                    print(f"[export-audit] skipping unreadable line {number} "
                          f"of {self.path}: {exc}", flush=True)
        return out

    def verify(self) -> None:
        """Raise if the log has been edited, reordered or truncated.

        A truncated TAIL is indistinguishable from "fewer exports happened",
        which is why this cannot be the only control — but any edit to a past
        entry, or a removal from the middle, is detectable.
        """
        previous = GENESIS_DIGEST
        for index, entry in enumerate(self.entries()):
            if entry.seq != index:
                raise AuditTampered(
                    f"entry {index} has seq {entry.seq}; entries were "
                    f"reordered or removed")
            if entry.previous_digest != previous:
                raise AuditTampered(
                    f"entry {index} does not chain to its predecessor")
            if entry.digest != _entry_digest(entry.to_dict()):
                raise AuditTampered(f"entry {index} was edited after the fact")
            previous = entry.digest

    def record(self, decision: ExportDecision, *, actor: str, session_id: str,
               artifact: str, at: float) -> ExportAuditEntry:
        """Write one decision. Malformed CALLS are rejected before any write.

        `at` is passed in rather than read from the clock so a caller can
        journal the real time of an export it is recording after the fact, and
        so entries are deterministic under test.
        """
        actor = (actor or "").strip()
        if not actor:
            # An un-attributable export record is the thing this log exists to
            # prevent, so there is no default actor and no "system" fallback.
            raise AuditRejected("an export must name the actor requesting it")
        session_id = (session_id or "").strip()
        if not session_id:
            raise AuditRejected(
                "an export must name its session (use SESSION_NONE only for "
                "artifacts that belong to no meeting)")
        artifact = (artifact or "").strip()
        if not artifact:
            raise AuditRejected("an export must name what is being exported")
        if not isinstance(decision, ExportDecision):
            raise AuditRejected("record() takes an ExportDecision")

        # Everything above validates the CALL and touches no state, so it stays
        # outside the lock; everything below reads the log and appends to it,
        # and must be one atomic step per the note on _AUDIT_WRITE_LOCK.
        with _AUDIT_WRITE_LOCK:
            return self._record_locked(decision, actor=actor,
                                       session_id=session_id,
                                       artifact=artifact, at=at)

    def _record_locked(self, decision: ExportDecision, *, actor: str,
                       session_id: str, artifact: str,
                       at: float) -> ExportAuditEntry:
        self.verify()

        existing = self.entries()
        payload = {
            "schema": AUDIT_SCHEMA_VERSION,
            "seq": len(existing),
            "actor": actor,
            "session_id": session_id,
            "artifact": artifact,
            "destination_class": decision.destination.destination_class,
            "destination_path": decision.destination.path,
            "requested_path": decision.destination.requested,
            "outcome": decision.outcome,
            "consent_state": decision.consent_state,
            "reason": decision.reason,
            "decided_at": float(at),
            "previous_digest": (existing[-1].digest if existing
                                else GENESIS_DIGEST),
            "digest": "",
        }
        payload["digest"] = _entry_digest(payload)

        os.makedirs(self.directory, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True,
                                    ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        # AU-06 follow-up (2026-08-21, red-team finding): open(path,"a")
        # uses the process umask on first creation (0o644, world-readable)
        # and never self-corrects on later appends -- this log records real
        # session ids and export destination paths. Cheap, idempotent, and
        # self-healing every append regardless of how the file first got
        # created.
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        return ExportAuditEntry(**payload)

    def exports_of(self, session_id: str) -> list[ExportAuditEntry]:
        return [e for e in self.entries() if e.session_id == session_id]

    def allowed(self) -> list[ExportAuditEntry]:
        return [e for e in self.entries() if e.outcome == ALLOW]

    def refused(self) -> list[ExportAuditEntry]:
        """Every attempt the policy stopped — the evidence the guard fired."""
        return [e for e in self.entries() if e.outcome != ALLOW]


def authorize_export(
    path,
    *,
    audit: ExportAudit,
    actor: str,
    session_id: str,
    artifact: str,
    at: float,
    capability_granted: bool | None = None,
    context: dict | None = None,
    destination_acknowledged: bool = False,
    home: str | None = None,
    app_data_root: str | None = None,
    environ: dict[str, str] | None = None,
    probe=probe_volume,
) -> ExportAuditEntry:
    """Decide, record, then either return or raise. The single entry point.

    Evaluating and recording are fused here so that a caller cannot get an
    allow without leaving a trace — the wiring step should call THIS, never
    `evaluate_export` alone. Raises ExportRefused (carrying the decision and
    the written entry) for anything that is not an outright allow, so the UI
    can show the destination-specific prompt and try again with
    `destination_acknowledged=True`.
    """
    decision = evaluate_export(
        path, capability_granted=capability_granted, context=context,
        destination_acknowledged=destination_acknowledged, home=home,
        app_data_root=app_data_root, environ=environ, probe=probe)
    entry = audit.record(decision, actor=actor, session_id=session_id,
                         artifact=artifact, at=at)
    if decision.outcome != ALLOW:
        raise ExportRefused(f"{decision.outcome}: {decision.reason}",
                            decision=decision, entry=entry)
    return entry
