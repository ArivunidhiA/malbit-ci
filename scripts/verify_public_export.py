#!/usr/bin/env python3
"""Check a pre-Git public export against an external reviewed SHA-256 manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys


PRIVATE_NAMES = {
    ".git",
    ".context",
    "master_checklist_2026-08-06.md",
    "implementation_checklist_2026-07-27.md",
    "production_readiness.md",
    "cues_17aug_transcript.txt",
}
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_PRIVATE_DIGEST_BYTES = 16 * 1024 * 1024
DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
FILE_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)


class Refusal(ValueError):
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Refusal("duplicate manifest path")
        result[key] = value
    return result


def _external_json(path, root, *, limit=MAX_MANIFEST_BYTES):
    if path.resolve().is_relative_to(root.resolve()):
        raise Refusal("reviewed manifest must be outside the candidate")
    with os.fdopen(os.open(path, FILE_FLAGS), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise Refusal("reviewed manifest must be a regular file")
        body = stream.read(limit + 1)
        identity = _identity(before)
        if _identity(os.fstat(stream.fileno())) != identity:
            raise Refusal("review input changed during verification")
    if len(body) > limit:
        raise Refusal("reviewed manifest exceeds its size limit")
    try:
        return json.loads(body, object_pairs_hook=_unique_object), identity
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        raise Refusal("reviewed manifest is not valid JSON") from None


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _manifest(path, root):
    files, identity = _external_json(path, root)
    if not isinstance(files, dict) or not files:
        raise Refusal("reviewed manifest must be a nonempty path-to-digest object")

    directories = set()
    normalized = {}
    for name, digest in files.items():
        path = PurePosixPath(name)
        if (
            not path.parts
            or path.is_absolute()
            or path.as_posix() != name
            or "\\" in name
            or any(ord(c) < 32 for c in name)
            or any(part == ".." or part.casefold() in PRIVATE_NAMES for part in path.parts)
            or not _is_digest(digest)
        ):
            raise Refusal("manifest includes an invalid or private path or digest")
        for entry in (path, *path.parents):
            relative = entry.as_posix()
            prior = normalized.setdefault(relative.casefold(), relative)
            if prior != relative:
                raise Refusal("manifest includes a case-colliding path")
        directories.update(p.as_posix() for p in path.parents if p.parts)
    if files.keys() & directories:
        raise Refusal("manifest lists a file as an ancestor directory")
    return files, directories, identity


def _identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _digest(descriptor, name, before):
    with os.fdopen(os.open(name, FILE_FLAGS, dir_fd=descriptor), "rb") as stream:
        initial = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(initial.st_mode)
            or initial.st_nlink != 1
            or _identity(initial) != _identity(before)
        ):
            raise Refusal("candidate file changed or is not a standalone regular file")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _identity(os.fstat(stream.fileno())) != _identity(initial):
            raise Refusal("candidate file changed during verification")
        return digest


def _walk(descriptor, prefix, files, directories, observed, *, recheck=False):
    before_directory = _identity(os.fstat(descriptor))
    if recheck and before_directory != observed[prefix]:
        raise Refusal("candidate directory changed during verification")
    observed[prefix] = before_directory
    for name in os.listdir(descriptor):
        relative = f"{prefix}{name}"
        before = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if relative in directories and stat.S_ISDIR(before.st_mode):
            child = os.open(name, DIRECTORY_FLAGS, dir_fd=descriptor)
            try:
                if _identity(os.fstat(child)) != _identity(before):
                    raise Refusal("candidate directory changed during verification")
                _walk(child, relative + "/", files, directories, observed, recheck=recheck)
            finally:
                os.close(child)
        elif relative in files and stat.S_ISREG(before.st_mode):
            if recheck:
                if _identity(before) != observed[relative]:
                    raise Refusal("candidate file changed during verification")
            else:
                if _digest(descriptor, name, before) != files[relative]:
                    raise Refusal("candidate content differs from the reviewed manifest")
                observed[relative] = _identity(before)
        else:
            raise Refusal("candidate contains an unexpected path or file type")
        current = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if _identity(current) != _identity(before):
            raise Refusal("candidate path changed during verification")
    if _identity(os.fstat(descriptor)) != before_directory:
        raise Refusal("candidate directory changed during verification")


def _verify_commit(root, commit, files, private_digests):
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        raise Refusal("commit must be a full Git object ID")
    if not stat.S_ISDIR((root / ".git").lstat().st_mode):
        raise Refusal("candidate must own its Git directory")
    command = ["git", "--no-replace-objects", "--no-lazy-fetch", "-C", str(root)]
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}

    def git(*args):
        return subprocess.check_output([*command, *args], env=env, stderr=subprocess.DEVNULL)

    if git("cat-file", "-t", commit) != b"commit\n":
        raise Refusal("object is not a Git commit")
    object_hash = hashlib.sha1 if len(commit) == 40 else hashlib.sha256
    raw_commit = git("cat-file", "commit", commit)
    if object_hash(f"commit {len(raw_commit)}\0".encode() + raw_commit).hexdigest() != commit:
        raise Refusal("Git commit bytes do not match the requested object ID")
    raw_headers, separator, message = raw_commit.partition(b"\n\n")
    if not separator:
        raise Refusal("Git commit has no header separator")
    if hashlib.sha256(message).hexdigest() in private_digests:
        raise Refusal("Git commit message matches known private content")
    headers = raw_headers.splitlines()
    if any(line.startswith(b"parent ") for line in headers):
        raise Refusal("public commit must have no parents")
    tree = headers[0].removeprefix(b"tree ").decode("ascii")
    if (
        not headers[0].startswith(b"tree ")
        or not re.fullmatch(r"[0-9a-f]+", tree)
        or len(tree) != len(commit)
    ):
        raise Refusal("commit has an invalid root tree")
    observed = set()
    for row in git("ls-tree", "-rlzt", tree).split(b"\0")[:-1]:
        fields, name = row.split(b"\t", 1)
        mode, kind, oid, size = fields.split()
        path = name.decode("utf-8")
        if kind == b"tree" and mode == b"040000" and any(p.startswith(path + "/") for p in files):
            continue
        if (
            kind != b"blob"
            or mode not in {b"100644", b"100755"}
            or path not in files
            or path in observed
        ):
            raise Refusal("Git tree contains an unexpected path or file type")
        with subprocess.Popen(
            [*command, "cat-file", "blob", oid.decode("ascii")],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            digest = hashlib.sha256()
            identity = object_hash(b"blob " + size + b"\0")
            for chunk in iter(lambda: process.stdout.read(128 * 1024), b""):
                digest.update(chunk)
                identity.update(chunk)
            if process.wait() != 0 or identity.hexdigest().encode() != oid:
                raise Refusal("Git blob bytes do not match their object ID")
            if digest.hexdigest() != files[path]:
                raise Refusal("Git blob differs from the reviewed manifest")
        observed.add(path)
    if observed != files.keys():
        raise Refusal("Git tree is missing an approved file")


def verify(root: Path, manifest_path: Path, private_digests_path: Path, *, commit=None) -> int:
    if os.open not in os.supports_dir_fd or os.listdir not in os.supports_fd:
        raise Refusal("descriptor-relative verification is unavailable")
    files, directories, manifest_identity = _manifest(manifest_path, root)
    private_digests, private_identity = _external_json(
        private_digests_path, root, limit=MAX_PRIVATE_DIGEST_BYTES,
    )
    if (
        not isinstance(private_digests, list)
        or not private_digests
        or not all(_is_digest(item) for item in private_digests)
    ):
        raise Refusal("private digest list must contain at least one SHA-256 digest")
    private_digests = set(private_digests)
    if private_digests.intersection(files.values()):
        raise Refusal("manifest includes known private content")
    if commit is not None:
        _verify_commit(root, commit, files, private_digests)
        _recheck_review_inputs(
            manifest_path, manifest_identity, private_digests_path, private_identity
        )
        return len(files)
    descriptor = os.open(root, DIRECTORY_FLAGS)
    try:
        initial = _identity(os.fstat(descriptor))
        observed = {}
        _walk(descriptor, "", files, directories, observed)
        if not files.keys() <= observed.keys():
            raise Refusal("candidate is missing an approved file")
        _walk(descriptor, "", files, directories, observed, recheck=True)
        if _identity(root.lstat()) != initial:
            raise Refusal("candidate root changed during verification")
        _recheck_review_inputs(
            manifest_path, manifest_identity, private_digests_path, private_identity
        )
        return len(files)
    finally:
        os.close(descriptor)


def _recheck_review_inputs(manifest_path, manifest_identity, private_path, private_identity):
    for path, identity in ((manifest_path, manifest_identity), (private_path, private_identity)):
        if _identity(path.lstat()) != identity:
            raise Refusal("review input changed during verification")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reviewed_manifest", type=Path)
    parser.add_argument("private_digests", type=Path)
    parser.add_argument(
        "--commit", help="Verify a full fresh-root Git commit ID instead of the worktree"
    )
    args = parser.parse_args()
    try:
        count = verify(
            args.candidate, args.reviewed_manifest, args.private_digests, commit=args.commit
        )
    except Refusal as exc:
        print(f"Public export refused: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        print("Public export refused: candidate or manifest cannot be safely read", file=sys.stderr)
        return 1
    print(f"Public export matches {count} approved file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
