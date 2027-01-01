"""macOS directory-v1 Ollama input verifier. Pure filesystem, never executes code.

Expected component must come from a separately authenticated manifest, not from
the tree being checked. Sequential fences are not an atomic/native lifetime lease.
"""
import hashlib
import json
import os
import stat
from pathlib import Path

FIELDS = ('st_dev', 'st_ino', 'st_mode', 'st_uid', 'st_gid', 'st_nlink',
          'st_size', 'st_mtime_ns', 'st_ctime_ns')


def epoch(path):
    return tuple(getattr(path.lstat(), name) for name in FIELDS)


def tree_digest(rows):
    raw = (json.dumps(rows, sort_keys=True, separators=(',', ':')) + '\n').encode()
    return hashlib.sha256(raw).hexdigest()


def describe(source):
    source = Path(source)
    if source.is_symlink() or not source.is_dir() or source.resolve(strict=True) != source:
        raise ValueError('Ollama directory-v1 requires a canonical directory, not a binary')
    root_info = source.lstat()
    if root_info.st_uid not in (0, os.getuid()) or root_info.st_mode & 0o022:
        raise ValueError('Ollama root unsafe ownership or write mode')
    rows, observed, folded = [], {}, set()
    observed[source] = tuple(getattr(root_info, name) for name in FIELDS)
    total = 0

    def visit(directory, depth=0):
        nonlocal total
        if depth > 32:
            raise ValueError('Ollama directory depth bound')
        if epoch(directory) != observed[directory]:
            raise ValueError('Ollama checked directory changed before enumeration')
        with os.scandir(directory) as entries:
            for entry in entries:
                if len(rows) >= 4096:
                    raise ValueError('Ollama entry count bound')
                path = directory / entry.name
                info = path.lstat()
                observed[path] = tuple(getattr(info, name) for name in FIELDS)
                relative = path.relative_to(source).as_posix()
                if (relative.casefold() in folded or '\\' in relative
                        or any(x in ('', '.', '..') or x.endswith((' ', '.')) for x in relative.split('/'))):
                    raise ValueError('Ollama namespace collision or unsafe name')
                folded.add(relative.casefold())
                if (info.st_uid not in (0, os.getuid())
                        or (not stat.S_ISLNK(info.st_mode) and info.st_mode & 0o022)):
                    raise ValueError('Ollama unsafe ownership or write mode')
                row = {'path': relative, 'mode': stat.S_IMODE(info.st_mode)}
                if stat.S_ISDIR(info.st_mode):
                    row.update(kind='dir', bytes=0)
                    rows.append(row)
                    visit(path, depth + 1)
                elif stat.S_ISLNK(info.st_mode):
                    target = os.readlink(path)
                    if Path(target).is_absolute() or not path.resolve(strict=True).is_relative_to(source):
                        raise ValueError('Ollama escaping, dangling or cyclic alias')
                    raw = target.encode()
                    row.update(kind='symlink', bytes=len(raw), target=target,
                               sha256=hashlib.sha256(raw).hexdigest())
                    rows.append(row)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    if info.st_size > 512 * 1024**2 or total + info.st_size > 1024**3:
                        raise ValueError('Ollama byte bound')
                    total += info.st_size
                    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    try:
                        opened = os.fstat(descriptor)
                        if tuple(getattr(opened, name) for name in FIELDS) != observed[path]:
                            raise ValueError('Ollama opened input drift')
                        digest, count = hashlib.sha256(), 0
                        while True:
                            block = os.read(descriptor, 1024**2)
                            if not block:
                                break
                            count += len(block)
                            if count > info.st_size:
                                raise ValueError('Ollama input growth')
                            digest.update(block)
                        if count != info.st_size or tuple(getattr(os.fstat(descriptor), name) for name in FIELDS) != observed[path]:
                            raise ValueError('Ollama read input drift')
                    finally:
                        os.close(descriptor)
                    row.update(kind='file', bytes=count, sha256=digest.hexdigest())
                    rows.append(row)
                else:
                    raise ValueError('Ollama special or hardlinked input')
                if epoch(path) != observed[path]:
                    raise ValueError('Ollama input changed')
    visit(source)
    for path, before in observed.items():
        if epoch(path) != before:
            raise ValueError('Ollama final namespace or input drift')
    rows.sort(key=lambda row: (row['path'].casefold(), row['path']))
    entry = next((row for row in rows if row['path'] == 'ollama'), None)
    if not entry or entry['kind'] != 'file' or not entry['mode'] & 0o111:
        raise ValueError('Ollama regular executable entrypoint absent')
    return rows


def verify(source, component):
    if component.get('id') != 'ollama' or component.get('input_kind') != 'directory-v1':
        raise ValueError('Ollama explicit directory-v1 input required')
    expected = component.get('files')
    validate_rows(expected)
    if not expected or component.get('tree_sha256') != tree_digest(expected):
        raise ValueError('Ollama predeclared closure missing or inconsistent')
    actual = describe(source)
    if actual != expected:
        raise ValueError('Ollama whole payload differs from authenticated closure')
    return actual


def validate_rows(rows):
    """Validate declared directory-v1 rows without reading any payload."""
    if not isinstance(rows, list) or not rows or len(rows) > 4096:
        raise ValueError('Ollama declared entry count')
    folded, total = set(), 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Ollama declared row')
        name, kind, mode, size = (row.get(k) for k in ('path', 'kind', 'mode', 'bytes'))
        if (not isinstance(name, str) or not name or name.startswith('/') or '\\' in name
                or any(x in ('', '.', '..') or x.endswith((' ', '.')) for x in name.split('/'))
                or len(name.split('/')) > 33 or name.casefold() in folded):
            raise ValueError('Ollama declared namespace')
        folded.add(name.casefold())
        if type(mode) is not int or not 0 <= mode <= 0o777 or type(size) is not int or size < 0:
            raise ValueError('Ollama declared size or mode')
        keys = {'path', 'kind', 'mode', 'bytes'}
        if kind == 'dir':
            if size != 0:
                raise ValueError('Ollama declared directory size')
        elif kind in ('file', 'symlink'):
            keys.add('sha256')
            digest = row.get('sha256')
            if not isinstance(digest, str) or len(digest) != 64 or any(x not in '0123456789abcdef' for x in digest):
                raise ValueError('Ollama declared digest')
            if kind == 'file':
                total += size
                if size > 512 * 1024**2 or total > 1024**3:
                    raise ValueError('Ollama declared byte bound')
            else:
                keys.add('target')
                target = row.get('target')
                if not isinstance(target, str) or not target or Path(target).is_absolute():
                    raise ValueError('Ollama declared alias')
                raw = target.encode()
                if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError('Ollama declared alias digest')
        else:
            raise ValueError('Ollama declared kind')
        if set(row) != keys or (kind != 'symlink' and mode & 0o022):
            raise ValueError('Ollama declared fields or unsafe mode')
    if rows != sorted(rows, key=lambda row: (row['path'].casefold(), row['path'])):
        raise ValueError('Ollama declared order')
    entry = next((row for row in rows if row['path'] == 'ollama'), None)
    if not entry or entry['kind'] != 'file' or not entry['mode'] & 0o111:
        raise ValueError('Ollama declared executable entrypoint')
