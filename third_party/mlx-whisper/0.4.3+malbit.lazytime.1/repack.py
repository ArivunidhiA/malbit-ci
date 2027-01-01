"""Artifact-specific, offline 0.4.3 lazy-timing derivative repack; no install."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import zipfile

OLD_INFO = 'mlx_whisper-0.4.3.dist-info'
VERSION = '0.4.3+malbit.lazytime.1'
NEW_INFO = 'mlx_whisper-' + VERSION + '.dist-info'
WHEEL_NAME = 'mlx_whisper-' + VERSION + '-py3-none-any.whl'
ORIGINAL_SHA = '6b82b6597a994643a3e5496c7bc229a672e5ca308458455bfe276e76ae024489'
SOURCE_SHA = '21f015e0d56c5e6194d07d86d772730940fff52d8f06d55838ae92ebccc24fbb'
CANDIDATE_SHA = '8a710ca005b98f9004b32d4a9eb9fc6d0d462f6f0cd489a2653cacdf3b4c579a'
PATCH_SHA = '62f45af063c67625cfc4ec76baeeafd0286585ba2ec7de13e9fb538774430cd9'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_name(name):
    require(type(name) is str and name and '\\' not in name and '\x00' not in name
        and ':' not in name and not name.startswith('/'), 'unsafe archive member')
    require(all(part not in ('', '.', '..') for part in name.rstrip('/').split('/')),
        'unsafe archive path component')
    require(str(PurePosixPath(name.rstrip('/'))) == name.rstrip('/'), 'noncanonical archive member')


def record_hash(raw):
    return 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b'=').decode()


def make_record(members, record_path):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    for name in sorted(set(members) | {record_path}):
        safe_name(name)
        writer.writerow([name, '', ''] if name == record_path else
            [name, record_hash(members[name]), str(len(members[name]))])
    return stream.getvalue().encode('utf-8')


def validate_record(members, record_path):
    require(record_path in members, 'missing RECORD')
    rows = list(csv.reader(io.StringIO(members[record_path].decode('utf-8'), newline='')))
    seen = set()
    for row in rows:
        require(len(row) == 3, 'invalid RECORD row')
        name, digest, size = row
        safe_name(name)
        require(name not in seen and name in members, 'duplicate or missing RECORD member')
        seen.add(name)
        if name == record_path:
            require(digest == size == '', 'RECORD must not hash itself')
        else:
            require(digest == record_hash(members[name]) and size == str(len(members[name])),
                'bad RECORD hash or size')
    require(seen == set(members), 'RECORD does not cover exact archive members')


def read_archive(raw, expected_sha, record_path):
    require(type(raw) is bytes and 0 < len(raw) <= 16 * 1024**2, 'archive byte bound')
    require(hashlib.sha256(raw).hexdigest() == expected_sha, 'archive SHA mismatch')
    members, seen = {}, set()
    with zipfile.ZipFile(io.BytesIO(raw), 'r') as archive:
        infos = archive.infolist()
        require(0 < len(infos) <= 256, 'archive member count bound')
        require(sum(info.file_size for info in infos) <= 8 * 1024**2, 'expanded archive bound')
        for info in infos:
            safe_name(info.filename)
            require(info.orig_filename == info.filename, 'truncated archive name')
            require(info.filename not in seen, 'duplicate ZIP member')
            seen.add(info.filename)
            require(not info.flag_bits & 1, 'encrypted ZIP refused')
            kind = stat.S_IFMT(info.external_attr >> 16)
            require(kind in (0, stat.S_IFREG, stat.S_IFDIR), 'nonregular archive member')
            if info.is_dir():
                require(kind in (0, stat.S_IFDIR), 'directory type mismatch')
                continue
            require(kind in (0, stat.S_IFREG), 'file type mismatch')
            require(not info.filename.endswith(('/RECORD.jws', '/RECORD.p7s')),
                'signed input wheel needs a separate signature policy')
            members[info.filename] = archive.read(info)
    validate_record(members, record_path)
    return members


def transform(original, candidate, patch):
    require(hashlib.sha256(candidate).hexdigest() == CANDIDATE_SHA, 'candidate SHA mismatch')
    require(hashlib.sha256(patch).hexdigest() == PATCH_SHA, 'patch SHA mismatch')
    source = original.get('mlx_whisper/transcribe.py', b'')
    require(hashlib.sha256(source).hexdigest() == SOURCE_SHA, 'source member SHA mismatch')
    old_import = b'from .timing import add_word_timestamps\n'
    anchor = b'from .tokenizer import LANGUAGES, get_tokenizer\n'
    require(source.count(old_import) == source.count(anchor) == 1, 'source patch context mismatch')
    insertion = (anchor + b'\n\ndef add_word_timestamps(*args, **kwargs):\n'
        b'    from .timing import add_word_timestamps as _add_word_timestamps\n\n'
        b'    return _add_word_timestamps(*args, **kwargs)\n')
    require(source.replace(old_import, b'').replace(anchor, insertion) == candidate,
        'exact frozen patch does not produce candidate')
    metadata = original.get(OLD_INFO + '/METADATA', b'')
    require(metadata.count(b'\nVersion: 0.4.3\n') == 1
        and b'\nName: mlx-whisper\n' in metadata and b'\nLicense: MIT\n' in metadata,
        'original distribution metadata mismatch')
    require(not any(name.startswith(NEW_INFO + '/') for name in original), 'derivative dist-info already present')
    result = {}
    for name, raw in original.items():
        new_name = NEW_INFO + name[len(OLD_INFO):] if name.startswith(OLD_INFO + '/') else name
        require(new_name not in result, 'renamed member collision')
        result[new_name] = raw
    result['mlx_whisper/transcribe.py'] = candidate
    version_members = (
        ('mlx_whisper/_version.py', '0.4.3',
            '693c8b5935c7e4a2a48176a195dd990c2fcb2630bfc0766830a1d8e87d1559e9'),
        ('mlx_whisper/version.py', '0.1.0',
            '2d4b4944dfe119f169bee65904958d775b5aa5b8d8baa2cb550b547ac031cab3'))
    for name, prior_version, digest in version_members:
        expected = ('# Copyright © 2023-2024 Apple Inc.\n\n'
            '__version__ = "' + prior_version + '"\n').encode('utf-8')
        require(name in result and hashlib.sha256(result[name]).hexdigest() == digest
            and result[name] == expected, 'exact original version member mismatch')
        result[name] = expected.replace(
            ('__version__ = "' + prior_version + '"').encode(),
            ('__version__ = "' + VERSION + '"').encode())
    result[NEW_INFO + '/METADATA'] = metadata.replace(b'\nVersion: 0.4.3\n',
        ('\nVersion: ' + VERSION + '\n').encode())
    wheel = result.get(NEW_INFO + '/WHEEL', b'')
    lines = wheel.splitlines(keepends=True)
    require(sum(line.startswith(b'Generator: ') for line in lines) == 1
        and b'Root-Is-Purelib: true\n' in lines and b'Tag: py3-none-any\n' in lines,
        'original WHEEL metadata mismatch')
    result[NEW_INFO + '/WHEEL'] = b''.join(b'Generator: malbit-lazy-timing-repack-v1\n'
        if line.startswith(b'Generator: ') else line for line in lines)
    result[NEW_INFO + '/MALBIT-PATCH.json'] = (json.dumps(dict(
        schema='malbit.mlx-whisper-lazy-timing-patch.v1', original_wheel_sha256=ORIGINAL_SHA,
        original_source_sha256=SOURCE_SHA, candidate_source_sha256=CANDIDATE_SHA,
        patch_sha256=PATCH_SHA, derivative_version=VERSION,
        note='source-only import optimization; no ASR parity or speedup attestation'),
        sort_keys=True, separators=(',', ':')) + '\n').encode()
    record_path = NEW_INFO + '/RECORD'
    result[record_path] = make_record(result, record_path)
    validate_record(result, record_path)
    # No extracted/generated/build directory is touched. Inherited archive
    # build/lib copies and all license/data/dependency files remain exact bytes.
    changed = {'mlx_whisper/transcribe.py', 'mlx_whisper/_version.py', 'mlx_whisper/version.py',
        OLD_INFO + '/METADATA', OLD_INFO + '/WHEEL', OLD_INFO + '/RECORD'}
    for name, raw in original.items():
        if name not in changed:
            target = NEW_INFO + name[len(OLD_INFO):] if name.startswith(OLD_INFO + '/') else name
            require(result[target] == raw, 'unrelated original member changed')
    return result


def pack(members):
    validate_record(members, NEW_INFO + '/RECORD')
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(members):
            safe_name(name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, members[name])
    raw = stream.getvalue()
    require(len(raw) <= 16 * 1024**2, 'output wheel bound')
    return raw


def save(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        offset = 0
        while offset < len(raw):
            count = os.write(fd, raw[offset:])
            require(count > 0, 'no output write progress')
            offset += count
        os.fsync(fd)
    finally:
        os.close(fd)


def identity_key(value):
    # Reading may update atime; ownership, bytes, and mutation identity may not drift.
    return (value.st_dev, value.st_ino, value.st_mode, value.st_uid, value.st_gid,
        value.st_nlink, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def main():
    require(os.environ.get('MALBIT_FORBID_REAL_MODELS') == '1', 'model prohibition required')
    require(len(sys.argv) == 3, 'original-wheel-path fresh-output-directory required')
    source, output = Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).absolute()
    before = source.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size == 890544,
        'original wheel must be an exact regular single-link file')
    raw = source.read_bytes()
    original = read_archive(raw, ORIGINAL_SHA, OLD_INFO + '/RECORD')
    patch = Path(__file__).with_name('lazy-timing.patch').read_bytes()
    text = original['mlx_whisper/transcribe.py']
    candidate = text.replace(b'from .timing import add_word_timestamps\n', b'').replace(
        b'from .tokenizer import LANGUAGES, get_tokenizer\n',
        b'from .tokenizer import LANGUAGES, get_tokenizer\n\n\ndef add_word_timestamps(*args, **kwargs):\n'
        b'    from .timing import add_word_timestamps as _add_word_timestamps\n\n'
        b'    return _add_word_timestamps(*args, **kwargs)\n')
    require(not output.exists() and not output.is_symlink(), 'fresh output directory required')
    space = os.statvfs(output.parent)
    require(space.f_bavail * space.f_frsize - 40 * 1024**2 >= 20 * 1024**3, 'disk reservation/floor refused')
    output.mkdir(mode=0o700)
    encoded_outputs = []
    for label in ('first', 'second'):
        members = read_archive(raw, ORIGINAL_SHA, OLD_INFO + '/RECORD')
        transformed = transform(members, candidate, patch)
        encoded = pack(transformed)
        require(hashlib.sha256(encoded).hexdigest() == '24fc037a0adcf80cfc83363f17c19cdeaa03a1c3281b603175c52283ebd7e69c'
            and len(encoded) == 2155017, 'exact accepted derivative mismatch')
        require(read_archive(encoded, hashlib.sha256(encoded).hexdigest(), NEW_INFO + '/RECORD') == transformed,
            'output RECORD readback mismatch')
        directory = output / label
        directory.mkdir(mode=0o700)
        save(directory / WHEEL_NAME, encoded)
        require((directory / WHEEL_NAME).read_bytes() == encoded, 'saved output mismatch')
        encoded_outputs.append(encoded)
    require(encoded_outputs[0] == encoded_outputs[1], 'two independent repacks differ')
    require(identity_key(source.lstat()) == identity_key(before) and source.read_bytes() == raw,
        'original input changed')
    print('PASS two exact derivative archives retained; NOT install/ASR/adoption proof')


if __name__ == '__main__':
    main()
