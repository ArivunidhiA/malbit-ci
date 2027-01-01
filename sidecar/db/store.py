"""One thread owns all database access; legacy runtime writers remain unchanged."""
from __future__ import annotations

from concurrent.futures import Future
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sqlite3
import stat
import threading


_CJK_PAIR = re.compile(r'(?=([\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3]{2}))')


def _cjk_bigrams(text):
    return ' '.join(sorted(set(_CJK_PAIR.findall(text))))


def refuse_owner_path(path):
    """Offline tooling must never open configured or conventional live roots."""
    from platform_paths import (
        application_data_root, legacy_recordings_root, refuse_isolated_owner_path,
    )
    target = Path(path).expanduser().resolve()
    refuse_isolated_owner_path(target)
    home = Path.home()
    roots = {
        application_data_root(), Path(legacy_recordings_root()),
        home / 'Library' / 'Application Support' / 'Malbit',
        home / 'AppData' / 'Local' / 'Malbit',
        home / '.local' / 'share' / 'malbit',
    }
    for variable in ('MALBIT_APPLICATION_SUPPORT_DIR', 'MALBIT_RECORDINGS_DIR', 'MALBIT_SESSIONS_DIR'):
        if os.environ.get(variable):
            roots.add(Path(os.environ[variable]))
    if any(target == root.resolve() or root.resolve() in target.parents for root in roots):
        raise ValueError('live owner roots are forbidden to offline migration')


class DbStore:
    """Explicitly opened offline destination, with a fail-closed writer lease.

    The exclusive lease is deliberately not auto-reclaimed after a crash. An
    operator must establish that no writer survives before removing a stale
    `.writer` file. This slice never becomes capture-acknowledgement authority.
    """

    def __init__(self, path: str | Path):
        refuse_owner_path(path)
        self.path = Path(path).absolute()
        if self.path.parent.resolve() != self.path.parent:
            raise ValueError('database parent must not traverse symbolic links')
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lease = self.path.with_name(self.path.name + '.writer')
        self._lock = threading.Lock()
        self._closed = False
        self._queue = queue.Queue()
        try:
            self._lease_fd = os.open(self._lease, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        except FileExistsError as exc:
            raise RuntimeError('database writer already owns destination; stale leases require offline review') from exc
        self._ready = Future()
        self._thread = threading.Thread(target=self._run, name='malbit-db-writer', daemon=False)
        self._thread.start()
        try:
            self._ready.result()
        except BaseException:
            self._thread.join()
            self._release_lease()
            raise

    def _release_lease(self):
        try:
            claimed = os.fstat(self._lease_fd)
            current = os.lstat(self._lease)
            if (claimed.st_dev, claimed.st_ino) == (current.st_dev, current.st_ino):
                self._lease.unlink()
        finally:
            os.close(self._lease_fd)

    def _run(self):
        connection = None
        try:
            for path in (self.path, Path(str(self.path) + '-wal'), Path(str(self.path) + '-shm')):
                if path.exists() or path.is_symlink():
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
                        raise ValueError('database must be an owner-only unique regular file')
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
            new_database = os.fstat(fd).st_size == 0
            os.close(fd)
            connection = sqlite3.connect(self.path, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.create_function('malbit_cjk_bigrams', 1, _cjk_bigrams, deterministic=True)
            if not new_database and (connection.execute('PRAGMA application_id').fetchone()[0] != 0x4D424954 or connection.execute('PRAGMA user_version').fetchone()[0] != 2):
                raise ValueError('unrecognized database identity or schema version')
            connection.execute('PRAGMA foreign_keys=ON')
            connection.execute('PRAGMA synchronous=FULL')
            connection.execute('PRAGMA busy_timeout=5000')
            connection.execute('PRAGMA application_id=1296189780')
            connection.execute('PRAGMA user_version=2')
            if connection.execute('PRAGMA journal_mode=WAL').fetchone()[0] != 'wal':
                raise RuntimeError('WAL unavailable')
            has_bigrams = connection.execute("SELECT 1 FROM sqlite_master WHERE name='utterances_bigrams'").fetchone()
            backfill_bigrams = '' if has_bigrams else '''
INSERT INTO utterances_bigrams(rowid,terms)
 SELECT row_id,malbit_cjk_bigrams(src_text)||' '||malbit_cjk_bigrams(mt_text)
 FROM utterances WHERE ambiguous_id=0;
'''
            connection.executescript('BEGIN IMMEDIATE;\n' + Path(__file__).with_name('schema.sql').read_text() + backfill_bigrams + '\nCOMMIT;')
            for suffix in ('', '-wal', '-shm'):
                path = Path(str(self.path) + suffix)
                if path.exists():
                    os.chmod(path, 0o600)
            self._ready.set_result(None)
            while True:
                item = self._queue.get()
                if item is None:
                    break
                callback, future = item
                try:
                    future.set_result(callback(connection))
                except BaseException as exc:
                    if connection.in_transaction:
                        connection.rollback()
                    future.set_exception(exc)
        except BaseException as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
        finally:
            if connection is not None:
                connection.close()

    def _call(self, callback):
        if threading.current_thread() is self._thread:
            raise RuntimeError('recursive database writer call')
        with self._lock:
            if self._closed:
                raise RuntimeError('database is closed')
            future = Future()
            self._queue.put((callback, future))
        return future.result()

    def import_session(self, session_id, identity, digest, metadata, files, rows):
        def write(connection):
            connection.execute('BEGIN IMMEDIATE')
            existing = connection.execute('SELECT source_identity,source_digest FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            if existing:
                if tuple(existing) != (identity, digest):
                    raise ValueError('source changed or session identity conflicts')
                connection.commit()
                return False
            connection.execute('INSERT INTO sessions VALUES(?,?,?,?)', (session_id, identity, digest, json.dumps(metadata, ensure_ascii=False)))
            for name, content in files.items():
                connection.execute('INSERT INTO source_files VALUES(?,?,?,?)', (session_id, name, hashlib.sha256(content).hexdigest(), content))
            for row in rows:
                connection.execute('INSERT INTO utterances(session_id,utt_id,start_ms,end_ms,channel,speaker_id,lang,src_text,mt_text,raw_json,ambiguous_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                                   (session_id, *(row[k] for k in ('utt_id','start_ms','end_ms','channel','speaker_id','lang','src_text','mt_text','raw_json','ambiguous_id'))))
            connection.commit()
            return True
        return self._call(write)

    def utterances(self, session_id):
        return self._call(lambda c: [dict(r) for r in c.execute('SELECT * FROM utterances WHERE session_id=? ORDER BY row_id', (session_id,))])

    def issue_counts(self):
        def read(connection):
            ambiguous = connection.execute('SELECT count(*) FROM utterances WHERE ambiguous_id=1').fetchone()[0]
            groups = connection.execute('SELECT count(*) FROM (SELECT session_id,utt_id FROM utterances WHERE ambiguous_id=1 GROUP BY session_id,utt_id)').fetchone()[0]
            return {'ambiguous_utterance_rows': ambiguous, 'ambiguous_utterance_ids': groups}
        return self._call(read)

    def session_ids(self):
        return self._call(lambda c: [r[0] for r in c.execute('SELECT session_id FROM sessions ORDER BY session_id')])

    def source_snapshot(self, session_id):
        def read(connection):
            session = connection.execute('SELECT * FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            files = {r['name']: bytes(r['content']) for r in connection.execute('SELECT name,content FROM source_files WHERE session_id=?', (session_id,))}
            return dict(session) if session else None, files
        return self._call(read)

    def search(self, text, *, limit=50):
        if not isinstance(text, str) or not text.strip() or not 1 <= limit <= 500:
            raise ValueError('nonempty query and limit 1..500 required')
        def read(connection):
            if len(text) < 3:
                # FTS5 trigram cannot match 1/2-codepoint CJK. Escape LIKE
                # metacharacters so a literal '%' never becomes all meetings.
                pattern = '%' + text.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%'
                if len(text) == 2 and _cjk_bigrams(text):
                    return [dict(r) for r in connection.execute(
                        "SELECT u.* FROM utterances_bigrams "
                        "JOIN utterances u ON u.row_id=utterances_bigrams.rowid "
                        "WHERE utterances_bigrams MATCH ? AND ambiguous_id=0 "
                        "AND (src_text LIKE ? ESCAPE '\\' OR mt_text LIKE ? ESCAPE '\\') "
                        "ORDER BY utterances_bigrams.rowid LIMIT ?",
                        (text, pattern, pattern, limit),
                    )]
                return [dict(r) for r in connection.execute("SELECT * FROM utterances WHERE ambiguous_id=0 AND (src_text LIKE ? ESCAPE '\\' OR mt_text LIKE ? ESCAPE '\\') ORDER BY row_id LIMIT ?", (pattern, pattern, limit))]
            phrase = '"' + text.replace('"', '""') + '"'
            return [dict(r) for r in connection.execute('SELECT u.* FROM utterances u WHERE row_id IN (SELECT rowid FROM utterances_words WHERE utterances_words MATCH ? UNION SELECT rowid FROM utterances_trigrams WHERE utterances_trigrams MATCH ?) ORDER BY row_id LIMIT ?', (phrase, phrase, limit))]
        return self._call(read)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._thread.join()
        self._release_lease()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
