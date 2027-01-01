"""Rolling minutes: extract the minutes while the meeting runs, in speech gaps.

Committed finals are fed to a per-session RollingMinutes. Every ~2 minutes or
~900 characters of finals close a chunk. When no caption work is waiting, one
OPTIONAL-priority, cancellable arbiter job (the same `deliverable_extract`
path the rolling summary uses) extracts the chunk with the already-resident
model, files its bullets under topics with one small reconcile call, and writes
the Korean twins of the chunk's bullets. The chunk is committed all at once and
the state is saved atomically to rolling_minutes.json, so a crash mid-meeting
still leaves minutes behind.

The reconcile call only chooses: it files each new bullet under a topic and
names older bullets a later statement replaces ("next meeting in 7 days" then
"move it to 8 days" keeps only the 8). Code applies the answer; no bullet text
is ever rewritten, so every citation stays valid.

At Stop only the unprocessed tail is extracted (`finish`). The post-Stop
minutes job (`minutes.compute_minutes_snapshot(rolling=...)`) then assembles
the house-format documents from the saved state with no model call, and
extracts whatever the transcript holds beyond it (late finalize rows, or the
tail after a crash). Any failure returns None and today's full path runs.

This module owns no arbiter, server or network objects: main.py injects
`execute` (runs an operation under an arbiter job) and `quiet`. The only model
transport is the loopback Ollama client used by `live_client_factory`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import threading
import time
from collections import Counter

from resource_arbiter import JobCancelled, JobDeferred, OperationWatchdogTimeout, rolling_call_boundary

# The one switch. False restores today's behaviour exactly: no feed, no
# in-meeting model call, no state file, full post-Stop path only.
ROLLING_MINUTES = True

FILE_NAME = "rolling_minutes.json"
_STATE_VERSION = 1
_MAX_STATE_BYTES = 8 * 1024 * 1024

# 2026-12-18: every model call here is short (a few seconds on qwen3:8b at ~25
# tokens/s): a call that starts beside a caption slows it, so a call is small
# and the arbiter lets it start only in a gap (resource_arbiter.rolling_call_boundary).
CHUNK_CHARS = 900             # a chunk closes after this many characters of finals...
CHUNK_SECONDS = 120.0         # ...or this much meeting time, whichever comes first
POST_STOP_CHUNK_CHARS = 6000  # the post-Stop tail has no live runner to share: today's chunk size
CHUNK_LLM_SECONDS = 180.0     # one chunk (extract + reconcile + Korean), end to end
TAIL_LLM_SECONDS = 12.0       # Stop: all remaining chunks; on timeout the post-job finishes them
_RECONCILE_LIST_TOKENS = 700  # the existing bullets shown to the reconcile call
_HARD_TOPIC_CAP = 12          # minutes._MAX_TOPICS
MAX_CHUNK_FAILURES = 3        # a chunk that fails this often is left to the post-Stop job
MAX_BULLETS_PER_TOPIC = 6     # a topic holds this many bullets; the overflow opens a sibling topic
REGROUP_MIN_BULLETS = 6       # fewer bullets than this have nothing to regroup
REGROUP_EVERY = 8             # in the meeting: regroup after this many new bullets, in the same gap job
REGROUP_TOKENS_PER_SECOND = 25.0   # qwen3:8b decode speed used to price the Stop regroup
KOREAN_RESERVE_SECONDS = 5.0  # of the regroup, kept for its Korean titles
STOP_BUDGET_SECONDS = 20.0    # Stop (tail + regroup) as a whole: the documents are owed 20 s after Stop
# In the meeting every call is short: a few minutes of finals hold at most a few
# points, so the replies are capped far below the post-Stop extraction's.
_EXTRACT_REPLY_TOKENS = 320
_EXTRACT_RETRY_TOKENS = 560
_RECONCILE_REPLY_TOKENS = 200
_SCREEN_TOKENS_PER_LINE = 28  # one {id, phrase, fits} entry per headline or bullet
_KOREAN_REPLY_TOKENS = 450
_REGROUP_LIVE_REPLY_TOKENS = 240   # a regroup needing a longer reply waits for Stop (it has its own 20 s)


def _m():
    import minutes
    return minutes


# -- model transport -----------------------------------------------------------

class _Reply:
    def __init__(self, content: str):
        class Message:
            pass
        Message.content = content
        self.message = Message()


class _GapClient:
    """Every chat() of a rolling chunk first waits for a gap between captions
    (the arbiter's call boundary); the reply itself is the wrapped client's."""

    def __init__(self, client, owner):
        self._client, self._owner = client, owner

    def chat(self, **kwargs):
        waited = rolling_call_boundary()
        if waited:   # the wait for a gap is not model time: the chunk's budget does not shrink by it
            self._owner._deadline += waited
            if hasattr(self._client, "deadline"):
                self._client.deadline += waited
        return self._client.chat(**kwargs)

    def __getattr__(self, name):
        return getattr(self._client, name)


class _LiveClient:
    """chat() for minutes._chat_json_call that never outlives the arbiter job:
    streamed through live translation's relay, which polls `cancel_event` and
    closes the connection at once, so a live line never waits for it. It asks
    for the context live translation uses, so one runner serves both."""

    def __init__(self, cancel_event, deadline):
        self.cancel_event = cancel_event
        self.deadline = deadline

    def chat(self, **kwargs):
        import ollama_client
        import translate
        from startup_context import ollama_endpoint
        import rolling_summary_wiring as wiring

        if self.cancel_event.is_set():
            raise JobCancelled("rolling minutes cancelled")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise OperationWatchdogTimeout("rolling minutes deadline")
        client = ollama_client.client(ollama_endpoint(), read_timeout_seconds=remaining)
        options = dict(kwargs.get("options") or {})
        room = wiring._budget_context() - _m()._estimated_tokens(
            kwargs["messages"][0]["content"]) - 128
        options["num_predict"] = max(256, min(int(options.get("num_predict") or room), room))
        if wiring._runner_context() > 0:
            options["num_ctx"] = wiring._runner_context()
        else:
            options.pop("num_ctx", None)
        request = dict(kwargs, stream=True, options=options)

        def close_request():
            ollama_client.abort(client)   # shut the socket: Ollama stops generating

        parts = []
        try:
            for chunk in translate._iter_with_inactivity_timeout(
                    client.chat(**request), remaining, cancel_event=self.cancel_event,
                    cancel=close_request, deadline=self.deadline):
                try:
                    parts.append(chunk["message"]["content"] or "")
                except (KeyError, TypeError):
                    message = getattr(chunk, "message", None)
                    parts.append(getattr(message, "content", "") or "")
        except translate.MTCancelledError:
            raise JobCancelled("rolling minutes cancelled")
        except translate.MTTimeoutError as error:
            if not error.is_stall or time.monotonic() >= self.deadline:
                # Let the minutes retry ladder unwind when this job cannot run another call.
                raise OperationWatchdogTimeout("rolling minutes deadline") from error
            raise
        if self.cancel_event.is_set():
            raise JobCancelled("rolling minutes cancelled")
        return _Reply("".join(parts))


def live_client_factory(cancel_event, deadline):
    return _LiveClient(cancel_event, deadline)


def live_translator_factory(engine):
    """The live en->ko translator (the one captions use); tests replace it."""
    import doc_language
    import translate
    return translate.build_translator(engine, doc_language.translation_engine())


class _LiveTranslator:
    """The last rung of the Korean ladder in the meeting: the live translator,
    asked inside the same arbiter job. Each attempt waits for a caption gap.
    Stop can cancel the job even during a line."""

    def __init__(self, owner, cancel_event, deadline):
        self.owner, self.cancel_event, self.deadline = owner, cancel_event, deadline
        self.interrupted = None

    def _wait_for_gap(self):
        if self.interrupted is not None:
            raise self.interrupted
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise JobCancelled("rolling minutes cancelled")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("rolling minutes deadline")
        try:
            waited = rolling_call_boundary()
        except JobCancelled as error:
            # Document rendering converts translation exceptions to blank lines.
            # Keep the cancellation so the chunk can resume without losing them.
            self.interrupted = error
            raise
        self.deadline += waited
        self.owner._deadline += waited
        return waited

    def translate(self, text, direction):
        self._wait_for_gap()
        return self.owner._live_translator().translate(
            text, direction, cancel_event=self.cancel_event, deadline=self.deadline,
            before_retry=self._wait_for_gap)


# -- rows, chunks ----------------------------------------------------------------

def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds or 0))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def _english_side(row: dict) -> str:
    """The text the minutes model reads: what minutes.build_minutes_source
    shows -- the English that was spoken, or the English translation of
    Korean speech (the original only when there is none)."""
    text = row["original"]
    if row["lang"] == "ko" and (row.get("translation") or "").strip():
        text = row["translation"]
    return text


def _usable(row: dict) -> bool:
    """Same filter as build_minutes_source: no unclear or empty row is quoted."""
    return not row.get("unclear") and _english_side(row).strip() not in _m()._EMPTY_ROW_TEXT


def _body(rows: list[dict]) -> str:
    return "\n".join(
        f"L{r['id']} | {r['speaker']} | {r['lang']} | {_english_side(r)}"
        for r in rows if _usable(r))


def _entry(row: dict) -> dict:
    """The parse_transcript entry shape the rest of the minutes code reads."""
    entry = {"ts": row.get("ts") or _clock(row.get("start") or 0), "speaker": row["speaker"],
             "lang": row["lang"], "original": row["original"],
             "translation": row.get("translation") or "", "line_id": row["id"] - 1}
    if row.get("unclear"):
        entry["unclear"] = True
    return entry


def _take(rows: list[dict], *, final: bool, chars=CHUNK_CHARS, seconds=CHUNK_SECONDS) -> list[dict]:
    """The rows of the next closed chunk: they close at `chars` characters or
    `seconds` of meeting time. The remainder closes only when `final`."""
    taken, size = [], 0
    for row in rows:
        taken.append(row)
        size += len(row["original"]) + 12
        if size >= chars or ((row.get("end") or 0) - (taken[0].get("start") or 0)) >= seconds:
            return taken
    return taken if final else []


# -- applying the reconcile plan --------------------------------------------------

def _first_line(bullet: dict) -> int:
    ids = bullet["point"].get("source_line_ids") or []
    return min(ids) if ids else 10 ** 9


def _topic_for_title(stage: dict, title: str, cap: int) -> str:
    """The topic that already carries this title, else a new one; at the cap
    the topic with the most words in common (then the smallest) takes it."""
    m = _m()
    key = m._title_key(title)
    for tid, topic in stage["topics"].items():
        if key and m._title_key(topic["title"]) == key:
            return tid
    if len(stage["topics"]) >= cap:
        words = set(key.split())
        sizes = Counter(b["topic"] for b in stage["bullets"].values())
        return max(stage["topics"], key=lambda t: (
            len(words & set(m._title_key(stage["topics"][t]["title"]).split())), -sizes[t]))
    return _new_topic(stage, title)


def _new_topic(stage: dict, title: str, title_ko: str = "") -> str:
    tid = f"t{stage['next_topic']}"
    stage["next_topic"] += 1
    stage["topics"][tid] = {"title": title, "title_ko": title_ko}
    return tid


def _spill(stage: dict, new_set: set[str], cap: int, limit: int) -> None:
    """A topic holds at most `limit` bullets. The new bullets that do not fit
    open a sibling topic (named like their own extraction headline when that is
    a different subject, else "<title> (2)"), `limit` at a time; at the topic
    cap they stay where they are."""
    m = _m()
    bullets = stage["bullets"]
    for tid in list(stage["topics"]):
        members = sorted((b for b, v in bullets.items() if v["topic"] == tid), key=lambda b: int(b[1:]))
        fresh = [b for b in members if b in new_set]
        overflow = fresh[max(0, limit - (len(members) - len(fresh))):]
        sibling, count = None, 0
        for bid in overflow:
            if sibling is None or count >= limit:
                if len(stage["topics"]) >= cap:
                    break
                taken = {m._title_key(t["title"]) for t in stage["topics"].values()}
                base = stage["topics"][tid]["title"]
                title = bullets[bid]["headline"]
                n = 2
                while m._title_key(title) in taken:
                    title, n = f"{base} ({n})", n + 1
                sibling, count = _new_topic(stage, title), 0
            bullets[bid]["topic"] = sibling
            count += 1


def _may_drop(bullet: dict) -> bool:
    """A bullet the model may set aside: never one holding a number or a date."""
    return not re.search(r"\d", str(bullet["point"].get("text") or ""))


def _drop_unwanted(stage: dict, wanted, ids: list[str]) -> None:
    """Remove the bullets of `ids` the model listed in `wanted` (repeats, one-off
    remarks, speech-recognition nonsense): at most half of them, never one with
    a number. Older bullets are never dropped here."""
    if not isinstance(wanted, list):
        return
    bullets = stage["bullets"]
    pool = set(ids)
    chosen = []
    for item in wanted:
        bid = str(item).strip().lower()
        if bid in pool and bid in bullets and bid not in chosen and _may_drop(bullets[bid]):
            chosen.append(bid)
    for bid in chosen[:(len(ids) + 1) // 2]:
        del bullets[bid]


def apply_plan(stage: dict, plan: dict, new_ids: list[str], *, cap: int = _HARD_TOPIC_CAP,
               limit: int = MAX_BULLETS_PER_TOPIC) -> None:
    """Apply the reconcile answer to `stage` (bullets, topics, next_topic).

    Unknown ids are ignored; a new bullet nobody filed goes under a topic
    named like its own extraction headline; a topic never ends with more than
    `limit` bullets (the new overflow opens a sibling topic). An older bullet is removed only
    when a bullet of this batch supersedes it and it is EARLIER in the meeting
    than that bullet. Bullet text is never touched."""
    m = _m()
    bullets = stage["bullets"]
    _drop_unwanted(stage, plan.get("drop"), new_ids)
    new_ids = [b for b in new_ids if b in bullets]
    new_set = set(new_ids)
    wanted: dict[str, str] = {}
    assign = plan.get("assign")
    for item in assign if isinstance(assign, list) else []:
        if isinstance(item, dict):
            bid = str(item.get("bullet", "")).strip().lower()
            if bid in new_set and bid not in wanted:
                wanted[bid] = str(item.get("topic", "")).strip()
    for bid in new_ids:
        bullet = bullets[bid]
        target = wanted.get(bid, "")
        tid = target.lower() if target.lower() in stage["topics"] else None
        if tid is None and target.lower().startswith("new:"):
            title = m._clean_generated_text(target[4:]) or bullet["headline"]
            tid = _topic_for_title(stage, title, cap)
        if tid is None:
            tid = _topic_for_title(stage, bullet["headline"], cap)
        bullet["topic"] = tid
    supersedes = plan.get("supersedes")
    for item in supersedes if isinstance(supersedes, list) else []:
        if not isinstance(item, dict):
            continue
        new = str(item.get("new", "")).strip().lower()
        old = str(item.get("old", "")).strip().lower()
        if (new in new_set and new in bullets and old in bullets and old != new
                and _first_line(bullets[old]) < _first_line(bullets[new])):
            del bullets[old]
    used = {b["topic"] for b in bullets.values()}
    for tid in [t for t in stage["topics"] if t not in used]:
        del stage["topics"][tid]
    _spill(stage, {b for b in new_ids if b in bullets}, cap, limit)


def _parse_plan(raw: str) -> dict | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if (not isinstance(parsed, dict) or not isinstance(parsed.get("assign"), list)
            or not isinstance(parsed.get("supersedes"), list)):
        return None
    return parsed


def _parse_screen(raw: str) -> dict | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("lines"), list):
        return None
    return parsed


def _parse_regroup(raw: str) -> dict | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("topics"), list):
        return None
    return parsed


class RollingMinutes:
    """One meeting's rolling minutes: rows, committed chunks, bullets, topics."""

    def __init__(self, session_id: str, session_dir: str, *, client_factory=None,
                 clock=time.monotonic):
        import rolling_summary_wiring as wiring
        self._wiring = wiring
        self.session_id = session_id
        self.session_dir = str(session_dir)
        self._client_factory = client_factory
        self.clock = clock
        self.rows: list[dict] = []
        self._by_uid: dict[str, dict] = {}
        self.closed_upto = 0          # id of the last row of the last committed chunk
        self.chunks: list[dict] = []
        self.bullets: dict[str, dict] = {}
        self.topics: dict[str, dict] = {}
        self.next_bullet = 1
        self.next_topic = 1
        self.meeting_title = ""
        self.meeting_title_ko = ""
        self._regrouped_next = 1      # next_bullet when the last regroup was tried
        self.dropped_bullets = 0      # bullets no Korean could be written for, left out of both languages
        self.skipped_ids: set[int] = set()   # rows of chunks given up in the meeting; the post-Stop job extracts them
        self.korean_rejects: Counter = Counter()
        self.at_stop = False          # Stop's own tail: no extra model call there
        self.final_mode = False       # post-Stop: the job saves what it added and builds its own translator
        self.dirty = False
        self.stats = {"tail_chars": 0, "reconcile": 0.0, "korean": 0.0}
        self._extract_cache: dict[str, dict] = {}
        self._plan_cache: dict[str, tuple] = {}   # chunk digest -> the filed bullets, before their Korean
        self._attempt_digest = None
        self.gap = wiring.Gap("minutes", session_id, clock)
        self._engine = None
        self._translator = None
        self._lock = threading.RLock()
        self._busy = threading.Lock()      # never more than one chunk at a time
        self._closed = threading.Event()
        self._cancel = threading.Event()
        self._deadline = 0.0
        self._worker_running = False
        self.failures = 0
        self.delays = 0
        self.retry_at = 0.0
        self._failing_head = None     # first row of the chunk that keeps failing...
        self._head_failures = 0       # ...and how many times in a row
        self._last_feed = clock()     # when the last new final arrived
        self._skipped_failures = 0    # failed retries of the set-aside rows since the last success

    # -- persistence -------------------------------------------------------------
    @property
    def path(self) -> str:
        return os.path.join(self.session_dir, FILE_NAME)

    def state_dict(self) -> dict:
        with self._lock:
            return {
                "version": _STATE_VERSION,
                "prompt_digest": _m().minutes_resources.prompt_digest(),
                "closed_upto": self.closed_upto,
                "rows": [r for r in self.rows if r["id"] <= self.closed_upto],
                "chunks": self.chunks,
                "bullets": self.bullets, "topics": self.topics,
                "next_bullet": self.next_bullet, "next_topic": self.next_topic,
                "meeting_title": self.meeting_title, "meeting_title_ko": self.meeting_title_ko,
                "dropped_bullets": self.dropped_bullets,
                "skipped_ids": sorted(self.skipped_ids),
            }

    def _save(self) -> None:
        payload = json.dumps(self.state_dict(), ensure_ascii=False).encode("utf-8")
        os.makedirs(self.session_dir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.session_dir, prefix=".rolling_minutes_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            directory = os.open(self.session_dir, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            pass

    @classmethod
    def load(cls, session_dir: str) -> "RollingMinutes | None":
        """The saved state, or None when it is missing, unreadable, from other
        prompts than today's, or not shaped as written."""
        path = os.path.join(str(session_dir), FILE_NAME)
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                                 | getattr(os, "O_NONBLOCK", 0))
            with os.fdopen(descriptor, "rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_STATE_BYTES:
                    return None
                data = json.loads(handle.read(_MAX_STATE_BYTES + 1).decode("utf-8"))
            if (not isinstance(data, dict) or data.get("version") != _STATE_VERSION
                    or data.get("prompt_digest") != _m().minutes_resources.prompt_digest()):
                return None
            state = cls(os.path.basename(os.path.normpath(str(session_dir))), str(session_dir))
            state.rows = [dict(r) for r in data["rows"]]
            for row in state.rows:
                if not (isinstance(row["id"], int) and isinstance(row["original"], str)
                        and isinstance(row["speaker"], str) and row["lang"] in ("ko", "en")):
                    return None
                state._by_uid[str(row["uid"])] = row
            state.closed_upto = int(data["closed_upto"])
            state.chunks = list(data["chunks"])
            state.bullets = dict(data["bullets"])
            state.topics = dict(data["topics"])
            state.next_bullet, state.next_topic = int(data["next_bullet"]), int(data["next_topic"])
            state.meeting_title = str(data.get("meeting_title") or "")
            state.meeting_title_ko = str(data.get("meeting_title_ko") or "")
            state.dropped_bullets = int(data.get("dropped_bullets") or 0)
            state.skipped_ids = {int(i) for i in data.get("skipped_ids") or []}
            for bullet in state.bullets.values():
                if (bullet["topic"] not in state.topics
                        or not isinstance(bullet["point"].get("text"), str)
                        or not isinstance(bullet["point"].get("source_line_ids"), list)):
                    return None
            return state
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def save_if_changed(self) -> None:
        """Post-Stop: keep what the job added, so a refresh run never repeats it."""
        if self.dirty:
            self._save()
            self.dirty = False

    # -- feed ----------------------------------------------------------------------
    def feed(self, *, uid, speaker, lang, text, translation, channel="mic", start=0.0, end=0.0) -> None:
        """One committed final. A final fed while its translation was pending
        takes the translation when it arrives, until its chunk closes."""
        with self._lock:
            key = str(uid)
            known = self._by_uid.get(key)
            if self._closed.is_set():
                return
            if known is not None:
                if (known["id"] > self.closed_upto and not known["translation"]
                        and (translation or "").strip()):
                    known["translation"] = translation
                return
            self._last_feed = self.clock()
            self._skipped_failures = 0
            row = {"id": len(self.rows) + 1, "uid": key, "speaker": str(speaker or ""),
                   "lang": lang if lang in ("ko", "en") else "en",
                   "original": (text or "").strip(), "translation": (translation or "").strip(),
                   "channel": channel, "start": float(start or 0.0),
                   "end": float(end or start or 0.0)}
            self.rows.append(row)
            self._by_uid[key] = row

    def _pending(self) -> list[dict]:
        return [r for r in self.rows if r["id"] > self.closed_upto]

    def unprocessed_rows(self) -> int:
        """Usable rows the saved minutes do not hold yet: waiting for their chunk, or set aside."""
        with self._lock:
            return sum(1 for r in self.rows
                       if (r["id"] > self.closed_upto or r["id"] in self.skipped_ids) and _usable(r))

    def _size(self) -> dict:
        """The chunk size now: whole normally, a share of it while starved."""
        # Give the first live extraction time to finish screening and Korean
        # before Stop. Keep later batches and the Stop tail at normal size.
        chars = CHUNK_CHARS if self.closed_upto or self.at_stop or self.final_mode else CHUNK_CHARS // 2
        return {"chars": int(chars * self.gap.slice),
                "seconds": CHUNK_SECONDS * self.gap.slice}

    def meeting_idle(self) -> bool:
        """No new final for IDLE_FLUSH_SECONDS: nothing more will fill a chunk."""
        return self.clock() - self._last_feed >= self._wiring.IDLE_FLUSH_SECONDS

    def has_work(self) -> bool:
        """Rows not yet in a committed chunk, or set aside after failures."""
        with self._lock:
            return bool(self._pending()) or bool(self.skipped_ids)

    def ready(self) -> bool:
        with self._lock:
            idle = self.meeting_idle()
            return (bool(_take(self._pending(), final=idle, **self._size()))
                    or (idle and bool(self.skipped_ids)
                        and self._skipped_failures < MAX_CHUNK_FAILURES))

    # -- one chunk -------------------------------------------------------------------
    def _client(self, cancel_event, deadline):
        factory = self._client_factory or live_client_factory
        return _GapClient(factory(cancel_event, deadline), self)

    @staticmethod
    def _check(cancel_event) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("rolling minutes cancelled")

    def _timed(self, key: str, call, *args, **kwargs):
        started = time.monotonic()
        try:
            return call(*args, **kwargs)
        finally:
            self.stats[key] = self.stats.get(key, 0.0) + time.monotonic() - started

    def _process_next(self, *, final: bool, cancel_event, chars=CHUNK_CHARS,
                      seconds=CHUNK_SECONDS) -> bool:
        with self._lock:
            rows = _take(self._pending(), final=final, chars=chars, seconds=seconds)
            if not rows and final:
                # Quiet and nothing new to close: try again the rows a chunk
                # gave up on (their bullets file in their own place in the meeting).
                rows = _take([r for r in self.rows if r["id"] in self.skipped_ids],
                             final=True, chars=chars, seconds=seconds)
        if not rows:
            return False
        try:
            self._process_chunk(rows, self._client(cancel_event, self._deadline), cancel_event)
        except OperationWatchdogTimeout as error:
            # Keep the worker's existing failure backoff for a chunk that outran its budget.
            raise TimeoutError(str(error)) from error
        return True

    def _closing_topic_before_korean(self, stage, new_ids, title, rows,
                                     closing_source, next_bullet):
        """Return a replacement only where final publication restores this topic.

        Source rows, positional citation IDs, chunk receipts and the plan cache are untouched. Canonical points retain their actual source IDs.
        """
        if (closing_source is None or not self.final_mode or self.at_stop
                or self.bullets or self.dropped_bullets or self.skipped_ids
                or len(stage["topics"]) != 1
                or set(stage["bullets"]) != set(new_ids)
                or any(b.get("oi") for b in stage["bullets"].values())):
            return None
        source_map, final_line_id, utterances = closing_source
        ids = list(range(1, len(self.rows) + 1))
        if (list(source_map) != ids or [row["id"] for row in self.rows] != ids
                or rows[-1]["id"] != len(self.rows)
                or any(source_map[i].get("line_id") != i - 1
                       or self._source_row(source_map[i]) != self._source_row(row)
                       for i, row in enumerate(self.rows, 1))):
            return None

        m = _m()
        tid, topic = next(iter(stage["topics"].items()))
        probe = {"meeting_title": title, "topics": [{
            "headline": topic["title"],
            "points": [copy.deepcopy(stage["bullets"][bid]["point"])
                       for bid in new_ids]}]}
        checked = m.polish_minutes(m.validate_citations(probe, source_map), source_map)
        if checked["topics"] != probe["topics"]:
            return None
        if not m._restore_closing_brief(
                checked, source_map, final_line_id=final_line_id,
                utterances=utterances, engine=self._terminology()):
            return None

        # The existing restorer refuses mixed earlier citations, subpoints and
        # tracked items. Its replacement therefore cannot discard another topic.
        restored = checked["topics"][0]
        if any(i < rows[0]["id"] for point in restored["points"]
               for i in point["source_line_ids"]):
            return None
        stage["topics"][tid] = {"title": restored["headline"],
                                 "title_ko": restored["headline_ko"]}
        stage["bullets"], replacement_ids = {}, []
        for point in restored["points"]:
            bid = f"b{next_bullet}"
            next_bullet += 1
            stage["bullets"][bid] = {
                "topic": tid, "headline": restored["headline"],
                "point": point, "oi": None}
            replacement_ids.append(bid)
        return replacement_ids, next_bullet, source_map

    def _planned_closing_brief(self, stage, new_ids, title, rows, closing_source, next_bullet):
        """Skip advisory screening only if every possible survivor is replaced."""
        if closing_source is None or self.bullets:
            return None
        # The screen drops at most ceil(n/2) and never drops numeric points.
        # Without a survivor the final restorer would have no topic to replace.
        if len(new_ids) == 1 and _may_drop(stage["bullets"][new_ids[0]]):
            return None
        planned = copy.deepcopy(stage)
        apply_plan(planned, {"assign": [], "supersedes": []}, new_ids)
        restored = self._closing_topic_before_korean(
            planned, new_ids, title, rows, closing_source, next_bullet)
        if restored is not None:
            return planned, *restored
        return None

    def _process_chunk(self, rows: list[dict], client, cancel_event, *, persist=True,
                       closing_source=None) -> None:
        """Extract, reconcile and write Korean for one closed chunk; commit it
        only when every step succeeded. Raises on any failure, leaving the
        chunk unprocessed."""
        m = _m()
        body = _body(rows)
        digest = self._attempt_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        line_map = {r["id"]: _entry(r) for r in rows}
        stage = {"bullets": copy.deepcopy(self.bullets), "topics": copy.deepcopy(self.topics),
                 "next_topic": self.next_topic}
        next_bullet = self.next_bullet
        title, title_ko = self.meeting_title, self.meeting_title_ko
        new_ids: list[str] = []
        dropped = 0
        # A chunk a final cancelled after its bullets were filed resumes at the
        # Korean step: each model call then only has to fit one gap, not all three.
        resumed = self._plan_cache.get(digest)
        if resumed is not None:
            stage, new_ids, title, title_ko, next_bullet = copy.deepcopy(resumed)
        elif body:
            extracted = self._extract_cache.get(digest)
            if extracted is None:
                extract = m._extract_one if self.final_mode else self._extract_live
                result = self._timed("extract", extract, client, m.MINUTES_MODEL, body,
                                     temperature=0.0,
                                     **({"final_tail": True} if self.final_mode else {}))
                self._check(cancel_event)
                if result is None:
                    raise RuntimeError("rolling minutes extraction returned invalid JSON twice")
                explicit_empty = m._no_meeting_items(result)
                result = m._drop_model_korean(result)
                result = m.validate_citations(result, line_map, allow_empty=True)
                result = m.polish_minutes(result, line_map)   # owner-style bullets, before any Korean is written
                result["_explicit_empty"] = explicit_empty
                extracted = self._extract_cache[digest] = result
            if not title and extracted.get("topics"):   # a title from small talk names nothing
                title = str(extracted.get("meeting_title") or "").strip()
            for topic in extracted.get("topics") or []:
                oi = ([topic["open_item_number"], list(topic.get("open_item_source_line_ids") or [])]
                      if topic.get("open_item_number") is not None else None)
                for point in topic.get("points") or []:
                    bid = f"b{next_bullet}"
                    next_bullet += 1
                    stage["bullets"][bid] = {"topic": None, "headline": str(topic["headline"]),
                                             "point": copy.deepcopy(point), "oi": oi}
                    new_ids.append(bid)
        closing = None
        if new_ids and resumed is None and not self.at_stop:
            self._check(cancel_event)
            closing = self._planned_closing_brief(
                stage, new_ids, title, rows, closing_source, next_bullet)
            if closing is None:
                self._screen(client, stage, new_ids, cancel_event)
                new_ids = [b for b in new_ids if b in stage["bullets"]]
        if closing is not None:
            # Never cache unscreened bullets for a retry without this source.
            stage, new_ids, next_bullet, korean_map = closing
        elif new_ids:
            if resumed is None:
                if len(stage["bullets"]) > len(new_ids):   # earlier bullets exist: file and reconcile
                    plan = self._reconcile(client, stage, new_ids)
                    self._check(cancel_event)
                    if plan is None:
                        raise RuntimeError("rolling minutes reconcile returned no usable plan")
                else:
                    plan = {"assign": [], "supersedes": []}
                apply_plan(stage, plan, new_ids)
                new_ids = [b for b in new_ids if b in stage["bullets"]]
                self._plan_cache = {digest: copy.deepcopy(
                    (stage, new_ids, title, title_ko, next_bullet))}
            korean_map = line_map
            restored = self._closing_topic_before_korean(
                stage, new_ids, title, rows, closing_source, next_bullet)
            if restored is not None:
                new_ids, next_bullet, korean_map = restored
        if new_ids:
            title, title_ko, dropped = self._korean(
                stage, new_ids, title, title_ko, korean_map, client, cancel_event)
        with self._lock:
            self.bullets, self.topics = stage["bullets"], stage["topics"]
            self.next_topic, self.next_bullet = stage["next_topic"], next_bullet
            self.meeting_title, self.meeting_title_ko = title, title_ko
            self.dropped_bullets += dropped
            self.closed_upto = max(self.closed_upto, rows[-1]["id"])
            self.skipped_ids.difference_update(r["id"] for r in rows)
            self.dirty = self.final_mode   # the post-Stop job saves what it added
            # Count rejected points only when this chunk commits, including resumed plans.
            extraction = self._extract_cache.get(digest, {})
            uncited = extraction.get("points_dropped_uncited", 0)
            self.chunks.append({"hash": digest, "first": rows[0]["id"], "last": rows[-1]["id"],
                                "points_dropped_uncited": uncited,
                                "explicit_empty": extraction.get("_explicit_empty") is True})
            self._plan_cache.clear()
            if persist:
                try:
                    self._save()
                except OSError as error:   # the chunk is committed in memory; only crash safety is lost
                    print(f"[minutes] rolling state not saved: {error}", file=sys.stderr, flush=True)

    def _extract_live(self, client, model: str, body: str, *, temperature: float) -> dict | None:
        """Keep live prompt processing short while the model also serves captions.
        The first reply that does not parse gets one wider retry."""
        m = _m()
        fenced, open_delimiter, close_delimiter = m._fence(body)
        prompt = m.minutes_resources.live_extract_prompt().format(
            body=fenced, open_delimiter=open_delimiter, close_delimiter=close_delimiter)
        first = m._chat_json_call(client, model, prompt, temperature=temperature,
                                  max_reply_tokens=_EXTRACT_REPLY_TOKENS)
        if first is not None:
            return first
        # A timed-out call also returns None. A wider reply cannot fit a
        # spent job budget, so leave the chunk pending for its next turn.
        if self._deadline and time.monotonic() >= self._deadline:
            raise TimeoutError("rolling minutes deadline")
        return m._chat_json_call(client, model, prompt, temperature=0.0,
                                 max_reply_tokens=_EXTRACT_RETRY_TOKENS)

    def _screen(self, client, stage: dict, new_ids: list[str], cancel_event) -> None:
        """One short call per chunk, inside the meeting: for every new headline
        and bullet the model names the word that is least expected in it and
        says whether it belongs in a supplier meeting. Code acts only on a
        "does not belong" whose phrase really is in that line and is not a
        glossary term: the bullet goes (a headline that does not belong takes
        its new bullets), within the usual limits (never a bullet with a
        number, at most half). Advisory: no reply, no drop."""
        m = _m()
        bullets = stage["bullets"]
        heads = list(dict.fromkeys(bullets[b]["headline"] for b in new_ids))
        hid = {h: f"h{i + 1}" for i, h in enumerate(heads)}
        lines = {hid[h]: h for h in heads}
        lines.update({b: bullets[b]["point"]["text"] for b in new_ids})
        shown = "\n".join(f"{i}: {m._neutralize_transcript(t)}" for i, t in lines.items())
        request = self._terminology().protect_request(shown, "en-ko")
        known = {t.lower(): t for t in (*request.protected_map.values(),
                                        *(en for en, _ko in request.glossary_map.values()))}
        prompt = m.minutes_resources.screen_prompt(", ".join(sorted(known.values())[:24]) or "none", shown)
        budget = _SCREEN_TOKENS_PER_LINE * len(lines) + 24
        options = dict(temperature=0, schema=m.minutes_resources.screen_schema(),
                       parser=_parse_screen, max_reply_tokens=budget)
        resident = self.final_mode and m._fits_resident_context(prompt, budget)
        reply = self._timed(
            "screen", m._chat_json_call, client, m.MINUTES_MODEL, prompt,
            resident_reply_tokens=budget if resident else None, **options)
        if reply is None and resident:
            self._check(cancel_event)
            reply = self._timed("screen", m._chat_json_call, client, m.MINUTES_MODEL, prompt, **options)
        self._check(cancel_event)
        if reply is None:
            return
        listed: list[str] = []
        for item in reply["lines"]:
            if not isinstance(item, dict) or item.get("fits") is not False:
                continue
            line = str(item.get("id", "")).strip().lower()
            phrase = " ".join(str(item.get("phrase", "")).split()).lower()
            if line in lines and len(phrase) >= 3 and phrase in lines[line].lower() and phrase not in known:
                listed += [line] if line.startswith("b") else [
                    b for b in new_ids if hid[bullets[b]["headline"]] == line]
        _drop_unwanted(stage, listed, new_ids)

    def _reconcile(self, client, stage: dict, new_ids: list[str]) -> dict | None:
        m = _m()
        fresh = set(new_ids)
        by_topic: dict[str, list[str]] = {}
        for bid, bullet in stage["bullets"].items():
            if bid not in fresh and bullet["topic"] in stage["topics"]:
                by_topic.setdefault(bullet["topic"], []).append(bid)
        budget, blocks = _RECONCILE_LIST_TOKENS, {}
        # newest topics first keep their bullets; older ones are shown by title only
        for tid in sorted(stage["topics"], key=lambda t: -max(
                (int(b[1:]) for b in by_topic.get(t, ())), default=0)):
            lines = [f"{tid}: {m._neutralize_transcript(stage['topics'][tid]['title'])}"]
            full = lines + [f"  {b}: {m._neutralize_transcript(stage['bullets'][b]['point']['text'])}"
                            for b in by_topic.get(tid, ())]
            cost = m._estimated_tokens("\n".join(full))
            if cost <= budget:
                budget -= cost
                blocks[tid] = full
            else:
                blocks[tid] = lines
        topics = "\n".join("\n".join(blocks[t]) for t in sorted(blocks, key=lambda t: int(t[1:])))
        bullets = "\n".join(
            f"{b}: {m._neutralize_transcript(stage['bullets'][b]['point']['text'])}" for b in new_ids)
        entries = {r["id"]: _entry(r) for r in self.rows}
        max_topics = min(_HARD_TOPIC_CAP, max(6, m._target_topics(entries)))
        prompt = m.minutes_resources.reconcile_prompt(topics, bullets, max_topics=max_topics)
        for _attempt in range(2):
            plan = self._timed(
                "reconcile", m._chat_json_call, client, m.MINUTES_MODEL, prompt, temperature=0,
                schema=m.minutes_resources.reconcile_schema(), parser=_parse_plan,
                max_reply_tokens=_RECONCILE_REPLY_TOKENS)
            if plan is not None:
                return plan
        return None

    def _terminology(self):
        if self._engine is None:
            from terminology import TerminologyEngine
            self._engine = TerminologyEngine()
        return self._engine

    # -- Stop: regroup ------------------------------------------------------------------
    def _title_ko_ok(self, title: str, ko: str) -> bool:
        """The model's Korean title keeps what the terminology engine protects
        in the English one (protected terms as written, glossary terms in
        their Korean form), is Korean, and carries no speaker label."""
        m = _m()
        ko = str(ko or "").strip().rstrip(".")
        if not ko or not m._has_hangul(ko) or m.has_speaker_label(ko):
            return False
        request = m._pin_korean_forms(self._terminology().protect_request(title, "en-ko"))
        required = [t for t in request.protected_map.values() if not m._optional_in_korean(t)]
        required += [ko_term for _en, ko_term in request.glossary_map.values()]
        return all(term in ko for term in required)

    def _regroup_plan(self, client, cancel_event):
        """The validated regroup: ([(title, title_ko, [bullet ids])] in meeting
        order, [ids set aside]), or None when the reply is not a grouping of
        every bullet exactly once (the current grouping then stands). A bullet
        is set aside only when the model listed it, it holds no number, and no
        more than a sixth of the bullets are."""
        m = _m()
        with self._lock:
            order = sorted(self.bullets, key=lambda b: (_first_line(self.bullets[b]), int(b[1:])))
            labels = []
            for bid in order:
                bullet = self.bullets[bid]
                words = " ".join(str(bullet["point"]["text"]).split()[:7])
                labels.append(f"{bid}: {m._neutralize_transcript(words)} | "
                              f"{m._neutralize_transcript(str(bullet['headline']))}")
            entries = {r["id"]: _entry(r) for r in self.rows}
        max_topics = min(_HARD_TOPIC_CAP, max(3, m._target_topics(entries)))
        prompt = m.minutes_resources.regroup_prompt("\n".join(labels), max_topics=max_topics)
        reply = self._timed(
            "regroup", m._chat_json_call, client, m.MINUTES_MODEL, prompt, temperature=0,
            schema=m.minutes_resources.regroup_schema(), parser=_parse_regroup,
            max_reply_tokens=92 + 4 * len(order) + 20 * max_topics + 3 * max(1, len(order) // 6))
        self._check(cancel_event)
        if reply is None:
            return None
        plan, seen, keys = [], [], set()
        aside = [str(b).strip().lower() for b in reply.get("drop") or []] if isinstance(reply.get("drop"), list) else []
        aside = [b for b in dict.fromkeys(aside) if b in self.bullets and _may_drop(self.bullets[b])]
        aside = aside[:max(1, len(order) // 6)]
        for item in reply["topics"]:
            if not isinstance(item, dict) or not isinstance(item.get("bullets"), list):
                return None
            title = m._clean_generated_text(item.get("title")).rstrip(".")
            title = title[:1].upper() + title[1:]
            ids = [str(b).strip().lower() for b in item["bullets"]]
            key = m._title_key(title)
            if not title or not ids or not key or key in keys or m.has_speaker_label(title):
                return None
            keys.add(key)
            seen += ids
            title_ko = item.get("title_ko")   # optional: the Korean ladder writes it when absent or unfaithful
            plan.append((title, m._clean_generated_text(title_ko).rstrip(".") if isinstance(title_ko, str) else "", ids))
        aside = [b for b in aside if b not in seen]
        if sorted(seen + aside) != sorted(order):
            return None   # a bullet missing, repeated or unknown: the grouping stands
        plan.sort(key=lambda t: min((order.index(b) for b in t[2])))
        return plan, aside

    def regroup(self, cancel_event=None, stop_end: float | None = None) -> bool:
        """Stop: one ids-only call over the bullets' headlines that groups them
        by subject again. Code validates it (every bullet exactly once, titles
        distinct, Korean titles faithful to the terminology engine, a topic at
        most MAX_BULLETS_PER_TOPIC bullets, at most _HARD_TOPIC_CAP topics);
        anything short of that keeps the current grouping. Returns True when
        the new grouping was adopted. `stop_end` (monotonic) ends the Stop
        budget: the call stops KOREAN_RESERVE_SECONDS earlier so the Korean
        titles always have time."""
        m = _m()
        if len(self.bullets) < REGROUP_MIN_BULLETS:
            return False
        stop_end = stop_end or time.monotonic() + 3 * KOREAN_RESERVE_SECONDS
        client = self._client(cancel_event, stop_end - KOREAN_RESERVE_SECONDS)
        planned = self._regroup_plan(client, cancel_event)
        if planned is None:
            return False
        plan, aside = planned
        groups: list[tuple[str, str, list[str]]] = []   # a topic over the limit splits into siblings
        for title, title_ko, ids in plan:
            for part, start in enumerate(range(0, len(ids), MAX_BULLETS_PER_TOPIC)):
                suffix = f" ({part + 1})" if part else ""
                groups.append((title + suffix, f"{title_ko}{suffix}" if title_ko else "",
                               ids[start:start + MAX_BULLETS_PER_TOPIC]))
        if len(groups) > _HARD_TOPIC_CAP:
            return False
        unwritten = [i for i, g in enumerate(groups) if not g[1] or not self._title_ko_ok(g[0], g[1])]
        if unwritten:   # the Korean ladder writes these titles (protect -> translate -> restore)
            mini = {"meeting_title": "", "meeting_title_ko": "회의",
                    "topics": [{"headline": groups[i][0], "headline_ko": "", "points": []}
                               for i in unwritten]}
            self._deadline = stop_end
            client = self._client(cancel_event, stop_end)
            translator = None if self.final_mode else _LiveTranslator(self, cancel_event, stop_end)
            self._timed("korean", m.add_korean_twins, mini, {}, client=client,
                        model=m.MINUTES_MODEL, engine=self._terminology(), translator=translator,
                        max_reply_tokens=None if self.final_mode else _KOREAN_REPLY_TOKENS)
            self._check(cancel_event)
            for i, entry in zip(unwritten, mini["topics"]):
                if not entry.get("headline_ko"):
                    return False
                groups[i] = (groups[i][0], entry["headline_ko"], groups[i][2])
        with self._lock:
            topics, next_topic = {}, self.next_topic
            for bid in aside:
                self.bullets.pop(bid, None)
            for title, title_ko, ids in groups:
                tid = f"t{next_topic}"
                next_topic += 1
                topics[tid] = {"title": title, "title_ko": title_ko}
                for bid in ids:
                    self.bullets[bid]["topic"] = tid
            self.topics, self.next_topic = topics, next_topic
            self.dirty = self.final_mode
            try:
                self._save()
            except OSError as error:
                print(f"[minutes] rolling state not saved: {error}", file=sys.stderr, flush=True)
        return True

    def _regroup_in_meeting(self, cancel_event) -> None:
        """In the gap job that just committed a chunk: regroup once enough new
        bullets have come in, so Stop finds the minutes already grouped by
        subject. The chunk is committed; a failure here costs nothing."""
        if (self.next_bullet - self._regrouped_next < REGROUP_EVERY
                or len(self.bullets) < REGROUP_MIN_BULLETS):
            return
        if 80 + 4 * len(self.bullets) + 10 * _HARD_TOPIC_CAP > _REGROUP_LIVE_REPLY_TOKENS:
            return   # one call that long would run beside captions for ~10 s: Stop regroups (its own budget)
        self._regrouped_next = self.next_bullet
        try:
            self.regroup(cancel_event, self._deadline or time.monotonic() + CHUNK_LLM_SECONDS)
        except OperationWatchdogTimeout as error:
            print(f"[minutes] rolling regroup skipped: {error}", file=sys.stderr, flush=True)
        except JobCancelled:
            raise
        except Exception as error:
            print(f"[minutes] rolling regroup skipped: {error}", file=sys.stderr, flush=True)

    def _regroup_at_stop(self, execute, started: float) -> None:
        """Never raises and never overruns the Stop budget: it starts only with
        room left and its own deadline; any failure keeps the grouping."""
        stop_end = started + STOP_BUDGET_SECONDS
        reply_tokens = 80 + 4 * len(self.bullets) + 20 * _HARD_TOPIC_CAP // 2
        needed = reply_tokens / REGROUP_TOKENS_PER_SECOND + KOREAN_RESERVE_SECONDS
        if (self.next_bullet <= self._regrouped_next or len(self.bullets) < REGROUP_MIN_BULLETS
                or stop_end - time.monotonic() < needed):
            return   # nothing new since the last regroup, or no room: the grouping stands
        self._regrouped_next = self.next_bullet
        self._deadline = stop_end

        def operation(cancel_event):
            self._cancel = cancel_event
            return self.regroup(cancel_event, stop_end)

        try:
            execute(operation)
        except Exception as error:
            print(f"[minutes] rolling regroup skipped: {error}", file=sys.stderr, flush=True)

    def _live_translator(self):
        if self._translator is None:
            self._translator = live_translator_factory(self._engine)
        return self._translator

    def _korean(self, stage, new_ids, title, title_ko, line_map, client, cancel_event):
        """Korean twins for the chunk's new bullets, its new topic titles and
        (until it has one) the meeting title: one small batched call, then the
        ladder minutes.add_korean_twins always uses (asked again, asked alone,
        the live translator). A bullet no rung can write is left out of both
        languages and counted; a Korean failure never fails the chunk.
        Returns (title, title_ko, dropped)."""
        m = _m()
        by_topic: dict[str, list[str]] = {}
        for bid in new_ids:
            by_topic.setdefault(stage["bullets"][bid]["topic"], []).append(bid)
        mini: dict = {"topics": []}
        if title and not title_ko:
            mini["meeting_title"] = title
        else:   # nothing to ask: the Korean title is kept (or the fallback pair is built later)
            mini["meeting_title"], mini["meeting_title_ko"] = "", title_ko or "회의"
        asked = []
        for tid in sorted(by_topic, key=lambda t: int(t[1:])):
            topic = stage["topics"][tid]
            entry = {"headline": "" if topic["title_ko"] else topic["title"],
                     "headline_ko": topic["title_ko"],
                     "points": [stage["bullets"][b]["point"] for b in by_topic[tid]]}
            mini["topics"].append(entry)
            asked.append((tid, entry))
        self._terminology()
        translator = None if self.final_mode else _LiveTranslator(
            self, cancel_event, self._deadline or time.monotonic() + CHUNK_LLM_SECONDS)
        before = Counter(m.KOREAN_REJECTS)
        try:
            self._timed("korean", m.add_korean_twins, mini, line_map, client=client,
                        model=m.MINUTES_MODEL, engine=self._engine, translator=translator,
                        max_reply_tokens=None if self.final_mode else _KOREAN_REPLY_TOKENS)
            if translator is not None and translator.interrupted is not None:
                raise translator.interrupted
        finally:
            interrupted = translator is not None and translator.interrupted is not None
            ran_out = interrupted or (cancel_event is not None and cancel_event.is_set()) or (
                not self.final_mode and bool(self._deadline)
                and time.monotonic() >= self._deadline)
            if not ran_out:   # a call cut off by the job's own clock is not a refusal
                self.korean_rejects.update(m.KOREAN_REJECTS - before)
        self._check(cancel_event)
        # No Korean for any line at all leaves the mini document untouched; the
        # bullets are then all unpaired. Otherwise the unpaired ones were removed.
        kept = set() if mini.get("_korean_unavailable") else {
            id(p) for t in mini["topics"] for p in t["points"]}
        if ran_out and any(id(stage["bullets"][b]["point"]) not in kept for b in new_ids):
            # The clock, not the model, left lines without Korean: keep the
            # chunk unprocessed (its plan is cached) rather than drop them.
            raise TimeoutError("rolling minutes Korean ran out of time")
        dropped = 0
        for bid in new_ids:
            if id(stage["bullets"][bid]["point"]) not in kept:
                del stage["bullets"][bid]
                dropped += 1
        alive = {id(t) for t in mini["topics"]} if kept else set()
        for tid, entry in asked:
            if id(entry) in alive and entry["headline_ko"]:
                stage["topics"][tid]["title_ko"] = entry["headline_ko"]
        used = {b["topic"] for b in stage["bullets"].values()}
        for tid in [t for t in stage["topics"] if t not in used]:
            del stage["topics"][tid]
        if title and not title_ko and mini.get("meeting_title") == title and mini.get("meeting_title_ko"):
            title_ko = mini["meeting_title_ko"]
        return title, title_ko, dropped

    # -- in-meeting worker -------------------------------------------------------------
    def _spawn(self, fn) -> None:
        threading.Thread(target=fn, daemon=True, name="rolling-minutes").start()

    def step(self, execute, quiet) -> str:
        """Try one chunk: idle | wait | ok | cancelled | failed."""
        if self._closed.is_set():
            self.gap.idle()
            return "idle"
        if not self.ready():
            self.gap.idle()
            # Rows are waiting for the chunk to fill or for the meeting to go
            # quiet: keep the worker alive so the idle flush can close them.
            return "wait" if self.has_work() else "idle"
        self.gap.want()
        if self.clock() < self.retry_at:
            self.gap.count("backoff")
            return "wait"
        if not self.gap.quiet(quiet):
            self.gap.count("not_quiet")
            return "wait"
        if not self._busy.acquire(blocking=False):
            return "wait"
        seen = {"cancelled": False}

        def operation(cancel_event):
            self._cancel = cancel_event
            # The model budget starts when the job is admitted, not when it
            # was queued behind the other workers.
            self._deadline = time.monotonic() + CHUNK_LLM_SECONDS
            try:
                done = self._process_next(final=self.meeting_idle(), cancel_event=cancel_event,
                                          **self._size())
                if done:
                    self._regroup_in_meeting(cancel_event)
                return done
            finally:
                seen["cancelled"] = cancel_event.is_set()

        def cancelled() -> str:
            # A bullet filing or Korean step already saved is resumed, not redone.
            self.gap.cancelled(keep_size=self._attempt_digest in self._plan_cache
                               or self._attempt_digest in self._extract_cache)
            self.retry_at = self.clock() + self.gap.retry_after(self._wiring.QUIET_RETRY_SECONDS)
            return "cancelled"

        try:
            self._deadline = time.monotonic() + CHUNK_LLM_SECONDS
            try:
                done = self.gap.run(execute, operation)
            except JobCancelled:
                return cancelled()
            except JobDeferred as error:   # not admitted: try again soon, no growing backoff
                self.gap.deferred(error)
                self.retry_at = self.clock() + self._wiring.QUIET_RETRY_SECONDS
                return "cancelled"
            except Exception as error:
                self.gap.count("failed")
                self.gap.count("failed." + type(error).__name__)
                print(f"[minutes] rolling chunk failed: {error}", file=sys.stderr, flush=True)
                return self._failed()
            if done:
                self.failures = self.delays = self._skipped_failures = 0
                self.retry_at = 0.0
                self.gap.finished()
                return "ok"
            if seen["cancelled"]:
                return cancelled()
            return self._failed()
        finally:
            self._busy.release()

    def _failed(self) -> str:
        backoff = self._wiring.FAILURE_BACKOFF_SECONDS
        delay = backoff[min(self.delays, len(backoff) - 1)]
        self.delays += 1
        self.failures += 1
        self.retry_at = self.clock() + delay
        if not self._pending() and self.skipped_ids:
            self._skipped_failures += 1   # a set-aside chunk failed again: a few tries, then wait for Stop
        self._give_up_on_a_chunk_that_keeps_failing()
        return "failed"

    def _give_up_on_a_chunk_that_keeps_failing(self) -> None:
        """One bad chunk must not starve the meeting: after MAX_CHUNK_FAILURES
        failures in a row it is set aside (its rows are remembered) and the
        rolling goes on with the next one. The post-Stop job extracts the
        set-aside rows, in their place in the meeting."""
        with self._lock:
            pending = self._pending()
            head = pending[0]["id"] if pending else None
            if head != self._failing_head:
                self._failing_head, self._head_failures = head, 0
            self._head_failures += 1
            rows = (_take(pending, final=False, **self._size())
                    if self._head_failures >= MAX_CHUNK_FAILURES else [])
            if not rows:
                return
            self.skipped_ids.update(r["id"] for r in rows)
            self.closed_upto = rows[-1]["id"]
            self._failing_head, self._head_failures = None, 0
            self.delays = 0
            self.retry_at = self.clock() + self._wiring.QUIET_RETRY_SECONDS
            try:
                self._save()
            except OSError as error:
                print(f"[minutes] rolling state not saved: {error}", file=sys.stderr, flush=True)
        print(f"[minutes] rolling chunk of {len(rows)} rows skipped after {MAX_CHUNK_FAILURES} "
              "failures; the post-Stop job will extract it", file=sys.stderr, flush=True)

    def kick(self, execute, quiet) -> None:
        """Start the worker if a chunk is ready and none is running."""
        with self._lock:
            if self._closed.is_set() or self._worker_running or not self.has_work():
                return
            self._worker_running = True
        self._spawn(lambda: self._loop(execute, quiet))

    def _loop(self, execute, quiet) -> None:
        try:
            while not self._closed.is_set():
                try:
                    outcome = self.step(execute, quiet)
                except Exception as error:   # a worker that dies is not restarted while nobody speaks
                    print(f"[minutes] worker step failed: {error}", file=sys.stderr, flush=True)
                    outcome = "failed"
                with self._lock:
                    if outcome == "idle":
                        self._worker_running = False
                        return
                self._closed.wait(0.05 if outcome == "ok" else self._wiring.POLL_SECONDS)
        finally:
            with self._lock:
                self._worker_running = False

    def close(self) -> None:
        """No more chunks; stop the one in flight at its next stream chunk."""
        self._closed.set()
        self._cancel.set()

    # -- Stop ----------------------------------------------------------------------------
    def finish(self, execute) -> dict:
        """Extract only the unprocessed tail, chunk by chunk, under one
        deadline; on any failure the saved state stands and the post-Stop job
        finishes the rest. Never raises."""
        started = time.monotonic()
        self.stats = {"tail_chars": sum(len(r["original"]) for r in self._pending()),
                      "reconcile": 0.0, "korean": 0.0, "regroup": 0.0}
        complete = False
        if self._busy.acquire(timeout=5.0):
            self.at_stop = True
            try:
                deadline = None

                def operation(cancel_event):
                    nonlocal deadline
                    now = time.monotonic()
                    if deadline is None:
                        deadline = min(started + STOP_BUDGET_SECONDS, now + TAIL_LLM_SECONDS)
                    if now >= deadline:
                        return False
                    self._deadline = deadline
                    self._cancel = cancel_event
                    return self._process_next(final=True, cancel_event=cancel_event)

                complete = True
                while self._pending():
                    try:
                        if not execute(operation):
                            complete = False
                            break
                    except Exception as error:
                        print(f"[minutes] rolling tail failed: {error}", file=sys.stderr, flush=True)
                        complete = False
                        break
                if complete and not self._pending():
                    self._regroup_at_stop(execute, started)
            finally:
                self.at_stop = False
                self._busy.release()
        self._log(time.monotonic() - started)
        return {"complete": complete and not self._pending(), "chunks": len(self.chunks),
                **self.stats}

    def _log(self, total: float) -> None:
        refused = ", ".join(f"{reason} {count}" for reason, count in sorted(self.korean_rejects.items()))
        print(f"[minutes] rolling: chunks {len(self.chunks)}, tail {self.stats['tail_chars']}chars, "
              f"reconcile {self.stats['reconcile']:.1f}s, regroup {self.stats.get('regroup', 0.0):.1f}s, "
              f"korean {self.stats['korean']:.1f}s, "
              f"total {total:.1f}s" + (f", korean refused: {refused}" if refused else ""),
              file=sys.stderr, flush=True)

    # -- post-Stop assembly -----------------------------------------------------------------
    @staticmethod
    def _source_row(row):
        return tuple((row.get(key) or "").strip()
                     for key in ("speaker", "lang", "original", "translation"))

    def _reuse_empty_chunks(self, current, utterances_text, client):
        """Reuse only a verified no-items prefix after an edit or reorder.

        Ordinary empty states can also result from filtering or a failed chunk.
        Those states, and reconciled bullets, still need the full fallback.
        """
        if (not self.chunks or self.next_bullet != 1 or self.bullets or self.topics
                or self.dropped_bullets or self.skipped_ids
                or len(current) < len(self.rows) or self.closed_upto != len(self.rows)):
            return None
        if any(e.get("line_id") != i for i, e in enumerate(current)):
            return None
        start = 0
        prefix = 0
        for receipt in self.chunks:
            end = receipt.get("last")
            if (receipt.get("first") != start + 1 or type(end) is not int
                    or not start < end <= len(self.rows)
                    or receipt.get("explicit_empty") is not True
                    or receipt.get("points_dropped_uncited") != 0):
                return None
            saved = self.rows[start:end]
            if (any(row["id"] != i for i, row in enumerate(saved, start + 1))
                    or receipt.get("hash") != hashlib.sha256(_body(saved).encode()).hexdigest()):
                return None
            fresh = current[start:end]
            # A previously empty later chunk may retract an edited request.
            # From the first difference onward, read every turn in order.
            if start == prefix and all(
                    self._source_row(a) == self._source_row(b)
                    and bool(a.get("unclear")) == bool(b.get("unclear"))
                    and a.get("citation_marker") == b.get("citation_marker")
                    for a, b in zip(saved, fresh)):
                prefix = end
            start = end
        if start != len(self.rows) or not prefix:
            return None
        # Work against the final positional IDs and never mutate the persisted
        # live cache during this speculative reconstruction.
        rebuilt = RollingMinutes(self.session_id, self.session_dir)
        rebuilt.final_mode = True
        rebuilt.rows = [dict(entry, id=i, uid=f"final{i}") for i, entry in enumerate(current, 1)]
        pending = rebuilt.rows[prefix:]
        # Speculation must be cheaper than repeating full extraction. Pair254
        # spent two long calls on a changed suffix with no usable result and
        # then had to run the full pass. Try only one normal final chunk here.
        chunk = _take(pending, final=True, chars=POST_STOP_CHUNK_CHARS)
        if not chunk or len(chunk) != len(pending):
            return None
        if client is None:
            import ollama_client
            client = ollama_client.client(_m().OLLAMA_HOST)
        rebuilt._process_chunk(chunk, client, None, persist=False)
        if rebuilt.dropped_bullets > len(rebuilt.bullets):
            return None
        result = rebuilt._assemble(utterances_text, current)
        print(f"[minutes] reused {prefix} empty rows; rechecked {len(current) - prefix} rows",
              file=sys.stderr, flush=True)
        return result

    def minutes_for(self, entries: list[dict], utterances_text: str, *, client,
                    draft: bool = False, closing_source=None) -> tuple[dict, dict] | None:
        """(minutes, line_map) for a transcript snapshot, from this state plus
        whatever the transcript holds beyond it; None when the state does not
        belong to this transcript or any step failed (today's path then runs).
        `draft` assembles what the saved state already holds, with no model
        call (the first version at Stop; the refine job reads the rest)."""
        m = _m()
        try:
            started = time.monotonic()
            self.final_mode = True
            rows = list(self.rows)
            # Citations use positional line IDs. Reuse a finalized prefix only
            # while the speaker and both sides of each turn still match.
            current = [entry for entry in entries if entry["original"].strip()]
            matches = len(current) >= len(rows) and all(
                self._source_row(row) == self._source_row(entry) for row, entry in zip(rows, current))
            if not matches and not draft:
                return self._reuse_empty_chunks(current, utterances_text, client)
            tail = current[len(rows):]
            if (tail or self.skipped_ids) and not draft:
                if client is None:
                    import ollama_client
                    client = ollama_client.client(m.OLLAMA_HOST)
                self.stats = {"tail_chars": sum(len(e["original"]) for e in tail)
                              + sum(len(r["original"]) for r in rows if r["id"] in self.skipped_ids),
                              "reconcile": 0.0, "korean": 0.0}
                while True:   # rows the meeting gave up on, in their own place
                    chunk = _take([r for r in self.rows if r["id"] in self.skipped_ids],
                                  final=True, chars=POST_STOP_CHUNK_CHARS, seconds=float("inf"))
                    if not chunk:
                        break
                    self._process_chunk(chunk, client, None)
                start = max((r["id"] for r in rows), default=0)
                new_rows = [{"id": start + i, "uid": f"tail{start + i}", "speaker": e["speaker"],
                             "lang": e["lang"], "original": e["original"].strip(),
                             "translation": e["translation"], "channel": "mic",
                             "start": 0.0, "end": 0.0, "ts": e.get("ts") or "",
                             **({"unclear": True} if e.get("unclear") else {})}
                            for i, e in enumerate(tail, start=1)]
                self.rows.extend(new_rows)
                while True:
                    chunk = _take(self._pending(), final=True, chars=POST_STOP_CHUNK_CHARS)
                    if not chunk:
                        break
                    self._process_chunk(chunk, client, None,
                                        closing_source=closing_source)
                self._log(time.monotonic() - started)
            if not draft and self.dropped_bullets * 2 > len(self.bullets) + self.dropped_bullets:
                return None   # most lines had no Korean: today's path decides (English-only or not)
            document, line_map = self._assemble(utterances_text, current)
            if draft and (tail or not matches):
                # Reloaded state cannot count finals that arrived after its last save.
                document["_draft"] = True
            return document, line_map
        except Exception as error:
            print(f"[minutes] rolling state not used ({error}); full extraction", flush=True)
            return None

    def _assemble(self, utterances_text: str, current=()) -> tuple[dict, dict]:
        import summarize
        m = _m()
        entries = [_entry(r) for r in self.rows]
        # Live rows predate the final transcript's untranslated markers.
        for saved, final in zip(entries, current):
            if final.get("citation_marker") and self._source_row(saved) == self._source_row(final):
                saved["citation_marker"] = final["citation_marker"]
        summarize.mark_unclear_entries(entries, utterances_text)
        line_map = {r["id"]: e for r, e in zip(self.rows, entries)}
        order = sorted(self.bullets, key=lambda b: (_first_line(self.bullets[b]), int(b[1:])))
        topics: dict[str, dict] = {}
        for bid in order:
            bullet = self.bullets[bid]
            ids = [i for i in bullet["point"].get("source_line_ids") or []
                   if i in line_map and not line_map[i].get("unclear")]
            if not ids:
                continue   # a row recognised with clear doubt is never stated as a fact
            point = copy.deepcopy(bullet["point"])
            point["source_line_ids"] = ids
            topic = topics.get(bullet["topic"])
            if topic is None:
                source = self.topics[bullet["topic"]]
                topic = topics[bullet["topic"]] = {
                    "headline": source["title"], "points": []}
                if source.get("title_ko"):
                    topic["headline_ko"] = source["title_ko"]
            topic["points"].append(point)
            if bullet.get("oi") and "open_item_number" not in topic:
                topic["open_item_number"] = bullet["oi"][0]
                topic["open_item_source_line_ids"] = list(bullet["oi"][1])
        document = {"meeting_title": self.meeting_title or "Meeting",
                    "topics": list(topics.values())}
        if self.meeting_title_ko:
            document["meeting_title_ko"] = self.meeting_title_ko
        document = m.validate_citations(document, line_map)
        document = m.polish_minutes(document, line_map)
        document["points_dropped_uncited"] += sum(c.get("points_dropped_uncited", 0) for c in self.chunks)
        if self.dropped_bullets:
            document["points_dropped_unpaired"] = self.dropped_bullets
        if not document.get("meeting_title_ko"):
            document["meeting_title"], document["meeting_title_ko"] = "Meeting", "회의"
        return document, line_map


# Stop's tail extraction is in flight until its event is set; the post-Stop
# minutes job waits for it (bounded) instead of extracting the same tail again.
_FINISHING: dict[str, threading.Event] = {}
_FINISHING_LOCK = threading.Lock()


def begin_finish(session_id: str) -> threading.Event:
    event = threading.Event()
    with _FINISHING_LOCK:
        _FINISHING[session_id] = event
    return event


def wait_finished(session_id: str, interrupted=lambda: False,
                  timeout: float = STOP_BUDGET_SECONDS + 5.0) -> None:
    with _FINISHING_LOCK:
        event = _FINISHING.get(session_id)
    deadline = time.monotonic() + timeout
    while event is not None and not event.is_set() and time.monotonic() < deadline:
        if interrupted():
            return
        event.wait(0.2)


def finish_at_stop(session_id: str, rolling: "RollingMinutes | None", execute, done=None) -> dict | None:
    """Stop: close the live feed and extract the unprocessed tail. None when
    there is nothing live to finish (the saved file, if any, is still used by
    the post-Stop job). `done` is the event begin_finish returned."""
    try:
        if not ROLLING_MINUTES or rolling is None or rolling.session_id != session_id:
            return None
        rolling.close()
        return rolling.finish(execute)
    finally:
        if done is not None:
            done.set()
            with _FINISHING_LOCK:
                if _FINISHING.get(session_id) is done:
                    del _FINISHING[session_id]
