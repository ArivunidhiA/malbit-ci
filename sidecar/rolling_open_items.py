"""Rolling (in-meeting) open items.

During the meeting every committed final is fed here. When a chunk has closed
(two minutes or ~1500 characters of new lines) and nobody is speaking, one
OPTIONAL `deliverable_extract` arbiter job runs the open-items model over just
that chunk and reconciles the finds against the items already tracked. A
per-chunk coverage cursor (the `covered` list in rolling_open_items.json)
records exactly which lines have been read, so Stop only has to read the
unread tail and the post-Stop job makes no model call when the file covers the
transcript.

Per chunk, two model calls at most:
  1. `extract`   open_items.call_extract over the chunk's lines (K=1); every
                 candidate then passes open_items.validate_candidates, so the
                 grounding, owner and date checks are exactly the precision
                 rules the full-transcript path uses.
  2. `reconcile` (only when something is already tracked) open_items.
                 call_incremental_reconcile: tracked items + new candidates ->
                 ids only. Code applies the ids; item text is never rewritten,
                 an owner/due only ever comes from a cited, validated candidate,
                 and "done" needs evidence lines from the chunk it was said in.

A chunk is either fully applied and atomically saved, or it stays unread (model
error, cancel, bad save): the file is only replaced on success. This module owns
no arbiter, server or network objects: the caller injects `execute` (runs an
operation as an arbiter job), `quiet` (no caption work waiting) and the model
factory; the only transport is the loopback Ollama client in OllamaModel.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import threading
import time

from resource_arbiter import JobCancelled, JobDeferred, ROLLING_ADMISSION_SECONDS, rolling_call_boundary

STATE_NAME = "rolling_open_items.json"
STATE_VERSION = 1

CHUNK_SECONDS = 120.0          # a chunk closes after this long ...
CHUNK_CHARS = 900              # ... or once it holds this many characters
# 2026-12-18: each call is short (a call running beside a caption slows it) and
# starts only in a gap between captions (resource_arbiter.rolling_call_boundary).
EXTRACT_OUTPUT_TOKENS = 300    # num_predict caps; a chunk yields a few short items
POST_JOB_EXTRACT_OUTPUT_TOKENS = 512  # Pair249 needed 354 tokens after hitting the live cap.
RECONCILE_OUTPUT_TOKENS = 220
CHUNK_LLM_SECONDS = 60.0       # hard stop for one chunk (the target is 20 s)
ADMISSION_SECONDS = ROLLING_ADMISSION_SECONDS
POLL_SECONDS = 0.5             # worker wait between quiet-moment checks
QUIET_RETRY_SECONDS = 3.0      # after a cancelled / not-admitted chunk
FAILURE_BACKOFF_SECONDS = (2.0, 5.0, 10.0)
STOP_MAX_CALLS = 3              # model calls Stop may spend on the tail
STOP_ADMISSION_SECONDS = 8.0    # wait for the model slot at Stop (the summary tail may hold it)
STOP_TAIL_SECONDS = 12.0        # the whole Stop tail; what is left goes to the post-Stop job

_ITEM_KEYS = ("id", "key", "kind", "item", "what", "owner", "due", "status",
              "lines", "uids", "utt_ids")


def _fresh(session_id: str) -> dict:
    return {"version": STATE_VERSION, "session_id": session_id, "next_n": 1,
            "next_item": 1, "chunks": 0, "covered": [], "source_digest": "", "items": [],
            "drops": {"low_confidence": 0, "citation_failed": 0, "duplicate": 0}}


def manifest_lines(rows):
    lines = []
    for row in rows:
        if row["asr_text"].strip():
            uid = row["id"]
            lines.append({
                "n": len(lines) + 1, "uid": uid.removeprefix("utt_"), "utt_id": uid,
                "speaker": row.get("speaker") or "", "lang": row.get("lang") or "",
                "text": row["asr_text"], "translation": row.get("mt_text") or ""})
    return lines


def _source_digest(lines, digest=""):
    # Continue across chunks without storing another copy of the conversation.
    for line in lines:
        fields = [str(line["uid"]), str(line["utt_id"]), line.get("speaker") or "",
                  line.get("lang") or "", line["text"].strip(), line.get("translation") or ""]
        digest = hashlib.sha256((digest + json.dumps(fields)).encode()).hexdigest()
    return digest


def matches_prefix(state, lines):
    covered = state["covered"]
    prefix = lines[:len(covered)]
    return (bool(covered) and covered == [str(line["uid"]) for line in prefix]
            and state.get("source_digest") == _source_digest(prefix))


def _valid(data, session_id) -> bool:
    if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
        return False
    if session_id is not None and data.get("session_id") != session_id:
        return False
    if not all(isinstance(data.get(k), int) and not isinstance(data.get(k), bool)
               for k in ("next_n", "next_item", "chunks")):
        return False
    covered = data.get("covered")
    if not isinstance(covered, list) or not all(isinstance(u, str) for u in covered):
        return False
    if not isinstance(data.get("drops"), dict):
        return False
    items = data.get("items")
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, dict) or not all(k in item for k in _ITEM_KEYS):
            return False
        if item["status"] not in ("open", "done") or not isinstance(item["item"], str):
            return False
        if not all(isinstance(item[k], list) for k in ("lines", "uids", "utt_ids")):
            return False
    return True


def load_state(session_dir, session_id=None) -> dict | None:
    try:
        with open(os.path.join(session_dir, STATE_NAME), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if _valid(data, session_id) else None


def _save(path: str, state: dict) -> None:
    """Whole file or nothing: written aside, fsynced, then moved into place."""
    temporary = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def _chars(lines) -> int:
    return sum(len(line["text"]) + len(line.get("translation") or "") for line in lines)


def _brief_assignments(lines):
    """Only a complete standalone brief with explicitly assigned work qualifies."""
    import config
    from rolling_summary import explicit_brief

    rows = [dict(id=line["n"], source=line["text"], pending=False, start=0, end=0,
                 text=line["text"] if line["lang"] == "en" else line["translation"])
            for line in lines]
    brief = explicit_brief(rows)
    if not brief or not brief["open_items"]:
        return None
    proposals = []
    for point in brief["open_items"]:
        owner = point.get("owner")
        if not owner or config.scrub_counterparty_name(owner) != owner:
            return None
        proposals.append(dict(kind="action", item=point["text"], what_needs_to_happen=point["text"],
                              owner_stated=owner, due_stated=point["due"], confidence="high",
                              source_line_ids=point["source_line_ids"]))
    return proposals


class _Counted:
    """Counts model calls so Stop can keep to its budget."""

    def __init__(self, model):
        self.model = model
        self.extracts = 0
        self.reconciles = 0

    @property
    def calls(self) -> int:
        return self.extracts + self.reconciles

    def extract(self, lines, known):
        self.extracts += 1
        return self.model.extract(lines, known)

    def reconcile(self, items, candidates, lines):
        self.reconciles += 1
        return self.model.reconcile(items, candidates, lines)


class RollingOpenItems:
    """One meeting's tracked items, coverage cursor and chunk worker."""

    def __init__(self, session_dir, session_id, model_factory, *, clock=time.monotonic,
                 chunk_chars=CHUNK_CHARS, chunk_seconds=CHUNK_SECONDS, writer=None):
        self.session_dir = str(session_dir)
        self.session_id = str(session_id)
        self.path = os.path.join(self.session_dir, STATE_NAME)
        self.model_factory = model_factory      # (cancel_event, deadline) -> model
        self.clock = clock
        self.chunk_chars = chunk_chars
        self.chunk_seconds = chunk_seconds
        self._write = writer or _save           # (path, state); raises -> chunk stays unread
        self.state = load_state(self.session_dir, self.session_id) or _fresh(self.session_id)
        self.pending: list[dict] = []           # fed, not yet read
        self._pending_since = None
        self._fed_n = self.state["next_n"]
        self._seen = set(self.state["covered"])
        self._lock = threading.RLock()
        self._busy = threading.Lock()           # never more than one model pass at a time
        self._closed = threading.Event()
        self._worker_running = False
        self.delays = 0
        self.retry_at = 0.0
        import rolling_summary_wiring as wiring
        self.gap = wiring.Gap("open_items", self.session_id, clock)
        self._base_chars, self._base_seconds = chunk_chars, chunk_seconds
        self._extracted: dict[tuple, list] = {}  # the last chunk's extraction, kept if a retry must redo the rest
        self._attempt = None
        self._last_feed = clock()

    # -- feed ------------------------------------------------------------
    def feed(self, *, uid, utt_id, speaker, lang, text, translation) -> None:
        text = (text or "").strip()
        uid = str(uid)
        if not text:
            return
        with self._lock:
            if self._closed.is_set() or uid in self._seen:
                return
            self._seen.add(uid)
            self._last_feed = self.clock()
            if not self.pending:
                self._pending_since = self.clock()
            self.pending.append({
                "n": self._fed_n, "uid": uid, "utt_id": str(utt_id),
                "speaker": speaker or "", "lang": lang or "", "text": text,
                "translation": translation or ""})
            self._fed_n += 1

    def ready(self) -> bool:
        with self._lock:
            if not self.pending:
                return False
            import rolling_summary_wiring as wiring
            return (_chars(self.pending) >= self.chunk_chars
                    or self.clock() - self._pending_since >= self.chunk_seconds
                    # nothing new for a while: read what is left now, not at Stop
                    or self.clock() - self._last_feed >= wiring.IDLE_FLUSH_SECONDS)

    def _take_chunk(self) -> list[dict]:
        with self._lock:
            chunk, total = [], 0
            for line in self.pending:
                chunk.append(dict(line))
                total += _chars([line])
                if total >= self.chunk_chars:
                    break
            return chunk

    # -- one chunk -------------------------------------------------------
    def _process(self, lines, model, allow_reconcile=True) -> None:
        """Read `lines`, update the tracked items, save, advance the cursor.
        Raises (changing nothing) on a model error, cancel or failed save."""
        import open_items

        new = copy.deepcopy(self.state)
        items = new["items"]
        key = self._attempt = tuple(line["uid"] for line in lines)
        raw = self._extracted.get(key)
        if (raw is None and self._closed.is_set() and not new["covered"]
                and len(lines) == len(self.pending) <= 5):
            raw = _brief_assignments(lines)
        if raw is None:
            raw = model.extract(lines, [i["item"] for i in items])
            self._extracted = {key: raw}
        candidates, drops = open_items.tracker_candidates(
            raw if isinstance(raw, list) else [], lines)
        for name, count in drops.items():
            new["drops"][name] = new["drops"].get(name, 0) + count
        for number, candidate in enumerate(candidates, 1):
            candidate["cid"] = f"c{number}"
        plan = None
        if items and allow_reconcile and (candidates or any(i["status"] == "open" for i in items)):
            plan = model.reconcile(
                [{k: i[k] for k in ("id", "item", "owner", "due", "status")} for i in items],
                candidates, lines)
        self._apply(new, candidates, plan, lines)
        if "source_digest" in new:
            new["source_digest"] = _source_digest(lines, new["source_digest"])
        new["covered"].extend(line["uid"] for line in lines)
        new["chunks"] += 1
        new["next_n"] = max(new["next_n"], max(line["n"] for line in lines) + 1)
        self._write(self.path, new)
        self._extracted = {}
        with self._lock:
            self.state = new
            read = {line["uid"] for line in lines}
            self.pending = [line for line in self.pending if line["uid"] not in read]
            self._pending_since = self.clock() if self.pending else None

    def _apply(self, state, candidates, plan, lines) -> None:
        """Apply the model's ids. No plan (nothing tracked yet, or the reply was
        unusable) keeps every candidate that is not a duplicate."""
        import open_items

        items = state["items"]
        by_candidate = {c["cid"]: c for c in candidates}
        by_item = {i["id"]: i for i in items}
        by_line = {line["n"]: line for line in lines}
        used: set = set()

        def cite(item, candidate):
            for key, source in (("lines", "source_line_ids"), ("uids", "uids"),
                                ("utt_ids", "utt_ids")):
                item[key].extend(v for v in candidate[source] if v not in item[key])

        to_add = list(plan["add"]) if plan else [c["cid"] for c in candidates]

        def keep_separate(candidate, item):
            if open_items.distinct_shipping_instructions(candidate["item"], item["item"]):
                if candidate["cid"] not in to_add:
                    to_add.append(candidate["cid"])
                return True
            return False

        if plan:
            for merge in plan["merge"]:
                candidate, item = by_candidate.get(merge["new"]), by_item.get(merge["into"])
                if candidate and item and not keep_separate(candidate, item):
                    used.add(candidate["cid"])
                    cite(item, candidate)
            for update in plan["update"]:
                item = by_item.get(update["item"])
                if item is None:
                    continue
                newest = None
                for field, stated in (("owner", "owner_stated"), ("due", "due_stated")):
                    candidate = by_candidate.get(update.get(field))
                    if candidate and candidate.get(stated) and not keep_separate(candidate, item):
                        item[field] = candidate[stated]
                        cite(item, candidate)
                        used.add(candidate["cid"])
                        newest = newest or candidate
                if newest is not None:
                    # The tracker prints this sentence beside the owner and date;
                    # left alone it would still say "Kim, by Friday".
                    item["what"] = newest["what_needs_to_happen"]
                evidence = update.get("evidence_line_ids") or []
                if (update.get("status") == "done" and item["status"] == "open"
                        and evidence and all(n in by_line for n in evidence)):
                    item["status"] = "done"
                    item["lines"].extend(n for n in evidence if n not in item["lines"])
                    item["uids"].extend(by_line[n]["uid"] for n in evidence
                                        if by_line[n]["uid"] not in item["uids"])
                    item["utt_ids"].extend(by_line[n]["utt_id"] for n in evidence
                                           if by_line[n]["utt_id"] not in item["utt_ids"])
        texts = [i["item"] for i in items]
        for cid in to_add:
            candidate = by_candidate.get(cid)
            if candidate is None or cid in used:
                continue
            if open_items.is_duplicate(candidate["item"], texts):
                state["drops"]["duplicate"] = state["drops"].get("duplicate", 0) + 1
                continue
            number = state["next_item"]
            state["next_item"] += 1
            key = hashlib.sha256(json.dumps(
                {"session_id": self.session_id, "id": f"i{number}", "kind": candidate["kind"],
                 "item": candidate["item"], "uids": candidate["uids"]},
                ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            items.append({
                "id": f"i{number}", "key": key, "kind": candidate["kind"],
                "item": candidate["item"], "what": candidate["what_needs_to_happen"],
                "owner": candidate.get("owner_stated"), "due": candidate.get("due_stated"),
                "status": "open", "lines": list(candidate["source_line_ids"]),
                "uids": list(candidate["uids"]), "utt_ids": list(candidate["utt_ids"])})
            texts.append(candidate["item"])

    # -- in-meeting chunks -----------------------------------------------
    def step(self, execute, quiet, live=None) -> str:
        """Try one chunk: idle | wait | ok | cancelled | failed."""
        if self._closed.is_set():
            return "idle"
        if live is not None and not live():
            self.close()          # the meeting this was started for is over
            return "idle"
        self.chunk_chars = min(self._base_chars, max(300, int(self._base_chars * self.gap.slice)))
        self.chunk_seconds = self._base_seconds * self.gap.slice
        if not self.ready():
            self.gap.idle()
            return "idle"
        self.gap.want()
        if self.clock() < self.retry_at:
            self.gap.count("backoff")
            return "wait"
        if not self.gap.quiet(quiet):
            self.gap.count("not_quiet")
            return "wait"
        if not self._busy.acquire(blocking=False):
            return "wait"
        seen = {"event": None}
        lines = self._take_chunk()

        def operation(cancel_event):
            import open_items
            seen["event"] = cancel_event
            model = self.model_factory(cancel_event, time.monotonic() + CHUNK_LLM_SECONDS)
            try:
                self._process(lines, model)
            except open_items.Cancelled:
                if cancel_event.is_set():     # a live caption needs the model
                    raise JobCancelled("open items chunk cancelled")
                raise TimeoutError(f"open items chunk exceeded {CHUNK_LLM_SECONDS:.0f}s")
            return True

        try:
            try:
                self.gap.run(execute, operation)
            except JobCancelled:
                # A saved extraction is resumed by the retry, so keep the size.
                self.gap.cancelled(keep_size=self._attempt in self._extracted)
                self.retry_at = self.clock() + self.gap.retry_after(QUIET_RETRY_SECONDS)
                return "cancelled"
            except JobDeferred as error:   # not admitted: try again soon, no growing backoff
                self.gap.deferred(error)
                self.retry_at = self.clock() + QUIET_RETRY_SECONDS
                return "cancelled"
            except Exception as error:
                self.gap.count("failed")
                self.gap.count("failed." + type(error).__name__)
                print(f"[open_items] rolling chunk failed: {error}", file=sys.stderr, flush=True)
                self._backoff()
                return "failed"
            self.delays = 0
            self.retry_at = 0.0
            self.gap.finished()
            return "ok"
        finally:
            self._busy.release()

    def _backoff(self) -> None:
        delay = FAILURE_BACKOFF_SECONDS[min(self.delays, len(FAILURE_BACKOFF_SECONDS) - 1)]
        self.delays += 1
        self.retry_at = self.clock() + delay

    def kick(self, execute, quiet, live=None) -> None:
        """Start the worker if a chunk is waiting and none is running."""
        with self._lock:
            if self._closed.is_set() or self._worker_running or not self.pending:
                return
            self._worker_running = True
        threading.Thread(target=self._loop, args=(execute, quiet, live), daemon=True,
                         name="rolling-open-items").start()

    def _loop(self, execute, quiet, live) -> None:
        try:
            while not self._closed.is_set():
                try:
                    outcome = self.step(execute, quiet, live)
                except Exception as error:   # a worker that dies is not restarted while nobody speaks
                    print(f"[open_items] worker step failed: {error}", file=sys.stderr, flush=True)
                    outcome = "failed"
                if outcome == "idle":
                    with self._lock:
                        if not self.pending or self._closed.is_set():
                            return
                self._closed.wait(0.05 if outcome == "ok" else POLL_SECONDS)
        finally:
            with self._lock:
                self._worker_running = False

    def close(self) -> None:
        self._closed.set()

    # -- Stop / post-Stop ------------------------------------------------
    def finish(self, model, *, max_calls=None, deadline=None) -> dict:
        """Read what is still unread (the tail). `max_calls` bounds the model
        calls (Stop: STOP_MAX_CALLS); `deadline` is a time.monotonic() value.
        A tail that does not fit stays pending and `complete` is False. Waits
        (up to the deadline) for a chunk the worker is still reading, so two
        passes never edit the state at once."""
        started = time.monotonic()
        counted = _Counted(model)
        tail_chars = 0
        wait = -1 if deadline is None else max(0.0, deadline - started)
        if self._busy.acquire(timeout=wait):
            try:
                while True:
                    with self._lock:
                        if not self.pending:
                            break
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    if max_calls is not None and counted.calls >= max_calls:
                        break
                    lines = self._take_chunk()
                    tail_chars += _chars(lines)
                    reconcile = max_calls is None or counted.calls + 1 < max_calls
                    self._process(lines, counted, allow_reconcile=reconcile)
            finally:
                self._busy.release()
                self._log_tail(tail_chars, time.monotonic() - started)
        else:
            self._log_tail(tail_chars, time.monotonic() - started)
        return {"complete": not self.pending, "tail_chars": tail_chars,
                "calls": counted.calls, "extracts": counted.extracts,
                "reconciles": counted.reconciles, "chunks": self.state["chunks"],
                "seconds": time.monotonic() - started}

    def _log_tail(self, tail_chars, seconds) -> None:
        print(f"[open_items] rolling: chunks {self.state['chunks']}, tail {tail_chars}chars, "
              f"total {seconds:.1f}s", file=sys.stderr, flush=True)


# The Stop tail runs in the sidecar while the post-Stop job may start in the same
# process: the job waits for it instead of reading the same tail a second time.
_STOP_TAILS: dict[str, threading.Event] = {}
_STOP_TAILS_LOCK = threading.Lock()


def begin_stop_tail(session_id) -> threading.Event:
    done = threading.Event()
    with _STOP_TAILS_LOCK:
        _STOP_TAILS[str(session_id)] = done
    return done


def end_stop_tail(session_id, done) -> None:
    done.set()
    with _STOP_TAILS_LOCK:
        if _STOP_TAILS.get(str(session_id)) is done:
            del _STOP_TAILS[str(session_id)]


def wait_stop_tail(session_id, timeout) -> bool:
    """True when no Stop tail is running for this meeting (or it just ended)."""
    with _STOP_TAILS_LOCK:
        done = _STOP_TAILS.get(str(session_id))
    return True if done is None else done.wait(timeout)


def resume(session_dir, session_id, lines, model_factory, *, recover_brief=False, **options) -> RollingOpenItems | None:
    """The rolling state for `lines` (the transcript as it is on disk), with the
    lines it has not read queued as pending. None -- use the full-transcript
    path -- when the file is missing, unreadable, for another session, or
    lacks an exact match for the already processed transcript prefix.
    A sealed standalone brief can restart from its manifest if Stop never
    saved the first chunk. Never use this shortcut for stale or damaged state."""
    rolling = RollingOpenItems(session_dir, session_id, model_factory, **options)
    restart = not matches_prefix(rolling.state, lines)
    if restart:
        if not (recover_brief and not rolling.state["covered"] and not os.path.lexists(rolling.path)
                and 2 <= len(lines) <= 5 and _chars(lines) <= rolling.chunk_chars
                and len({line["uid"] for line in lines}) == len(lines)
                and _brief_assignments(lines)):
            return None
    for line in lines[len(rolling.state["covered"]):]:
        rolling.feed(uid=line["uid"], utt_id=line["utt_id"], speaker=line.get("speaker"),
                     lang=line.get("lang"), text=line.get("text"),
                     translation=line.get("translation"))
    if restart:
        rolling.close()
    return rolling


# -- the production model ------------------------------------------------------

class _CancellableClient:
    """open_items checks `cancel_cb` only between chunks, and a request still
    reading its prompt yields none, so a cancelled one kept the connection open
    (and one of Ollama's slots busy) until the first token.  Streaming through
    translate's relay ends it at once: cancel or deadline shuts the socket."""

    def __init__(self, client, owner):
        self._client = client
        self._owner = owner

    def chat(self, **kwargs):
        import ollama_client
        import open_items
        import translate

        # One extraction or reconciliation can retry malformed JSON. Every
        # actual request needs its own gap, including that second attempt.
        self._owner._after_gap(rolling_call_boundary())
        deadline = self._owner.deadline
        remaining = 300.0 if deadline is None else max(1.0, deadline - time.monotonic())
        if self._owner._cancelled():
            raise open_items.Cancelled("open_items request cancelled")
        # Stop runs alongside summary and minutes. Avoid an 8192-context
        # reload when the entire prompt fits, even at one token per byte.
        options = kwargs.get("options") or {}
        if "num_predict" in options and "num_ctx" not in options:
            budget = translate.MT_NUM_CTX - open_items._TEMPLATE_RESERVE_TOKENS - options["num_predict"]
            if len(kwargs["messages"][0]["content"].encode("utf-8")) <= budget:
                options["num_ctx"] = translate.MT_NUM_CTX
        stream = translate._iter_with_inactivity_timeout(
            self._client.chat(**kwargs), remaining,
            cancel_event=self._owner.cancel_event,
            cancel=lambda: ollama_client.abort(self._client),
            deadline=deadline)
        try:
            yield from stream
        except (translate.MTCancelledError, translate.MTTimeoutError) as error:
            raise open_items.Cancelled(str(error)) from error
        finally:
            stream.close()

    def __getattr__(self, name):
        return getattr(self._client, name)


class OllamaModel:
    """The open-items model over the loopback Ollama client. Streamed, so a
    cancel or the deadline stops it at the next chunk; thinking off for qwen3
    and decode capped (open_items._stream_chat_json)."""

    def __init__(self, cancel_event=None, deadline=None, *, live=True,
                 extract_output_tokens=EXTRACT_OUTPUT_TOKENS):
        self.cancel_event = cancel_event
        self.deadline = deadline
        self.live = live       # share live translation's Ollama runner context
        self.extract_output_tokens = extract_output_tokens

    def _after_gap(self, waited: float) -> None:
        if waited and self.deadline is not None:   # waiting for a gap is not model time
            self.deadline += waited

    def _cancelled(self) -> bool:
        return bool(
            (self.cancel_event is not None and self.cancel_event.is_set())
            or (self.deadline is not None and time.monotonic() >= self.deadline))

    def _client(self):
        import ollama_client
        import open_items
        return _CancellableClient(
            ollama_client.client(open_items.OLLAMA_HOST), self)

    def extract(self, lines, known):
        import open_items
        return open_items.call_extract(
            self._client(), lines, known, cancel_cb=self._cancelled, live=self.live,
            max_output_tokens=self.extract_output_tokens)

    def reconcile(self, items, candidates, lines):
        import open_items
        return open_items.call_incremental_reconcile(
            self._client(), items, candidates, lines, cancel_cb=self._cancelled,
            live=self.live, max_output_tokens=RECONCILE_OUTPUT_TOKENS)


def ollama_model_factory(cancel_event, deadline) -> OllamaModel:
    return OllamaModel(cancel_event, deadline, live=True)


# -- state -> ledger events ----------------------------------------------------

_TO_DONE = {"not_started": ("in_progress", "done"), "blocked": ("in_progress", "done"),
            "in_progress": ("done",)}


def _hint(decision, name):
    value = decision.fields.get(name)
    return value.value if value else None


def planned_events(state: dict, session_id: str, ledger_state: dict, *, lines=()) -> tuple[list, int]:
    """The ledger events that make the decision ledger say what `state` says,
    given the ledger as it stands. A new item is proposed (deterministic id, so
    a retry converges); an item the ledger already has gets only what changed:
    a new owner / due hint, and the steps to done. Returns (events, duplicates)."""
    import decision_ledger
    import open_items

    events, duplicates = [], 0
    texts = [d.text for d in ledger_state.values()]
    for item in state["items"]:
        decision_id = item["key"]
        have = ledger_state.get(decision_id)
        if have is None:
            if open_items.is_duplicate(item["item"], texts):
                duplicates += 1
                continue
            owner = item["owner"]
            # A rolling proposal can predate the final translation. Only the
            # last assignment is immune to a subsequent spoken correction.
            if not owner and lines and item["kind"] == "action" and item["status"] == "open":
                last = lines[-1]
                if (item["lines"] == [last["n"]] and item["uids"] == [last["uid"]]
                        and item["utt_ids"] == [last["utt_id"]]):
                    owner = open_items.assignment_owner_hint(last, item["item"], item["what"], item["due"])
            batch = open_items.candidate_events({
                "kind": item["kind"], "item": item["item"],
                "what_needs_to_happen": item["what"], "owner_stated": owner,
                "due_stated": item["due"], "uids": item["uids"],
                "utt_ids": item["utt_ids"]}, session_id)
            generated = batch[0]["decision_id"]
            for event in batch:
                if event.get("decision_id") == generated:
                    event["decision_id"] = decision_id
                event["actor"] = "reconciler"
            events.extend(batch)
            texts.append(item["item"])
            execution = "not_started"
        else:
            execution = have.execution
            for name, value in (("owner_hint", item["owner"]), ("due_hint", item["due"])):
                if value and _hint(have, name) != value:
                    events.append(decision_ledger.new_event(
                        "field_set", decision_id=decision_id, name=name, value=value,
                        provenance="inferred", actor="reconciler"))
        if item["status"] == "done":
            for to_state in _TO_DONE.get(execution, ()):
                events.append(decision_ledger.new_event(
                    "axis_transitioned", decision_id=decision_id, axis="execution",
                    to_state=to_state, actor="reconciler", reason="completed_in_meeting"))
    return events, duplicates
