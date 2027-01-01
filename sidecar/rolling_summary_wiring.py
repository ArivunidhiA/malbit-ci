"""Wire rolling_summary.RollingSummary into the live meeting and into Stop.

During recording each committed final is fed to a per-session RollingSummary.
When a stretch is ready and no caption work is waiting, one OPTIONAL-priority,
cancellable arbiter job summarises it with the already-resident model. At Stop
only the unprocessed tail is summarised (one bounded call; on any failure the
saved sections are published as they are) and summary.txt / summary.json are
written in the formats every existing reader already understands.

This module owns no arbiter, server or network objects: main.py injects
`execute` (runs an operation under an arbiter job) and `quiet` (True when no
caption work is waiting). The only model transport is the loopback Ollama
client used by `ollama_llm_factory`.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import inspect
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from resource_arbiter import JobCancelled, JobDeferred, ROLLING_ADMISSION_SECONDS, rolling_call_boundary
from rolling_summary import CANCEL_REQUEST, RollingSummary, has_stated_quantity, standalone_requirement

# The one switch. False restores today's behaviour exactly: no feed, no
# in-meeting model call, no Stop publication, full-transcript post-job only.
ROLLING_SUMMARY = True

# The in-meeting workers (summary, minutes, open items) share ONE model slot.
# Each submits its job and WAITS its turn in the arbiter's queue (first come,
# first served; a caption still cancels or outranks it) instead of giving up
# after a couple of seconds, which left whichever worker polled last at the
# back of an ever-lengthening backoff and the slot to the others.
STRETCH_ADMISSION_SECONDS = ROLLING_ADMISSION_SECONDS   # arbiter admission wait for an in-meeting stretch
# No new final for this long: whatever is still unprocessed is ready now, even
# a stretch / chunk too small to close on size. A meeting that ends in silence
# (or a long pause) is therefore fully processed before Stop, not at it.
IDLE_FLUSH_SECONDS = 20.0
STRETCH_LLM_SECONDS = 60.0        # one stretch call, end to end
TAIL_ADMISSION_SECONDS = 8.0      # arbiter admission wait for the Stop tail (the other tails may hold the slot)
TAIL_LLM_SECONDS = 5.0            # the Stop tail call; on timeout assemble() is published
POLL_SECONDS = 0.5                # worker wait between quiet-moment checks
QUIET_RETRY_SECONDS = 3.0         # after a cancelled / not-admitted stretch
FAILURE_BACKOFF_SECONDS = (2.0, 5.0, 10.0)  # a stretch that keeps failing; a refusal never parks a worker longer
# A meeting where somebody is always speaking never gives a "nobody is speaking
# and the model is idle" moment, and a chunk of 3 model calls cannot finish
# between two finals (each final cancels it). So there is no quiet-moment hold
# at all (owner rule 2026-12-16: everything always runs): a worker with work
# ready is submitted at once as an OPTIONAL arbiter job and the arbiter alone
# orders it against the captions (a free instant, or one slice at the next
# boundary between two caption jobs; the next final still cancels it), in
# slices that halve after each cancel until one fits.
STARVED_AFTER_SECONDS = 0.0
STARVED_RETRY_SECONDS = 0.5       # a cancelled starved slice retries at the next idle moment
MIN_SLICE = 0.25                  # smallest share of a normal chunk a starved worker tries
# 2026-12-18: one stretch is ONE model call and a call that runs beside a
# caption slows it, so a stretch is small: <= 2200 characters in, <= 480 tokens
# out (a stretch's JSON is usually well under that).
_OUTPUT_TOKENS = 480
STRETCH_CHARS = 2200
_EXCERPT_MARKER = "EXCERPT:\n"  # where rolling_summary._PROMPT puts the transcript lines


# -- starvation: shared by the in-meeting workers ---------------------------------

_COUNTS: dict[str, collections.Counter] = {}
_COUNTS_LOCK = threading.Lock()


def note_admission(session_id, worker: str, reason: str) -> None:
    """Count one refused / expired / cancelled / finished rolling attempt. Only
    a worker name and a short reason code are kept, never meeting content."""
    reason = str(reason or "unknown").replace("(", ":").rstrip(")").replace(" ", "_")
    with _COUNTS_LOCK:
        _COUNTS.setdefault(str(session_id), collections.Counter())[f"{worker}.{reason}"] += 1


def take_counts(session_id) -> dict:
    with _COUNTS_LOCK:
        return dict(_COUNTS.pop(str(session_id), {}))


def counts_line(session_id, counts: dict) -> str:
    return ("[rolling] admissions session=" + str(session_id) + " "
            + " ".join(f"{key}={counts[key]}" for key in sorted(counts)))


def write_counts(session_id, session_dir) -> None:
    """Stop: one line in the session's metrics.log. Best effort, never raises."""
    counts = take_counts(session_id)
    if not counts or not session_dir:
        return
    try:
        with open(os.path.join(str(session_dir), "metrics.log"), "a", encoding="utf-8") as handle:
            handle.write(counts_line(session_id, counts) + "\n")
    except OSError:
        pass


def _takes_starved(function) -> bool:
    try:
        return "starved" in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


class Gap:
    """One in-meeting worker's starvation bookkeeping: since when it has had
    work ready without finishing any, the share of a chunk it currently tries,
    and the per-reason counts of what stopped it."""

    def __init__(self, worker: str, session_id, clock=time.monotonic):
        self.worker, self.session_id, self.clock = worker, session_id, clock
        self.since = None
        self.slice = 1.0

    def want(self) -> None:
        if self.since is None:
            self.since = self.clock()

    def idle(self) -> None:
        self.since = None

    def starved(self) -> bool:
        return self.since is not None and self.clock() - self.since >= STARVED_AFTER_SECONDS

    def count(self, reason: str) -> None:
        note_admission(self.session_id, self.worker, reason)

    def quiet(self, quiet) -> bool:
        """The strict gap test. Once starved there is no precondition at all:
        the arbiter decides when the job runs (priority ordering only)."""
        return self.starved() or bool(quiet())

    def run(self, execute, operation):
        if self.starved() and _takes_starved(execute):
            return execute(operation, starved=True)
        return execute(operation)

    def retry_after(self, normal: float) -> float:
        return STARVED_RETRY_SECONDS if self.starved() else normal

    def finished(self) -> None:
        self.count("ok")
        self.since = None
        self.slice = min(1.0, self.slice * 2)

    def cancelled(self, keep_size: bool = False) -> None:
        """A final took the model back. Unless this attempt already saved a
        step that a retry resumes from, the next one is half the size."""
        self.count("cancelled")
        if self.starved() and not keep_size:
            self.slice = max(MIN_SLICE, self.slice / 2)

    def deferred(self, error) -> None:
        self.count("admission_expired." + str(getattr(error, "reason", None) or "unknown"))


def _runner_context() -> int:
    """The context live translation sends (translate.MT_NUM_CTX), so one
    Ollama runner serves both and the model is never reloaded mid-meeting.
    0 means translation sends no num_ctx; then the shared summarize value
    only sizes the budget and no num_ctx is sent."""
    import translate
    return translate.MT_NUM_CTX


def _budget_context() -> int:
    import summarize
    return _runner_context() or summarize._SHARED_RUNNER_CONTEXT


def _output_tokens() -> int:
    return min(_OUTPUT_TOKENS, _budget_context() // 4)


def _prompt_byte_budget() -> int:
    """Bytes the whole prompt may use: one token per UTF-8 byte (conservative
    for Qwen's byte-level fallback), minus the runner template and the output."""
    import summarize
    return _budget_context() - summarize._SHARED_RUNNER_TEMPLATE_RESERVE - _output_tokens()


def _fit_prompt(prompt: str) -> str:
    """Drop the OLDEST excerpt lines (whole lines) until the prompt fits the
    byte budget; the newest line always stays (cut at its tail if it alone is
    too long)."""
    budget = _prompt_byte_budget()
    if len(prompt.encode("utf-8")) <= budget:
        return prompt
    head, marker, excerpt = prompt.rpartition(_EXCERPT_MARKER)
    if not marker:
        return prompt
    head += marker
    room = max(0, budget - len(head.encode("utf-8")))
    kept, used = [], 0
    for line in reversed(excerpt.splitlines()):
        size = len(line.encode("utf-8")) + 1
        if kept and used + size > room:
            break
        kept.append(line)
        used += size
    kept.reverse()
    if used > room and len(kept) == 1:
        kept[0] = kept[0].encode("utf-8")[:max(0, room - 1)].decode("utf-8", "ignore")
    return head + "\n".join(kept) + "\n"

_PUBLISHED_COMPLETE: set[str] = set()


def summary_published(session_id: str) -> bool:
    """True once Stop published a rolling summary covering every row."""
    return session_id in _PUBLISHED_COMPLETE


def published_complete(session_dir) -> bool:
    """Whether the saved rolling summary claims full coverage."""
    return _complete_publication(session_dir) is not None


def _complete_publication(session_dir) -> tuple[dict, str] | None:
    if not ROLLING_SUMMARY:
        return None
    directory = Path(session_dir)
    try:
        structured = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        text = (directory / "summary.txt").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    marker = structured.get("rolling") if isinstance(structured, dict) else None
    if isinstance(marker, dict) and marker.get("complete") is True and text.strip():
        return structured, text
    return None


def _coverage(sources) -> str:
    # The two channels can commit in a different order. Keep duplicate turns.
    rows = list(sources)
    # The last row must still be adjacent to a recovered cancellation.
    return hashlib.sha256(json.dumps([sorted(rows[:-1]), rows[-1:]]).encode()).hexdigest()


def _transcript_coverage(entries) -> str:
    return _coverage((e["original"], e["translation"] if e["lang"] == "ko" else "")
                     for e in entries)


def _citation_pair(row: dict) -> dict | None:
    # The viewer matches both fields literally. A pseudonym could match a different turn.
    import config
    pair = {"original": row["original"], "translation": row.get("citation_marker", row["translation"])}
    if any(config.scrub_counterparty_name(value) != value for value in pair.values()):
        return None
    return pair


def _refresh_citation_links(saved: dict, entries: list[dict]) -> bool:
    # English speech was summarized directly. A late Korean translation
    # changes the viewer's exact citation pair, not the summary input.
    # A withheld translation marker also changes the link alone.
    counts = collections.Counter(row["original"] for row in entries)
    unique = {row["original"]: row for row in entries
              if (row["lang"] == "en" or row.get("citation_marker")) and counts[row["original"]] == 1}
    updated = False
    for source in saved.get("source_lines", []):
        row = unique.get(source["original"])
        if row and (pair := _citation_pair(row)) and source["translation"] != pair["translation"]:
            source.update(pair)
            updated = True
    return updated


def refresh_tail(saved: dict, entries: list[dict], rolling: RollingSummary) -> tuple[str, dict] | None:
    """Process only a proven suffix, outside the producer lease. Never overwrite live state."""
    import config
    import summarize

    covered = saved["rolling"].get("last_line_id")
    if (type(covered) is not int or not 0 <= covered < len(entries)
            or saved.get("rolling_coverage") != _transcript_coverage(entries[:covered])):
        return None
    tail = entries[covered:]
    if any(e.get("unclear") for e in tail):
        return None
    cancel = threading.Event()
    # The draft is visible and finalize has ended. Give this single
    # background stretch its normal budget, including prompt processing.
    model = ollama_llm_factory(cancel, time.monotonic() + STRETCH_LLM_SECONDS)
    rolling.llm = model
    rolling.prompt_bytes = _prompt_byte_budget()
    for i, row in enumerate(tail, covered + 1):
        rolling.add_row({"line_id": i, "source": row["original"], "speaker": row["speaker"],
                         "translation": row["original"] if row["lang"] == "en" else row["translation"]})
    notes = rolling.finish(cancel, persist=False)
    if not notes["complete"]:
        return None
    # Only offer literal, safe citation pairs for automatic excerpts.
    # Model claims still need every source to pass the checks below.
    rows = {i: {"lang": row["lang"], "source": config.scrub_counterparty_name(row["original"]),
                "translation": config.scrub_counterparty_name(row["translation"])}
            for i, row in enumerate(tail, covered + 1) if _citation_pair(row) is not None}
    extra = _structured(notes, rows, "", "other", True, recovered=True)
    cited = {i for section in ("decisions", "action_items", "key_points")
             for point in extra[section] for i in point["source_line_ids"]}
    # Late speech can move a draft quote to another line. Keep its audio
    # binding only while the same source still occupies that position.
    sources = {r["line_id"]: r for r in saved["source_lines"]
               if r["line_id"] <= covered or (
                   r["line_id"] in rows and rows[r["line_id"]]["source"] == r["original"])}
    extra["key_points"].extend(
        point for point in saved["key_points"]
        if not point["source_line_ids"] or (
            point["text"].startswith("Transcript excerpt (needs review)")
            and all(i in sources for i in point["source_line_ids"])
            and not cited.intersection(point["source_line_ids"])))
    for section in ("decisions", "action_items", "key_points"):
        saved[section] = extra[section]
    for source in extra["source_lines"]:
        i = source["line_id"]
        pair = _citation_pair(entries[i - 1])
        if pair is None:
            return None
        sources[i] = {"line_id": i, **pair}
    if not cited.issubset(sources):
        return None
    saved["source_lines"] = [sources[i] for i in sorted(sources)]
    _reconcile_revisions(saved, entries, covered)
    _refresh_citation_links(saved, entries)
    saved.update(rolling=extra["rolling"], generated_at=extra["generated_at"],
                 rolling_coverage=_transcript_coverage(entries))
    return config.scrub_counterparty_name(summarize.render_summary_v2(saved)), saved


def _reconcile_revisions(summary: dict, entries: list[dict], covered: int = 0) -> None:
    """Apply the full summary's correction rules with one-based rolling citations."""
    import summarize

    sources = {r["line_id"]: r for r in summary.get("source_lines", [])}
    for i, right in enumerate(entries[1:], 1):
        if right.get("lang") != "en" or not right["original"].lower().startswith("correction"):
            continue
        # The two channels can finalize out of order. Never bind an earlier
        # citation to a different original at the same transcript position.
        group = [dict(entries[n - 1], line_id=n) for n in (i, i + 1)]
        if i + 1 < len(entries) and CANCEL_REQUEST.match(entries[i + 1]["original"]):
            group.append(dict(entries[i + 1], line_id=i + 2))
        if any(r["line_id"] <= covered and sources.get(r["line_id"], {}).get("original") != r["original"]
               for r in group) or not all(_citation_pair(r) for r in group):
            continue
        for n in summarize._reconcile_explicit_revisions(summary, group):
            if n not in sources:
                sources[n] = {"line_id": n, **_citation_pair(entries[n - 1])}
    if "source_lines" in summary:
        summary["source_lines"] = [sources[n] for n in sorted(sources)]


def _retract_excerpt(points: list[dict], line_id: int, source: str) -> bool:
    """Keep a literal retraction with the previous review quote, including after restart."""
    if not CANCEL_REQUEST.match(source) or len(source) > 500:
        return False
    import config
    for point in points:
        if (point["source_line_ids"] == [line_id - 1]
                and point["text"].startswith("Transcript excerpt (needs review) — ")):
            point["text"] += " " + config.scrub_counterparty_name(source)
            point["source_line_ids"].append(line_id)
            return True
    return False


def reconcile_publication(directory: Path, transcript: str) -> bool:
    """Keep the live notes under the caller's producer lease, flagging late turns."""
    saved = _complete_publication(directory)
    if saved is None:
        return False
    import summarize
    from post_job_runner import _atomic_write, _atomic_write_json

    structured, _ = saved
    marker = structured["rolling"]
    covered = marker.get("last_line_id")
    # Finalize can recover turns after Stop closed the feed. Translation
    # continuations are not separate turns, so use the transcript parser.
    entries = summarize.parse_transcript_text(transcript, citation_markers=True)
    changed = (type(covered) is int and "rolling_coverage" in structured
               and structured["rolling_coverage"] != _transcript_coverage(entries[:covered]))
    if not changed and "rolling_coverage" in structured and type(covered) is int:
        if _refresh_citation_links(structured, entries) and len(entries) == covered:
            _atomic_write_json(directory / "summary.json", structured)
    if type(covered) is int and (len(entries) > covered or changed):
        import config
        marker["complete"] = False
        # A short appended tail can be shown verbatim without another model
        # pass. Rolling citations start at one. No audio identity is implied.
        tail = entries[covered:]
        if (covered >= 0 and isinstance(structured.get("key_points"), list)
                and isinstance(structured.get("source_lines"), list)):
            short = len(tail) <= 5 and all(0 < len(row["original"]) <= 500 for row in tail)
            # For a long tail only check for a retraction of the last quote.
            for line_id, row in enumerate(tail if short else tail[:1], covered + 1):
                original = config.scrub_counterparty_name(row["original"])
                if changed or not _retract_excerpt(structured["key_points"], line_id, original):
                    if not short:
                        break
                    structured["key_points"].append({
                        "text": f"Transcript excerpt (needs review) — {original}",
                        "source_line_ids": [line_id],
                    })
                if pair := _citation_pair(row):
                    structured["source_lines"].append({"line_id": line_id, **pair})
        if not changed and "rolling_coverage" in structured:
            _reconcile_revisions(structured, entries, covered)
        text = config.scrub_counterparty_name(summarize.render_summary_v2(structured))
        _atomic_write_json(directory / "summary.json", structured)
        _PUBLISHED_COMPLETE.discard(directory.name)
        _atomic_write(directory / "summary.txt", text.rstrip() +
                      "\n(This summary does not cover the full transcript.)")
    return True


def _cited_items(**fields):
    properties = {name: {"type": kind} for name, kind in fields.items()}
    properties["source_line_ids"] = {
        "type": "array", "items": {"type": "integer"}, "minItems": 1}
    return {"type": "array", "items": {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False}}


_SUMMARY_FIELDS = {
    "decisions": _cited_items(text="string"),
    "open_items": _cited_items(text="string", owner=["string", "null"], due=["string", "null"]),
    "numbers": _cited_items(value="string", unit="string", what="string"),
    "risks": _cited_items(text="string"),
}
_SUMMARY_SCHEMA = {"type": "object", "properties": _SUMMARY_FIELDS,
                   "required": list(_SUMMARY_FIELDS), "additionalProperties": False}


def ollama_llm_factory(cancel_event, deadline):
    """Production model call: streamed, so it can stop at the next chunk when
    `cancel_event` is set or `deadline` (time.monotonic) passes."""
    def call(prompt: str) -> str:
        import config
        import ollama_client
        import translate
        from malbit_config import selected_llm_model
        from startup_context import ollama_endpoint

        model = selected_llm_model()
        remaining = max(1.0, deadline - time.monotonic())
        client = ollama_client.client(ollama_endpoint(), read_timeout_seconds=remaining)
        options = {"temperature": 0.1, "num_predict": _output_tokens()}
        if _runner_context() > 0:
            options["num_ctx"] = _runner_context()  # same runner as live translation
        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": _fit_prompt(prompt)}],
            "stream": True,
            "format": _SUMMARY_SCHEMA,
            "options": options,
        }
        if "qwen3" in model:
            kwargs["think"] = False  # qwen3 thinking-mode landmine
        def close_request():
            ollama_client.abort(client)   # shut the socket: Ollama stops generating

        parts = []
        # The first token only comes once the whole prompt has been read, so a
        # plain `for` over the stream cannot notice a cancel until then. Pull
        # it through live translation's relay, which polls `cancel_event` and
        # closes the connection at once, so a live line never waits for it.
        try:
            for chunk in translate._iter_with_inactivity_timeout(
                    client.chat(**kwargs), remaining,
                    cancel_event=cancel_event, cancel=close_request, deadline=deadline):
                try:
                    parts.append(chunk["message"]["content"] or "")
                except (KeyError, TypeError):
                    message = getattr(chunk, "message", None)
                    parts.append(getattr(message, "content", "") or "")
        except translate.MTCancelledError:
            raise JobCancelled("rolling summary cancelled")
        except translate.MTTimeoutError:
            raise TimeoutError("rolling summary deadline")
        if cancel_event.is_set():
            raise JobCancelled("rolling summary cancelled")
        return config.scrub_counterparty_name("".join(parts))

    return call


class RollingSession:
    """One meeting's RollingSummary plus its background stretch worker."""

    def __init__(self, session_id: str, session_dir: str, *, llm_factory=None,
                 clock=time.monotonic, on_update=None, **summary_options):
        # Bound whole rows before inference so transport trimming cannot
        # advance the saved cursor over unseen text.
        import rolling_summary
        overhead = len(rolling_summary._PROMPT.encode("utf-8"))
        summary_options["prompt_bytes"] = _prompt_byte_budget()
        summary_options.setdefault(
            "stretch_max_chars", min(STRETCH_CHARS, max(500, summary_options["prompt_bytes"] - overhead)))
        self.session_id = session_id
        self.session_dir = str(session_dir)
        self.clock = clock
        self._llm_factory = llm_factory or ollama_llm_factory
        self._on_update = on_update   # called with the UI message after each saved stretch
        self._cancel = threading.Event()
        self._deadline = 0.0
        self.rs = RollingSummary(self.session_dir, self._llm, **summary_options)
        self.gap = Gap("summary", session_id, clock)
        self._stretch_rows, self._stretch_chars = self.rs.stretch_min_rows, self.rs.stretch_max_chars
        self.rows: dict[int, dict] = {}   # line_id -> what summary.json needs to cite it
        self._line_of_uid: dict[str, int] = {}
        self._lock = threading.RLock()
        self._busy = threading.Lock()     # never more than one model call at a time
        self._closed = threading.Event()
        self._worker_running = False
        self.failures = 0     # model/parse failures since the last success
        self.delays = 0       # consecutive failed attempts (backoff step)
        self.retry_at = 0.0
        self._last_feed = clock()

    def meeting_idle(self) -> bool:
        """No new final for IDLE_FLUSH_SECONDS."""
        return self.clock() - self._last_feed >= IDLE_FLUSH_SECONDS

    def _spawn(self, fn) -> None:
        threading.Thread(target=fn, daemon=True, name="rolling-summary").start()

    def _llm(self, prompt: str):
        if len(prompt.encode("utf-8")) > _prompt_byte_budget():
            raise ValueError("rolling summary context shrank before inference")
        self._deadline += rolling_call_boundary()   # captions first: a gap between them, or a cancel
        return self._llm_factory(self._cancel, self._deadline)(prompt)

    # -- feed ------------------------------------------------------------
    def feed(self, *, uid, channel, speaker, lang, text, translation, start, end) -> None:
        """One committed final. `translation` is the English side for a Korean
        line ("" while pending or rejected -> the module marks it needs review);
        an English line is its own English side."""
        with self._lock:
            key = str(uid)
            if self._closed.is_set():
                return
            if key in self._line_of_uid:
                line_id = self._line_of_uid[key]
                row = self.rows[line_id]
                if (row["lang"] == lang == "ko" and row["source"] == text
                        and row["channel"] == channel and row["speaker"] == speaker
                        and self.rs.supply_translation(line_id, translation)):
                    row["translation"] = translation.strip()
                return
            line_id = len(self._line_of_uid) + 1
            self._line_of_uid[key] = line_id
            self._last_feed = self.clock()
            english = text if lang == "en" else (translation or "")
            self.rows[line_id] = {
                "uid": key, "channel": channel, "speaker": speaker, "source": text, "lang": lang,
                "translation": translation or "", "start": float(start or 0.0),
                "end": float(end or start or 0.0)}
            self.rs.add_row({"line_id": line_id, "speaker": speaker, "source": text,
                             "translation": english, "start_sec": start, "end_sec": end})

    # -- in-meeting stretches ---------------------------------------------
    def step(self, execute, quiet) -> str:
        """Try one stretch: idle | wait | ok | cancelled | failed."""
        self.rs.flush = self.meeting_idle()
        self._apply_slice()
        if self._closed.is_set():
            self.gap.idle()
            return "idle"
        if not self.rs.ready(first_stretch=True):
            self.gap.idle()
            # Rows are waiting for the stretch to fill or for the meeting to go
            # quiet: keep the worker alive so the idle flush can close them.
            return "wait" if self.rs.has_pending() else "idle"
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
            self._deadline = time.monotonic() + STRETCH_LLM_SECONDS
            try:
                return self.rs.summarise_next(cancel_event=cancel_event, first_stretch=True)
            finally:
                seen["cancelled"] = cancel_event.is_set()

        def cancelled() -> str:
            self.gap.cancelled()
            self.retry_at = self.clock() + self.gap.retry_after(QUIET_RETRY_SECONDS)
            return "cancelled"

        try:
            self._deadline = time.monotonic() + STRETCH_LLM_SECONDS
            try:
                done = self.gap.run(execute, operation)
            except JobCancelled:
                return cancelled()
            except JobDeferred as error:   # not admitted: try again soon, no growing backoff
                self.gap.deferred(error)
                self.retry_at = self.clock() + QUIET_RETRY_SECONDS
                return "cancelled"
            except Exception as error:
                self.gap.count("failed")
                self.gap.count("failed." + type(error).__name__)
                return self._failed()
            if done:
                self.failures = self.delays = 0
                self.retry_at = 0.0
                self.gap.finished()
                self._publish_update()
                return "ok"
            if seen["cancelled"]:
                return cancelled()
            self.gap.count("failed")
            return self._failed()
        finally:
            self._busy.release()

    def _apply_slice(self) -> None:
        """A starved worker tries a share of a normal stretch (see Gap)."""
        self.rs.stretch_min_rows = min(
            self._stretch_rows, max(2, int(self._stretch_rows * self.gap.slice)))
        self.rs.stretch_max_chars = min(
            self._stretch_chars, max(300, int(self._stretch_chars * self.gap.slice)))

    def _publish_update(self) -> None:
        """Hand the saved sections to the UI. Never raises: the notes on disk
        are the record, this is only the live view of them."""
        if self._on_update is None:
            return
        try:
            self._on_update(update_message(self.session_id, self.rs.assemble()))
        except Exception as error:
            print(f"[rolling-summary] live update skipped: {error}", flush=True)

    def _failed(self) -> str:
        delay = FAILURE_BACKOFF_SECONDS[min(self.delays, len(FAILURE_BACKOFF_SECONDS) - 1)]
        self.delays += 1
        self.failures += 1
        self.retry_at = self.clock() + delay
        return "failed"

    def kick(self, execute, quiet) -> None:
        """Start the worker if a stretch is ready and none is running."""
        with self._lock:
            if self._closed.is_set() or self._worker_running or not self.rs.has_pending():
                return
            self._worker_running = True
        self._spawn(lambda: self._loop(execute, quiet))

    def _loop(self, execute, quiet) -> None:
        try:
            while not self._closed.is_set():
                try:
                    outcome = self.step(execute, quiet)
                except Exception as error:   # a worker that dies is not restarted while nobody speaks
                    print(f"[rolling-summary] worker step failed: {error}", file=sys.stderr, flush=True)
                    outcome = "failed"
                with self._lock:
                    if outcome == "idle":
                        self._worker_running = False
                        return
                self._closed.wait(0.05 if outcome == "ok" else POLL_SECONDS)
        finally:
            with self._lock:
                self._worker_running = False

    def close(self) -> None:
        """No more stretches; stop the one in flight at its next chunk."""
        self._closed.set()
        self._cancel.set()

    # -- Stop --------------------------------------------------------------
    def finish(self, execute) -> dict:
        """Summarise only the unprocessed tail, once, under a deadline; on any
        failure return what is saved (assemble) instead of raising."""
        if self.rs.assemble()["pending_rows"] == 0:
            return self.rs.assemble()

        def operation(cancel_event):
            # The arbiter bounds admission separately from the model call.
            self._deadline = time.monotonic() + TAIL_LLM_SECONDS
            self._cancel = cancel_event
            return self.rs.finish(cancel_event=cancel_event)

        try:
            return execute(operation)
        except Exception:
            return self.rs.assemble()


# -- live view for the UI ------------------------------------------------------

def update_message(session_id: str, notes: dict) -> dict:
    """The `rolling_summary_update` wire message: the saved sections as short
    points (no timings or line ids), plus how many later lines are not yet
    summarised. Counterparty names are scrubbed like every other summary text."""
    import config

    def point(p):
        return {"text": config.scrub_counterparty_name(p["text"]),
                "owner": p.get("owner"), "due": p.get("due"),
                "needs_review": bool(p.get("needs_review"))}

    return {"type": "rolling_summary_update", "session_id": session_id,
            "sections": {s: [point(p) for p in notes[s]]
                         for s in ("decisions", "open_items", "numbers", "risks")},
            "pending_rows": notes["pending_rows"]}


# -- summary.txt / summary.json ------------------------------------------------

def _user_notes(directory: Path) -> list[tuple[float, str]]:
    """The notes the full-summary path feeds the model (notes_fusion's rule:
    shared, not deleted, non-blank body), as (created_at, body) oldest first.
    A missing or unreadable journal yields none; it never blocks publication."""
    try:
        from notes import NoteStore
        picked = [n for n in NoteStore(str(directory)).state().values()
                  if not n.deleted and n.visibility == "shared" and n.body.strip()]
        picked.sort(key=lambda n: (n.created_at, n.note_id))
        return [(n.created_at, n.body.strip()) for n in picked]
    except Exception:
        return []


def _structured(notes: dict, rows: dict, session_id: str, meeting_type: str, complete: bool,
                user_notes=(), *, recovered=False) -> dict:
    import config
    from malbit_config import selected_llm_model

    def item(point, **extra):
        text = config.scrub_counterparty_name(point["text"])
        if point["needs_review"]:
            text += " (needs review)"
        return {"text": text, "source_line_ids": list(point["source_line_ids"]), **extra}

    others = sorted(
        [item(p) for p in notes["numbers"]]
        + [item(dict(p, text="Risk: " + p["text"])) for p in notes["risks"]],
        key=lambda i: min(i["source_line_ids"] or [0]))
    # The user's own notes ride in key_points, uncited, so every reader that
    # already renders this shape shows them; no model call is involved.
    others += [{"text": f"[{time.strftime('%H:%M:%S', time.localtime(at))}] {body}",
                "source_line_ids": []} for at, body in user_notes]
    structured = {
        "decisions": [item(p) for p in notes["decisions"]],
        "action_items": [item(p, owner=config.scrub_counterparty_name(p["owner"]) if p.get("owner") else None,
                              due=p.get("due"))
                         for p in notes["open_items"]],
        "open_questions": [],
        "key_points": others,
        "dropped_uncited": 0,
    }
    try:
        import summarize
        structured = summarize._apply_glossary_post_pass(structured)  # same pass as the post-job
    except Exception:
        pass
    # Empty notes can hide a price or specification. Quote the source without
    # inferring a decision, even while the tail is still being processed.
    excerpts = structured["key_points"]
    # Direct citations must retain their original wording, including Korean.
    if notes.get("facts"):
        excerpts.extend(item(p) for p in notes["facts"])
        excerpts.sort(key=lambda p: min(p["source_line_ids"] or [float("inf")]))
    if (not recovered and any(r["source"].lower().startswith("correction") for r in rows.values())
            and all(i in rows for i in range(1, len(rows) + 1))):
        _reconcile_revisions(structured, [dict(rows[i], original=rows[i]["source"])
                                          for i in range(1, len(rows) + 1)])
        excerpts = structured["key_points"]
    # User notes have no citations. Earlier model points cover only the
    # processed prefix, so keep pending measurements visible beside them.
    cited = {i for section in ("decisions", "action_items", "key_points")
             for it in structured[section] for i in it["source_line_ids"]}
    has_points = (any(notes[s] for s in ("numbers", "decisions", "open_items"))
                  or any(not p["needs_review"] for p in notes["risks"]))
    # Quote omitted requests and deadlines without assigning an owner.
    # Keep the five-excerpt limit and quote explicit requirements even if
    # the model already processed their turns and reported other numbers.
    measurements, deadlines, untranslated, requests = [], [], [], []
    for line_id, row in rows.items():
        source = row["source"]
        if line_id in cited or len(source) > 500:
            continue
        if has_stated_quantity(source) and (
            recovered or not has_points or line_id > notes["last_line_id"]
            or standalone_requirement(source)
        ):
            measurements.append(line_id)
        elif re.search(r"\b(?:is due|are due|(?:submit|will)\b.{1,100}\b(?:by|before))\b"
                       r"|까지.{0,40}(?:해야|겠습니다|예정)", source, re.I):
            deadlines.append(line_id)
        elif (row.get("lang") == "ko" and row["translation"].strip() in {"", "…", "..."}
              and re.search(r"\d", source)):
            # Preserve the original amount without guessing a unit or currency.
            untranslated.append(line_id)
        elif re.search(r"\b(?:please|(?:can|could|would) you)\b|주세요|주시기 바랍니다", source, re.I):
            # An embedded modal in a conversational question is not itself
            # a request. Keep explicit requests, including named addressees.
            if re.match(r"^(?:how|why|what|which)\b[^,?!.]*\b(?:can|could|would) you\b", source, re.I):
                continue
            if not re.fullmatch(r"(?:can|could) you hear (?:me|us)(?: now)?[?.!]?", source, re.I):
                requests.append(line_id)
    # Keep closing requests ahead of earlier questions, then show them in meeting order.
    for line_id in sorted((measurements + deadlines + untranslated + requests[::-1])[:5]):
        excerpts.append({"text": "Transcript excerpt (needs review) — "
                         + config.scrub_counterparty_name(rows[line_id]["source"]),
                         "source_line_ids": [line_id]})
        cited.add(line_id)
        following = rows.get(line_id + 1)
        if following and _retract_excerpt(excerpts, line_id + 1, following["source"]):
            cited.add(line_id + 1)
    structured["source_lines"] = [
        {"line_id": i, "original": rows[i]["source"], "translation": rows[i]["translation"],
         **({"session_id": session_id, "utterance_id": f"utt_{rows[i]['uid']}",
             "channel": rows[i]["channel"], "audio_start": rows[i]["start"],
             "audio_end": rows[i]["end"], "speaker": config.scrub_counterparty_name(rows[i]["speaker"])}
            if "uid" in rows[i] else {})}
        for i in sorted(cited) if i in rows and _citation_pair(
            {"original": rows[i]["source"], "translation": rows[i]["translation"]}) is not None]
    structured.update(
        schema=1, mode="v2", model=selected_llm_model(),
        generated_at=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        rolling={"complete": complete, "last_line_id": notes["last_line_id"]})
    if session_id and len(rows) >= notes["last_line_id"]:
        structured["rolling_coverage"] = _coverage(
            (row["source"].strip(), row["translation"].strip() if row.get("lang") == "ko" else "")
            for i, row in rows.items() if i <= notes["last_line_id"])
    if meeting_type != "other":
        structured["meeting_type"] = meeting_type
    return structured


def _meeting_type(session_dir: Path) -> str:
    try:
        import summarize
        value = json.loads((session_dir / "session.json").read_text(encoding="utf-8")).get("meeting_type")
        return value if isinstance(value, str) and value in summarize._MEETING_TEMPLATES else "other"
    except Exception:
        return "other"


def _publish_notes(session_id: str, directory: Path, notes: dict, rows: dict, known: bool) -> dict:
    """Write summary.txt / summary.json for `notes` (no model call)."""
    complete = bool(known and notes["complete"])
    structured = _structured(notes, rows, session_id, _meeting_type(directory), complete,
                          _user_notes(directory))
    import config
    import summarize
    # The count belongs to this snapshot. Reconstructing it from a later
    # transcript would invalidate the exact text/JSON pairing at Stop.
    if notes["pending_rows"]:
        structured["rolling"]["pending_rows"] = notes["pending_rows"]
    text = config.scrub_counterparty_name(summarize.render_summary_v2(structured))
    from post_job_runner import _atomic_write, _atomic_write_json
    import session_lifecycle

    with session_lifecycle.artifact_producer(session_id):
        _atomic_write(directory / "summary.txt", text)
        _atomic_write_json(directory / "summary.json", structured)
    if complete:
        _PUBLISHED_COMPLETE.add(session_id)
    return {"text": text.rstrip() + "\n", "json": structured, "complete": complete}


def _announce(on_published, published) -> None:
    """Tell the UI. A failed announcement never costs the tail refresh."""
    if on_published is None:
        return
    try:
        on_published(published)
    except Exception as error:
        print(f"[rolling-summary] stop announcement skipped: {error}", flush=True)


def _export_summary(session_dir) -> None:
    """Summary.md joins the transcript in the meeting's folder as soon as
    summary.json is published, from this publish path itself (a Stop-time
    export that ran before the summary existed could not include it). Off this
    thread so the tail call that may follow starts at once; never raises."""
    def export() -> None:
        try:
            import meeting_export
            meeting_export.project_session(str(session_dir))
        except Exception as error:
            print(f"[rolling-summary] Summary.md export skipped: {error}", file=sys.stderr, flush=True)

    threading.Thread(target=export, daemon=True, name="summary-export").start()


def publish_at_stop(session_id: str, session_dir, rolling: RollingSession | None, execute,
                    on_published=None, *, on_final_start=None) -> dict | None:
    """Write summary.txt / summary.json from the rolling summary, at once.

    The saved sections are published first, with no model call and no wait
    (the in-flight stretch is cancelled, not waited for), so the summary is on
    disk within a moment of Stop. Only when later lines are still unsummarised
    is the one bounded tail call made, and its fuller notes then replace the
    first. `on_published(result)` is called after each write.

    Returns the last {"text", "json", "complete"}, or None when there is
    nothing to publish (switch off, no rows fed and no saved file) so today's
    post-Stop summary runs unchanged. `rolling` is None after a restart: the
    saved rolling_summary.json is assembled without any model call and is
    never claimed complete, because the rows that followed it are unknown.
    """
    if not ROLLING_SUMMARY:
        return None
    directory = Path(session_dir)
    if rolling is not None and rolling.session_id != session_id:
        rolling = None
    if rolling is not None:
        rolling.close()
        notes, rows, known = rolling.rs.assemble(), rolling.rows, True
    else:
        saved = RollingSummary.load(str(directory), None)
        if not os.path.exists(saved.path):
            return None
        notes, rows, known = saved.assemble(), {}, False
    if not any(notes.get(s) for s in ("decisions", "open_items", "numbers", "risks", "facts")) and not rows:
        return None

    def publish(current):
        # Only the complete publication starts a final job. A draft is still replaceable.
        if known and current["complete"] and on_final_start is not None:
            on_final_start()
        result = _publish_notes(session_id, directory, current, rows, known)
        _export_summary(directory)
        _announce(on_published, result)
        return result

    published = publish(notes)
    if rolling is None or not notes["pending_rows"]:
        return published
    refreshed = rolling.finish(execute)
    if (refreshed["pending_rows"], refreshed["last_line_id"]) != (
            notes["pending_rows"], notes["last_line_id"]):
        published = publish(refreshed)
    return published
