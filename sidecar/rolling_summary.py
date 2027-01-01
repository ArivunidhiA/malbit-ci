"""Rolling (in-meeting) summary: summarise stretches of committed finals while
the meeting runs, save running sections to disk, and at Stop summarise only
the unprocessed tail.

Standalone: the caller injects `llm(prompt) -> str | dict` (an on-device
model) and feeds committed finals through `add_row`. Nothing here talks to a
network, the live loop or the Stop path.

Guarantees: a stretch is either fully verified and atomically saved, or it
stays unprocessed (LLM error/timeout, cancel, malformed output, save error)
with the saved file untouched. `assemble()` never calls the LLM.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading

FILE_NAME = "rolling_summary.json"
SECTIONS = ("decisions", "open_items", "numbers", "risks")
_SAVED_SECTIONS = (*SECTIONS, "facts")
_TITLES = {"facts": "Key points", "decisions": "Decisions", "open_items": "Open items",
           "numbers": "Numbers", "risks": "Risks"}
_PENDING = {"", "…", "..."}  # missing / untranslated sentinel
_UNITS = {
    "mm", "cm", "m", "km", "um", "µm", "nm", "kg", "g", "mg", "lb", "lbs", "t",
    "pcs", "pc", "ea", "units", "psi", "bar", "kpa", "kilopascal", "kilopascals", "mpa", "pa", "v", "ma",
    "hz", "khz", "mhz", "ms", "sec", "min", "hr", "hrs", "hours", "days",
    "weeks", "months", "usd", "krw", "eur", "ppm", "rpm", "l", "ml", "cc",
    "lpm", "%", "°c", "°f", "n", "kn", "w", "kw",
}
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_NUM_UNIT = re.compile(r"(\d+(?:[.,]\d+)*)\s*(%|°\s?[cCfF]|[^\W\d_]+)")

_PROMPT = """You are taking running notes of a live bilingual meeting. Summarise ONLY the excerpt below.
Each line looks like "L12|speaker|text"; the "L12|" tag is a line label, not speech. Korean lines appear as their English translation when one exists.
Respond with JSON only, in this shape (any list may be empty):
{{"decisions": [{{"text": "...", "source_line_ids": [12]}}],
 "open_items": [{{"text": "...", "owner": "name or null", "due": "date as stated or null", "source_line_ids": [13]}}],
 "numbers": [{{"value": "1200", "unit": "pcs", "what": "what it refers to", "source_line_ids": [14]}}],
 "risks": [{{"text": "...", "source_line_ids": [15]}}]}}
Rules: write English. Copy numbers, units, part numbers, names and dates EXACTLY as stated; never compute or round. Cite the line ids (integers, e.g. 12) that support every item. State only what the cited lines say; do not invent. Owner and due date only if stated. Skip small talk.

EXCERPT:
{excerpt}
"""


def has_stated_quantity(text: str) -> bool:
    """Identify source excerpts with an explicit unit or currency."""
    return bool(re.search(r"[$€₩]\s*\d", text)) or any(
        unit.lower().replace(" ", "") in _UNITS
        or unit.lower() in {"euro", "euros", "dollar", "dollars", "won", "원", "달러", "유로"}
        for _, unit in _NUM_UNIT.findall(text))


def _fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _norm_digits(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", s)


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", _norm_digits(s)).lower()


def _dedupe_key(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


def _parse_ids(raw) -> list[int]:
    if not isinstance(raw, list):
        raise ValueError("source_line_ids must be a list")
    ids = []
    for v in raw:
        if isinstance(v, bool):
            raise ValueError("bad line id")
        if isinstance(v, int):
            ids.append(v)
        elif isinstance(v, str) and re.fullmatch(r"L?\d+", v.strip()):
            ids.append(int(v.strip().lstrip("L")))
        else:
            raise ValueError("bad line id")
    return ids


def parse_llm_output(raw) -> dict:
    """-> {section: [raw item dict with parsed `ids`]}; ValueError if the
    shape is wrong (the stretch then counts as failed)."""
    if isinstance(raw, str):
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
        a, b = raw.find("{"), raw.rfind("}")
        if a < 0 or b < a:
            raise ValueError("no JSON object")
        raw = json.loads(raw[a:b + 1])
    if not isinstance(raw, dict) or not any(k in raw for k in SECTIONS):
        raise ValueError("wrong shape")
    out = {}
    for sec in SECTIONS:
        items = raw.get(sec, [])
        if not isinstance(items, list):
            raise ValueError(f"{sec} must be a list")
        out[sec] = []
        for it in items:
            if not isinstance(it, dict):
                raise ValueError("item must be an object")
            it = dict(it, ids=_parse_ids(it.get("source_line_ids")))
            if sec == "numbers":
                if it.get("value") in (None, "") or isinstance(it.get("value"), (dict, list)):
                    raise ValueError("number needs value")
            elif not isinstance(it.get("text"), str):
                raise ValueError("item needs text")
            out[sec].append(it)
    return out


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _identifier_digit(match: re.Match) -> bool:
    prefix = match.string[:match.start()]
    if re.search(r"(?:\b(?:USD|EUR|KRW)|\dx)$", prefix, re.I):
        return False
    return bool(re.search(r"[A-Za-z][-_]?$", prefix))


_DEADLINE = re.compile(r"The ([\w /-]+) (?:is|are) due [\w /-]+[.]?", re.I)
_SPECIFICATION = re.compile(
    r"The ([\w /-]+) must (?:remain|stay|be) (?:at|below|above|under|over) "
    r"(\d+(?:\.\d+)?)\s*(%|°?[a-z]+)[.]?", re.I)


def standalone_requirement(text: str) -> bool:
    """A stated constraint alone does not establish an assignment or decision."""
    if re.search(r"\b(?:agreed|approved|decided|will|please)\b", text, re.I):
        return False
    spec = _SPECIFICATION.fullmatch(text)
    return bool(_DEADLINE.fullmatch(text) or (spec and spec[3].lower() in _UNITS))


def _verify(sec: str, it: dict, by_id: dict[int, dict]) -> dict | None:
    """General checks only: every cited id is in the stretch, and every
    number / number+unit in the point is present in the cited lines."""
    ids = sorted(set(it["ids"]))
    if not ids or any(i not in by_id for i in ids):
        return None
    cited = [by_id[i] for i in ids]
    if (sec in {"decisions", "open_items"} and len(cited) == 1
            and standalone_requirement(cited[0]["source"])):
        return None
    # A reported deadline alone does not establish that this meeting
    # decided it. The publisher retains uncited deadlines as excerpts.
    if sec == "decisions" and len(cited) == 1:
        source = cited[0]["source"]
        if (re.search(r"\b(?:is|are) due\b", source, re.I)
                and not re.search(r"\b(?:agreed|decided|approved)\b", source, re.I)):
            return None
    hay = " ".join(f"{r['source']} {r['translation']}" for r in cited)
    nums = {_norm_digits(n) for n in _NUM.findall(hay)}
    if sec == "numbers":
        # A model code such as S6 or AB-16 cannot establish a standalone
        # quantity. Check the original speech before relying on translation.
        value = _s(it["value"])
        if _NUM.fullmatch(value):
            matches = [m for r in cited for m in _NUM.finditer(r["source"])
                       if _norm_digits(m.group()) == _norm_digits(value)]
            if matches and all(map(_identifier_digit, matches)):
                return None
        text = " ".join(x for x in (value, _s(it.get("unit")), "-" if it.get("what") else "",
                                    _s(it.get("what"))) if x)
    else:
        text = _s(it["text"])
    if not text:
        return None
    scan = " ".join([text, _s(it.get("owner")), _s(it.get("due"))])
    if any(_norm_digits(n) not in nums for n in _NUM.findall(scan)):
        return None
    # number+unit adjacency; skipped when a cited line lacks a translation
    # (a Korean source cannot be checked against an English unit word).
    if not any(r["pending"] for r in cited):
        compact = _compact(hay)
        pairs = [(n, u) for n, u in _NUM_UNIT.findall(scan) if u.lower().replace(" ", "") in _UNITS]
        if sec == "numbers" and _s(it.get("unit")):
            pairs.append((_s(it["value"]), _s(it["unit"])))
        for n, u in pairs:
            if not re.search(r"(?<![\d.,])" + re.escape(_compact(n + u)), compact):
                return None
    review = [r for r in cited if r["pending"]]
    for r in review:
        text += f' (source: "{r["source"][:200]}")'
    point = {"text": text, "source_line_ids": ids,
             "start_sec": min(r["start"] for r in cited),
             "end_sec": max(r["end"] for r in cited),
             "needs_review": bool(review)}
    if sec == "open_items":
        # The speaker label is not evidence that the speaker owns the task.
        # Check each field against the cited words sent to the model.
        for field in ("owner", "due"):
            value = _s(it.get(field))
            pattern = rf"(?<!\w){re.escape(value)}(?!\w)"
            point[field] = value if value and any(
                re.search(pattern, r["text"], re.I) for r in cited) else None
    if sec == "numbers":
        point.update(value=_s(it["value"]), unit=_s(it.get("unit")), what=_s(it.get("what")))
        # A required limit is distinct from a measurement at the same value.
        if not review and len(cited) == 1:
            source = cited[0]["source"]
            spec = _SPECIFICATION.fullmatch(source)
            if (spec and spec[3].lower() in _UNITS
                    and _compact(spec[2]) == _compact(point["value"])
                    and _compact(spec[3]) == _compact(point["unit"])):
                point["text"] = source
        # A correct duration can still turn into a false total when the
        # paraphrase drops its cadence. Keep the cited wording for rates.
        if not review and point["unit"].lower() in {
            "second", "seconds", "minute", "minutes", "min", "hour", "hours", "hr", "hrs", "day", "days",
        }:
            rate = (rf"(?<![\d.,]){re.escape(point['value'])}\s*{re.escape(point['unit'])}"
                    r"(?:\s+(?:a|an|per|each|every)\s+|\s*/\s*)(?:hour|day|shift|week|month|year)\b")
            lines = [r["text"] for r in cited if re.search(rate, r["text"], re.I)]
            if lines:
                wording = " ".join(lines)
                point.update(text=wording, what=wording, needs_review=True)
    return point


CANCEL_REQUEST = re.compile(r"^cancel (?:that|the previous) (?:request|instruction)(?:[.!](?:\s|$)|$)", re.I)


def corrected_quantity(old: str, correction: str) -> str | None:
    """Match the same sentence with one integer explicitly replaced."""
    change = re.fullmatch(r"correction[:,]\s+([^.!?;\n]+),\s+not (\d+)[.!]?", correction, re.I)
    if not change:
        return None
    current, previous = change.groups()
    numbers = list(re.finditer(r"(?<!\S)\d+(?=\s|$)", current))
    if len(numbers) != 1:
        return None
    number = numbers[0]
    prior = current[:number.start()] + previous + current[number.end():]
    if old.rstrip(".!").casefold() != prior.casefold():
        return None
    return current


_DAY = r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"


def revised_action(old: str, correction: str) -> tuple[str, str | None, str | None] | None:
    """Return a corrected order or an explicit owner transfer for the same work."""
    if old.lower().startswith("order "):
        current = corrected_quantity(old, correction)
        if current:
            return current[0].upper() + current[1:] + ".", None, None
    task = rf"(\w+) will ([^.!?;\n]+) by {_DAY}"
    before = re.fullmatch(task + r"[.!]?", old, re.I)
    after = re.fullmatch(r"correction[:,]\s+" + task + r" instead of (\w+)[.!]?", correction, re.I)
    if (before and after and before[1].casefold() == after[4].casefold()
            and before[2].casefold() == after[2].casefold()):
        return f"{after[1]} will {after[2]} by {after[3]}.", after[1], after[3]
    return None


def cancelled_shipment(text: str) -> str:
    """The exact prior instruction revoked by a dated cancellation and hold."""
    match = re.fullmatch(
        r"cancel the (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday) shipment[.!]\s+"
        r"do not ship (the [\w -]+?) (?:until|before) [^.!?;\n]+[.!]?", text.strip(), re.I)
    if not match:
        return ""
    return f"Ship {match[2]} on {match[1]}".casefold()


def shipping_hold(text: str) -> bool:
    if cancelled_shipment(text):
        return True
    return bool(re.fullmatch(
        r"(?:no,\s*)?(?:please\s+)?(?:do not|don['’]t|never)\s+ship\b[^.!?;\n]*[.!]?",
        text.strip(), re.I))


def shipping_reply(lines: list[str]) -> str:
    """A question or an explicit denial does not turn a hold into agreement."""
    if not lines or not shipping_hold(lines[-1]):
        return ""
    if all(line.endswith("?") or re.fullmatch(
            r"we (?:did not|didn['’]t) agree to ship[^.!?;]*[.!]?", line, re.I)
           for line in lines[:-1]):
        return lines[-1]
    return ""


def _retain_shipping_hold(sections: dict, row: dict) -> None:
    # Keep the source as a review quote, never infer acceptance or an owner.
    if not shipping_hold(row["source"]):
        return
    ids = [row["id"]]
    revoked = cancelled_shipment(row["source"])
    for sec in ("decisions", "open_items", "risks"):
        sections[sec] = [
            p for p in sections[sec] if p["source_line_ids"] != ids
            and not (revoked and p["source_line_ids"] == [row["id"] - 1]
                     and p["text"].strip().rstrip(".!").casefold() == revoked)]
    sections["risks"].append({
        "text": row["source"], "source_line_ids": ids, "start_sec": row["start"],
        "end_sec": row["end"], "needs_review": True,
    })


def _flag_cancelled_request(sections: dict, row: dict) -> None:
    """Keep an explicit retraction beside the preceding claim for review."""
    if not CANCEL_REQUEST.match(row["text"]):
        return
    current = row["id"]
    prior = [p for sec in ("open_items", "decisions") for p in sections[sec]
             if p["source_line_ids"] == [current - 1]]
    if len(prior) != 1:
        return
    claim = prior[0]
    for sec in ("open_items", "decisions", "risks"):
        sections[sec] = [
            p for p in sections[sec] if p is not claim
            and not (p["source_line_ids"] == [current] and CANCEL_REQUEST.match(p["text"]))
        ]
    sections["risks"].append({
        "text": f'{row["text"]} (previous note: {claim["text"]})',
        "source_line_ids": [current - 1, current],
        "start_sec": claim["start_sec"], "end_sec": row["end"], "needs_review": True,
    })


def _merge(points: list[dict]) -> list[dict]:
    merged: dict[tuple[str, str, str], dict] = {}
    for p in points:
        k = (_dedupe_key(p["text"]), _s(p.get("owner")).casefold(), _s(p.get("due")).casefold())
        m = merged.get(k)
        if m is None:
            merged[k] = dict(p, source_line_ids=list(p["source_line_ids"]))
            continue
        m["source_line_ids"] = sorted(set(m["source_line_ids"]) | set(p["source_line_ids"]))
        m["start_sec"] = min(m["start_sec"], p["start_sec"])
        m["end_sec"] = max(m["end_sec"], p["end_sec"])
        m["needs_review"] = m["needs_review"] or p["needs_review"]
    return list(merged.values())


def explicit_brief(rows: list[dict]) -> dict | None:
    """Extract a short standalone brief only when every turn has one clear role."""
    if not 2 <= len(rows) <= 5:
        return None
    sections = {s: [] for s in _SAVED_SECTIONS}
    subjects = set()
    for row in rows:
        text = row["text"]
        if (row["pending"] or len(text) > 160 or len(row["source"]) > 160
                or re.search(r"\b(?:not|never|cancel|instead|correction|agreed|approved|decided|if|unless|but)\b",
                             text, re.I)):
            return None
        point = {"text": text, "source_line_ids": [row["id"]],
                 "start_sec": row["start"], "end_sec": row["end"], "needs_review": False}
        if re.fullmatch(r"Please (?:share|send|provide|confirm|check|review) [\w /-]+[.!]?", text, re.I):
            if row["source"] != text:
                if (not re.fullmatch(r"[\w /-]+(?:주세요|주시기 바랍니다)[.!]?", row["source"])
                        or re.search(r"않|말아|금지|취소|정정|마세요", row["source"])
                        or _NUM.findall(row["source"]) != _NUM.findall(text)):
                    return None
                # A translated request cannot establish the task or its owner.
                sections["facts"].append(dict(point, text=row["source"], needs_review=True))
            else:
                sections["open_items"].append(dict(point, owner=None, due=None))
            continue
        elif row["source"] != text:
            return None
        elif task := re.fullmatch(
                rf"([A-Z][a-z]{{2,}}) will ((?:send|share|provide|submit) the [a-zA-Z -]+) by {_DAY}[.]?", text):
            if task[1] in {"They", "She", "You", "Who", "Someone", "Everyone", "Nobody"}:
                return None
            subject = task[2]
            body = subject[0].upper() + subject[1:] + "."
            sections["open_items"].append(dict(point, text=body, owner=task[1], due=task[3]))
        elif due := _DEADLINE.fullmatch(text):
            subject = due[1]
            sections["facts"].append(dict(point, what=subject))
        else:
            spec = _SPECIFICATION.fullmatch(text)
            if not spec or spec[3].lower() not in _UNITS:
                return None
            subject = spec[1]
            sections["numbers"].append(dict(point, value=spec[2], unit=spec[3], what=subject))
        key = _dedupe_key(subject)
        if key in subjects:
            return None
        subjects.add(key)
    return sections


def _render(sections: dict, pending_rows: int) -> str:
    out = []
    for sec in _SAVED_SECTIONS:
        if sec == "facts" and not sections[sec]:
            continue
        out.append(f"## {_TITLES[sec]}")
        for p in sections[sec]:
            line = f"- [{_fmt_time(p['start_sec'])}] {p['text']}"
            if sec == "open_items":
                extra = [f"owner: {p['owner']}" if p.get("owner") else "",
                         f"due: {p['due']}" if p.get("due") else ""]
                extra = "; ".join(x for x in extra if x)
                line += f" ({extra})" if extra else ""
            line += " (L" + ", L".join(str(i) for i in p["source_line_ids"]) + ")"
            if p["needs_review"]:
                line += " (needs review)"
            out.append(line)
        if not sections[sec]:
            out.append("- (none)")
        out.append("")
    if pending_rows:
        out.append(f"({pending_rows} later lines not yet summarised)")
    return "\n".join(out).rstrip() + "\n"


class RollingSummary:
    def __init__(self, session_dir: str, llm, *, stretch_min_rows: int = 20,
                 stretch_max_chars: int = 6000, prompt_bytes: int | None = None):
        self.session_dir = str(session_dir)
        self.llm = llm
        self.stretch_min_rows = stretch_min_rows
        self.stretch_max_chars = stretch_max_chars
        self.prompt_bytes = prompt_bytes
        self.last_line_id = 0
        self.flush = False  # nobody is adding lines: any unprocessed row is ready
        self.sections: dict[str, list] = {s: [] for s in _SAVED_SECTIONS}
        self._buf: dict[int, dict] = {}
        self._lock = threading.RLock()
        self._run_lock = threading.Lock()

    @property
    def path(self) -> str:
        return os.path.join(self.session_dir, FILE_NAME)

    @classmethod
    def load(cls, session_dir: str, llm, **kw) -> "RollingSummary":
        rs = cls(session_dir, llm, **kw)
        try:
            with open(rs.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rs.sections = {s: list(data["sections"].get(s, [])) for s in _SAVED_SECTIONS}
            rs.last_line_id = int(data["last_line_id"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            rs.sections, rs.last_line_id = {s: [] for s in _SAVED_SECTIONS}, 0
        return rs

    # -- input -----------------------------------------------------------
    def add_row(self, row: dict) -> None:
        tr = _s(row.get("translation"))
        r = {"id": int(row["line_id"]), "speaker": _s(row.get("speaker")),
             "source": _s(row.get("source")),
             "translation": "" if tr in _PENDING else tr,
             "pending": tr in _PENDING,
             "start": float(row.get("start_sec") or 0.0),
             "end": float(row.get("end_sec") or row.get("start_sec") or 0.0)}
        r["text"] = r["translation"] or r["source"]
        with self._lock:
            if r["id"] > self.last_line_id:
                self._buf.setdefault(r["id"], r)

    def supply_translation(self, line_id: int, translation: str) -> bool:
        """Fill a pending row without racing extraction or blocking a caption."""
        text = _s(translation)
        if text in _PENDING or not self._run_lock.acquire(blocking=False):
            return False
        try:
            with self._lock:
                row = self._buf.get(line_id)
                if not row or not row["pending"]:
                    return False
                row.update(translation=text, text=text, pending=False)
                return True
        finally:
            self._run_lock.release()

    def _pending_rows(self) -> list[dict]:
        return [self._buf[i] for i in sorted(self._buf)]

    def _stretch(self, take_all: bool) -> list[dict]:
        rows, size = [], 0
        for r in self._pending_rows():
            size += len(r["text"]) + 12
            if rows and not take_all and (
                    size > self.stretch_max_chars
                    or (len(rows) >= self.stretch_min_rows and not self.flush)):
                break
            rows.append(r)
        return rows

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._buf)

    def ready(self, *, first_stretch: bool = False) -> bool:
        with self._lock:
            rows = self._pending_rows()
            return ((self.flush and bool(rows)) or len(rows) >= self.stretch_min_rows or (
                bool(rows) and sum(len(r["text"]) + 12 for r in rows) >= self.stretch_max_chars)
                or (first_stretch and self.last_line_id == 0 and len(rows) >= 5
                    and not any(row["pending"] for row in rows[:5])))

    # -- processing ------------------------------------------------------
    def summarise_next(self, cancel_event=None, *, first_stretch: bool = False) -> bool:
        return self._run(False, cancel_event, first_stretch=first_stretch)

    def _run(self, take_all: bool, cancel_event, *, persist=True, first_stretch=False) -> bool:
        with self._run_lock:  # one stretch at a time; add_row stays unblocked during the LLM call
            with self._lock:
                early = first_stretch and not take_all and not self.ready() and self.ready(first_stretch=True)
                rows = self._stretch(take_all)
                if early:
                    rows = rows[:5]
            if not rows or (cancel_event is not None and cancel_event.is_set()):
                return False
            # Only advance through whole rows actually sent, including at Stop.
            lines = []
            used = len(_PROMPT.format(excerpt="").encode("utf-8"))
            for row in rows:
                line = f"L{row['id']}|{row['speaker'] or '?'}|{row['text']}"
                used += len(line.encode("utf-8")) + bool(lines)
                if self.prompt_bytes is not None and used > self.prompt_bytes:
                    break
                lines.append(line)
            if not lines:
                return False
            rows = rows[:len(lines)]
            whole_meeting = (take_all or early) and not self.last_line_id and len(rows) == len(self._buf)
            new = explicit_brief(rows) if whole_meeting else None
            if new is None:
                excerpt = "\n".join(lines)
                try:
                    raw = self.llm(_PROMPT.format(excerpt=excerpt))
                    if cancel_event is not None and cancel_event.is_set():
                        return False
                    parsed = parse_llm_output(raw)
                except Exception:  # LLM error/timeout or malformed output: stretch stays unprocessed
                    return False
                by_id = {r["id"]: r for r in rows}
                new = {s: list(self.sections[s]) for s in _SAVED_SECTIONS}
                for sec in SECTIONS:
                    for it in parsed[sec]:
                        p = _verify(sec, it, by_id)
                        if p:
                            new[sec].append(p)
            if cancel_event is not None and cancel_event.is_set():
                return False
            for row in rows:
                _flag_cancelled_request(new, row)
                _retain_shipping_hold(new, row)
            last = rows[-1]["id"]
            try:
                if persist:
                    self._save(new, last)
            except OSError:
                return False
            with self._lock:
                self.sections, self.last_line_id = new, last
                for i in [i for i in self._buf if i <= last]:
                    del self._buf[i]
            return True

    def _save(self, sections: dict, last_line_id: int) -> None:
        os.makedirs(self.session_dir, exist_ok=True)
        payload = json.dumps({"version": 1, "last_line_id": last_line_id, "sections": sections},
                             ensure_ascii=False, indent=1)
        fd, tmp = tempfile.mkstemp(dir=self.session_dir, prefix=".rolling_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            dfd = os.open(self.session_dir, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass

    # -- output ----------------------------------------------------------
    def assemble(self) -> dict:
        """Merge saved sections and flag an adjacent pending cancellation without inference."""
        with self._lock:
            # A Stop timeout must not leave the last saved instruction
            # active when the next unprocessed line explicitly cancels it.
            sections = self.sections.copy()
            following = self._buf.get(self.last_line_id + 1)
            if following:
                _flag_cancelled_request(sections, following)
            for row in self._buf.values():
                _retain_shipping_hold(sections, row)
            secs = {s: _merge(sections[s]) for s in _SAVED_SECTIONS}
            pending = len(self._buf)
            return {**secs, "last_line_id": self.last_line_id, "pending_rows": pending,
                    "complete": pending == 0, "text": _render(secs, pending)}

    def finish(self, cancel_event=None, *, persist=True) -> dict:
        """Summarise one bounded prefix of the pending tail (none if empty)."""
        if self._buf:
            self._run(True, cancel_event, persist=persist)
        return self.assemble()


def nonbinding_brief_context(texts) -> bool:
    """Explicitly labelled examples cannot establish a meeting commitment."""
    pattern = (r"\b(?:the )?(?:next|following) (?:(?:one|two|three|four|five|\d+) )?"
               r"(?:sentence|statement|line|item)s? (?:is|are|will be) (?:only |just )?"
               r"(?:examples?|hypothetical|fictional|not (?:actual |real |meeting )?"
               r"(?:assignments?|commitments?))\b"
               r"|\b(?:ignore|disregard|do not act on) (?:the )?(?:next|following) "
               r"(?:sentence|statement|line|item)s?\b"
               r"|(?:다음|아래).{0,12}(?:문장|발언|항목).{0,12}(?:예시|가정)")
    return any(re.search(pattern, str(text), re.I) for text in texts)
