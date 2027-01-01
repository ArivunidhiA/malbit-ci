"""Second-thought revision manager (V23, Meeting Plan V2 — see
docs/research/2026-07-14/03-realtime-streaming.md §4).

Korean is verb-final and subject-dropping: the predicate/subject that pins the
English clause often arrives in the NEXT utterance, which the original isolated
translation could not see. When a new final lands, this manager checks whether
the PREVIOUS finalized line is a good revision candidate (now that the following
utterance exists as context) and, if so, hands back a job the MT worker runs at
GPU-idle. The result replaces the line in place (retranslation UX).

Pure trigger/bookkeeping logic — the actual model call is translate_revision in
translate.py — so this is fully unit-testable without Ollama.
"""
from __future__ import annotations

import time as _time

# Korean connective (non-final) endings — a clause ending in one of these was
# grammatically mid-thought when translated in isolation. Mirrors main.py's
# _KO_CONNECTIVE_ENDINGS (kept local so revision.py has no import into main).
_KO_CONNECTIVE_ENDINGS = (
    "고", "서", "아서", "어서", "여서", "는데", "ㄴ데", "은데", "인데",
    "니까", "으니까", "면", "으면", "지만", "며", "으며", "거나", "든지",
    "면서", "는데도", "라서", "라고", "다고", "냐고", "자고",
)


def _ko_ends_connective(text: str) -> bool:
    tail = (text or "").strip().rstrip(" .,!?…。！？")
    return tail.endswith(_KO_CONNECTIVE_ENDINGS)


class RevisionManager:
    def __init__(self, *, cap: int = 1, max_age_sec: float = 20.0,
                 qe_hook=None):
        """`cap` = max revisions per line; `max_age_sec` = never revise a line
        older than this; `qe_hook(src, mt, direction) -> bool` optionally adds a
        quality-driven trigger (None = disabled)."""
        self.cap = int(cap)
        self.max_age_sec = float(max_age_sec)
        self._qe_hook = qe_hook
        self.reset()

    def reset(self):
        self._ring: list[dict] = []          # last few finalized lines
        self._revisions: dict = {}           # uid -> count already emitted

    def record(self, uid, src: str, mt: str, direction: str, *, cut_reason: str = "cap",
               ts: float | None = None):
        """Register a just-finalized line. Keeps a short ring (last 3)."""
        self._ring.append({
            "uid": uid, "src": src, "mt": mt, "direction": direction,
            "cut_reason": cut_reason, "ts": _time.time() if ts is None else ts,
        })
        self._ring = self._ring[-3:]

    def _triggers(self, entry: dict) -> bool:
        src = entry["src"]
        if entry["direction"] == "ko-en" and _ko_ends_connective(src):
            return True
        if entry.get("cut_reason") == "cap":
            return True
        if self._qe_hook is not None:
            try:
                if self._qe_hook(src, entry["mt"], entry["direction"]):
                    return True
            except Exception:
                pass
        return False

    def candidate(self, now: float | None = None) -> dict | None:
        """Return a revision job for the second-to-last line (the one that now
        has a following utterance) if it triggers, hasn't hit the cap, and isn't
        too old. Otherwise None. The job carries everything translate_revision
        needs."""
        if len(self._ring) < 2:
            return None
        now = _time.time() if now is None else now
        target = self._ring[-2]
        following = self._ring[-1]
        uid = target["uid"]
        if self._revisions.get(uid, 0) >= self.cap:
            return None
        if (now - target["ts"]) > self.max_age_sec:
            return None
        # A sentinel/empty prior translation is refilled by the nightly pass, not
        # a live revision (nothing to compare against for the no-op guard).
        if not (target["mt"] or "").strip() or target["mt"] == "…":
            return None
        if target["direction"] != following["direction"]:
            return None  # a direction flip is a topic break, not a continuation
        if not self._triggers(target):
            return None
        preceding = self._ring[-3]["src"] if len(self._ring) >= 3 else None
        return {
            "kind": "revision",
            "uid": uid,
            "src": target["src"],
            "prev_translation": target["mt"],
            "following_src": following["src"],
            "preceding_src": preceding,
            "direction": target["direction"],
            "rev": self._revisions.get(uid, 0) + 1,
        }

    def mark_emitted(self, uid, new_mt: str):
        """Record that a revision was emitted for `uid` (counts toward the cap)
        and update the ring so a later revision compares against the new text."""
        self._revisions[uid] = self._revisions.get(uid, 0) + 1
        for e in self._ring:
            if e["uid"] == uid:
                e["mt"] = new_mt
