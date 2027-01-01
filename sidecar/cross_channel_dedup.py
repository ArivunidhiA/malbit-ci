"""Bounded capture-time echo dedup; independent local additions survive."""
from collections import deque
from difflib import SequenceMatcher
import json
import re
import unicodedata


def _tokens(text):
    return re.findall(r"[\w]+", unicodedata.normalize("NFKC", text).casefold())


def suppression_trace(channel: str, start_sample: int, end_sample: int, text: str) -> str:
    """Serialize the local recorder's suppressed-echo diagnostic line."""
    return json.dumps({
        "type": "cross_channel_dedup", "suppressed_echo": True,
        "channel": channel,
        "audio_start_sample": start_sample,
        "audio_end_sample": end_sample,
        "text": text,
    }, ensure_ascii=False)


class CrossChannelDedup:
    def __init__(self):
        self._system = deque(maxlen=128)

    def reset(self):
        self._system.clear()

    def observe(self, channel, text, start_s, *, session_id=None):
        tokens = _tokens(text)
        if channel == "system":
            self._system.append((session_id, start_s, tokens))
            return False
        if channel != "mic" or len(tokens) < 3:
            return False
        for session, start, reference in reversed(self._system):
            if session != session_id or not 0 <= round((start_s - start) * 16000) <= 14400:
                continue
            # A shared short phrase is weak evidence. Also retain a mic turn
            # with novel words: text similarity alone cannot distinguish
            # double-talk from a garbled copy of remote speech.
            if len(reference) < 3 or set(tokens) - set(reference):
                continue
            if SequenceMatcher(None, reference, tokens, autojunk=False).ratio() >= 0.78:
                return True
        return False
