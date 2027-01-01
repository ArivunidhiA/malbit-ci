"""Text-aware EOS grace; acoustic silence remains the required trigger."""
import re

_NUMBER_ONSET = re.compile(r"(?:\d+(?:[.,]\d+)?|[-+])\s*$")
_UNIT_ONSET = re.compile(r"\d+(?:[.,]\d+)?\s*(?:kP?|m|ba?|N)\s*$")
_KO_COMPLETE = re.compile(r"(?:습니다|됩니다|합니다|없습니다|있습니다|세요|해요|돼요|나요|까요)[.!?。！？]*$")


def endpoint_silence_ms(language, committed_text, pending_text=""):
    pending = (pending_text or "").strip()
    text = f"{committed_text or ''} {pending}".strip()
    if not text or _NUMBER_ONSET.search(text) or _UNIT_ONSET.search(text):
        return 750
    if language == "ko":
        # An unstable draft can turn a Korean continuation into an apparent ending.
        return 380 if not pending and _KO_COMPLETE.search(text) else 750
    if language == "en":
        return 380
    if language == "zh" and text.endswith(("。", "！", "？", ".", "!", "?")):
        return 380
    return 750
