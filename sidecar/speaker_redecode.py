"""Bound speaker history bias to trusted technical units, never prior sentences."""
import re
import unicodedata


def technical_terms(history, known_terms, *, max_tokens=24):
    text = unicodedata.normalize('NFC', ' '.join(part for part in history if isinstance(part, str)))
    result, seen, budget = [], set(), 0
    for term in known_terms:
        if not isinstance(term, str):
            continue
        term = unicodedata.normalize('NFC', term.strip())
        if not term or len(term.split()) > 6 or any(char in term for char in '.!?\n'):
            continue
        key = term.casefold()
        if key in seen or not re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', text, re.IGNORECASE):
            continue
        # UTF-8 bytes upper-bound byte-tokenizer output, including a separator.
        # This short bias list must stay <=24 tokens even for rare acronyms.
        cost = len(term.encode('utf-8')) + 1
        if budget + cost > max_tokens:
            continue
        budget += cost
        seen.add(key)
        result.append(term)
    return result
