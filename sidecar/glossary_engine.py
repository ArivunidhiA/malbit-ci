"""Immutable compiled candidate index; authoritative regexes validate boundaries.

The trie is a prefilter only: it never changes replacement priority, case policy,
or the source-only glossary policy owned by terminology.GlossarySnapshot.
"""
from functools import lru_cache


def _matching_fold(text):
    # Python re.IGNORECASE additionally equates dotless/dotted I with ASCII I.
    # Keep this prefilter at least as permissive as the authoritative regex.
    return text.casefold().replace("ı", "i").replace("i\u0307", "i")


class CompiledGlossary:
    def __init__(self, terms):
        self.root = {}
        for index, term in enumerate(terms):
            node = self.root
            for char in _matching_fold(term):
                node = node.setdefault(char, {})
            node.setdefault(None, []).append(index)

    def candidates(self, text):
        text = _matching_fold(text)
        found = set()
        for start in range(len(text)):
            node = self.root
            for position in range(start, len(text)):
                node = node.get(text[position])
                if node is None:
                    break
                found.update(node.get(None, ()))
        return found


@lru_cache(maxsize=16)
def compile_glossary(digest, lang, terms):
    """Cache by immutable glossary identity and matching direction/language."""
    return CompiledGlossary(terms)
