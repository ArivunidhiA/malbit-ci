"""Local pronunciation hints, never authoritative transcript replacements.

Mandarin readings are supplied as pronunciation aliases alongside their canonical
Han characters; tone marks and numbered Pinyin normalize to the same skeleton.
No model, dictionary download, cloud service or optional package is required.
"""
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

# Reviewed engineering pronunciations only. These affect candidate ranking, never
# ASR text, glossary replacement or authoritative learning records.
_PRONUNCIATIONS = {
    'wire test': ('wireless test',),
    'ppap': ('피팹', '피피에이피'),
    'tqp': ('티큐피',),
    'devr': ('dever',),
    'dv/pv': ('db/pb',),
    'test valve': ('테스트 밸브',),
}
_FOLD = str.maketrans({'ᄏ': 'ᄀ', 'ᄁ': 'ᄀ', 'ᄐ': 'ᄃ', 'ᄄ': 'ᄃ',
                      'ᄑ': 'ᄇ', 'ᄈ': 'ᄇ', 'ᄎ': 'ᄌ', 'ᄍ': 'ᄌ',
                      'ᅢ': 'ᅦ', 'ᅩ': 'ᅮ', 'ᆿ': 'ᆨ', 'ᆩ': 'ᆨ',
                      'ᇀ': 'ᆮ', 'ᇁ': 'ᆸ'})
_SOUNDEX_GROUPS = {
    char: str(index)
    for index, group in enumerate(('bfpv', 'cgjkqsxz', 'dt', 'l', 'mn', 'r'), 1)
    for char in group
}


@lru_cache(maxsize=8192)
def skeleton(text):
    text = unicodedata.normalize('NFD', text.casefold()).translate(_FOLD)
    # Digits immediately after Pinyin syllables denote tones; preserve physical
    # quantities such as 300 kPa rather than folding them into unrelated values.
    text = re.sub(r'(?<=[a-z])[1-5](?=\s|$)', '', text)
    return ''.join(char for char in text
                   if char.isalnum() and not unicodedata.combining(char))


def _grams(text):
    return frozenset(text[i:i + 2] for i in range(len(text) - 1))


def _soundex(text):
    text = ''.join(c for c in text.lower() if 'a' <= c <= 'z')
    if not text:
        return ''
    codes = [text[0]]
    last = _SOUNDEX_GROUPS.get(text[0], '')
    for char in text[1:]:
        code = _SOUNDEX_GROUPS.get(char, '')
        if code and code != last:
            codes.append(code)
        last = code
    return ''.join(codes)[:6]


class PhoneticShortlist:
    def __init__(self, glossary, *, aliases=None):
        self.pairs = tuple(glossary.items())
        self.forms = defaultdict(list)
        self.exact = defaultdict(set)
        self.grams = defaultdict(set)
        self.sounds = defaultdict(set)
        # Adjacent revisions share fragments. Keep the cache private to this
        # glossary snapshot so a hot reload cannot reuse its old candidates.
        self._fragment_scores = lru_cache(maxsize=256)(self._score_fragment)
        aliases = aliases or {}
        for index, (source, target) in enumerate(self.pairs):
            surfaces = (source, target, *aliases.get(source, ()), *aliases.get(target, ()),
                        *_PRONUNCIATIONS.get(source.casefold(), ()))
            for surface in surfaces:
                form = skeleton(surface)
                if not form:
                    continue
                grams = _grams(form)
                self.forms[index].append((form, grams))
                self.exact[form].add(index)
                for gram in grams:
                    self.grams[gram].add(index)
                sound = _soundex(surface)
                if sound:
                    self.sounds[sound].add(index)

    def query(self, text, *, limit=8):
        """Return at most eight canonical pairs, ordered by phonetic confidence.

        N-gram postings common to most of the vocabulary are skipped, bounding
        work on large families of numbered engineering part names.
        """
        if not text or limit <= 0:
            return []
        words = text.split()
        queries = {skeleton(' '.join(words[start:end]))
                   for start in range(len(words))
                   for end in range(start + 1, min(len(words), start + 3) + 1)}
        queries.discard('')
        scores = {}
        for query in queries:
            for index, score in self._fragment_scores(query):
                scores[index] = max(scores.get(index, 0), score)
        selected = sorted(scores, key=lambda index: (-scores[index], index))[:min(limit, 8)]
        return [self.pairs[index] for index in selected]

    def _score_fragment(self, query):
        scores = dict.fromkeys(self.exact.get(query, ()), 1.0)
        grams = _grams(query)
        counts = defaultdict(int)
        for gram in grams:
            posting = self.grams.get(gram, ())
            if len(posting) <= 64:
                for index in posting:
                    counts[index] += 1
        # English Soundex is complementary to Jamo/Pinyin character grams.
        sound_posting = self.sounds.get(_soundex(query), ())
        if len(sound_posting) <= 64:
            for index in sound_posting:
                counts[index] += 1
        for index, _ in sorted(counts.items(), key=lambda item: -item[1])[:24]:
            for _, candidate_grams in self.forms[index]:
                if not grams or not candidate_grams:
                    continue
                score = 2 * len(grams & candidate_grams) / (len(grams) + len(candidate_grams))
                if score >= 0.68:
                    scores[index] = max(scores.get(index, 0), score)
        return tuple(scores.items())
