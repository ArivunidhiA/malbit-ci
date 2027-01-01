"""Whisper shallow-fusion glossary-term biasing (2026-07-25, idea 6).

The principled inference-time replacement for PROMPT-based glossary biasing,
which was measured harmful on this exact task: feeding whisper's
`initial_prompt` a list of glossary/acronym terms caused autoregressive
repetition loops on Korean audio. See the notes in
sidecar/terminology.py on the original prompt behavior. Shallow
fusion instead boosts only the ONE next token that would CONTINUE a term the
decoder has already started generating — it can never conjure an unrelated
word into existence the way a prompt-level term list could, and it costs
nothing when no partial term match is in progress.

Patch surface (verified against the installed mlx-whisper 0.4.3):
`mlx_whisper.decoding.DecodingTask.__init__` builds `self.logit_filters` as a
plain list and stores `self.tokenizer`; `LogitFilter.apply(logits, tokens) ->
logits` is a simple, stable interface (mlx_whisper/decoding.py:286-299). This
module wraps `DecodingTask.__init__` (calls the original, then appends one
more filter) rather than reimplementing any whisper decode logic — the
smallest, most reversible patch that gets the job done. The patch applies to
EVERY decode, partials included; see `_patched_init` for the correction to an
earlier claim otherwise.

MEASURED 2026-08-08 — this lever is INERT on real meeting audio, and the
reason is structural. Replaying all 200 human-reviewed clips with the flag on
vs off (eval/replay_review_clips.py) produced a BYTE-IDENTICAL result:
0 of 200 clips changed text, every outcome bucket and both term counts
unchanged (accepted 170/170, targeted misheard 16/16, correct 9/9), with
`install_glossary_bias` returning True. That is the A/B this module's
CONTRACTS.md entry had been asking for since 2026-07-25, and the answer is
that it does nothing here.

Why: `collect_glossary_terms` yields protected terms then domain-glossary
ENGLISH keys — measured on the shipped glossary, all 50 collected terms are
ASCII and NOT ONE contains Hangul. The filter only boosts a token that
continues a term the decoder has ALREADY started emitting, so on Korean audio
no prefix ever matches and the filter cannot fire at all. It therefore cannot
address the Korean mishearings (초도가 -> 초등가, 해상 물류비 -> 해산 물류비)
that motivated looking at it, and it is NOT a replacement for Korean prompt
biasing — the two levers do not address the same failures. Making it help
Korean would mean feeding it Korean surfaces, which is a real change with its
own A/B, not a flag flip.
"""
from __future__ import annotations

from collections.abc import Mapping

DEFAULT_BIAS = 2.0
DEFAULT_MAX_TERMS = 50

_installed = False


class GlossaryBiasFilter:
    """A mlx_whisper LogitFilter (duck-typed, not subclassed, so this module
    has no import-time dependency on mlx_whisper — only install_glossary_bias()
    touches it, and only when actually enabled).

    Boosts the logit of the token that would CONTINUE a glossary term whenever
    the tokens generated so far end in a proper prefix of that term. Longest-
    match wins per step (never double-applies overlapping prefixes). O(1)
    dict lookup per step via a precomputed prefix->{next tokens} map, not a
    per-step re-scan of every term.
    """

    def __init__(self, term_token_seqs: list[tuple[int, ...]], bias: float = DEFAULT_BIAS):
        self._next_by_prefix: dict[tuple[int, ...], set[int]] = {}
        for seq in term_token_seqs:
            for i in range(len(seq)):
                prefix = seq[:i]
                self._next_by_prefix.setdefault(prefix, set()).add(seq[i])
        self._max_len = max((len(s) for s in term_token_seqs), default=0)
        self._bias = bias

    def apply(self, logits, tokens):
        if not self._next_by_prefix or self._max_len == 0:
            return logits
        import mlx.core as mx
        import numpy as np

        tok_np = np.array(tokens)  # (n_batch, seq_len)
        n_batch, seq_len = tok_np.shape
        hits: list[tuple[int, int]] = []  # (batch_row, token_id) to boost
        for b in range(n_batch):
            row = tok_np[b].tolist()
            matched = False
            for plen in range(min(self._max_len, seq_len), 0, -1):
                suffix = tuple(row[seq_len - plen:])
                nexts = self._next_by_prefix.get(suffix)
                if nexts:
                    hits.extend((b, t) for t in nexts)
                    matched = True
                    break  # longest match wins
            del matched
        if not hits:
            return logits
        bias_mask = np.zeros(logits.shape, dtype=np.float32)
        for b, t in hits:
            bias_mask[b, t] = self._bias
        return logits + mx.array(bias_mask)


def build_term_token_sequences(terms: list[str], tokenizer) -> list[tuple[int, ...]]:
    """Tokenize each term with a leading space (matching whisper's own
    mid-sentence-word convention, see DecodingTask._get_initial_tokens' use of
    `" " + prefix`), skipping anything that encodes to zero tokens."""
    seqs = []
    for term in terms:
        term = (term or "").strip()
        if not term:
            continue
        try:
            ids = tokenizer.encode(" " + term)
        except Exception:
            continue
        if ids:
            seqs.append(tuple(ids))
    return seqs


def collect_glossary_terms(term_engine, max_terms: int = DEFAULT_MAX_TERMS) -> list[str]:
    """Protected terms first (acronyms — the class of term the original
    prompt-biasing attractor-loop incidents were about), then domain-glossary
    English keys, capped. Order matters: if the cap trims the list, protected
    terms (the higher-stakes, do-not-mangle class) survive first."""
    terms: list[str] = []
    # An explicitly corrected proper name is safe pronunciation vocabulary,
    # not a general semantic rewrite.  Expose only its canonical target to the
    # decoder; the misheard surface remains post-decode match evidence.  The
    # existing bounded filter/feature gate still owns whether bias is enabled,
    # so this cannot weaken first-token admission or conjure an utterance. It
    # goes before the larger base list so the default cap cannot silently trim
    # the very terms the owner just taught the app.
    dictionary = getattr(term_engine, "user_dictionary", None) or {}
    for rule in dictionary.get("corrections", []) or []:
        if not isinstance(rule, Mapping) or rule.get("proper_noun") is not True:
            continue
        canonical = rule.get("to")
        if canonical and canonical not in terms:
            terms.append(canonical)
        if len(terms) >= max_terms:
            return terms
    for t in getattr(term_engine, "protected_terms", None) or []:
        if t and t not in terms:
            terms.append(t)
        if len(terms) >= max_terms:
            return terms
    glossary = getattr(term_engine, "glossary", None) or {}
    for en_term in glossary.keys():
        if en_term and en_term not in terms:
            terms.append(en_term)
        if len(terms) >= max_terms:
            break
    return terms


def install_glossary_bias(term_engine, bias: float | None = None,
                          max_terms: int | None = None, *, terms=None) -> bool:
    """Monkey-patch mlx_whisper.decoding.DecodingTask.__init__ to append a
    GlossaryBiasFilter built from `term_engine`'s protected/domain terms.
    Idempotent. The evaluator calls it only when a glossary filter is requested.
    Returns True if installed (or already installed), False if mlx_whisper
    isn't importable (e.g. a non-mlx backend) or there are no terms to bias.
    """
    global _installed
    if _installed:
        return True
    terms = (collect_glossary_terms(term_engine, max_terms or DEFAULT_MAX_TERMS)
             if terms is None else list(terms))
    if not terms:
        return False
    try:
        from mlx_whisper import decoding as _decoding
    except Exception:
        return False

    bias = DEFAULT_BIAS if bias is None else bias
    original_init = _decoding.DecodingTask.__init__

    def _patched_init(self, model, options):
        original_init(self, model, options)
        # CORRECTION 2026-08-08: this comment used to describe a final-only
        # gate ("uses options.prompt/options.prefix presence as the signal"),
        # and the module docstring claimed partials were never touched. No such
        # conditional was ever written — the filter is appended to EVERY
        # DecodingTask, partials included, and no test covered the claim.
        #
        # The unimplemented design was also wrong on its own terms: keying on
        # "a real initial_prompt is present" would have disabled biasing on
        # every KOREAN final decode, because Korean decodes carry no prompt at
        # the shipped defaults (MALBIT_STT_KO_PROMPT is off — see
        # stt._prompt_for). The lever meant to replace Korean prompt biasing
        # would have been inert on Korean by construction.
        #
        # Biasing partials is a COST concern, not a correctness one (a partial's
        # text is discarded once the final lands). It is left as-is rather than
        # "fixed" to match a comment, because the flag is off by default and
        # measured inert; if this ever ships on, gate it on something real
        # (a flag passed at install time) and measure the per-tick cost.
        try:
            term_seqs = build_term_token_sequences(terms, self.tokenizer)
            if term_seqs:
                self.logit_filters.append(GlossaryBiasFilter(term_seqs, bias=bias))
        except Exception:
            pass  # biasing is a quality nudge, never allowed to break decoding

    _decoding.DecodingTask.__init__ = _patched_init
    _installed = True
    return True


def _uninstall_for_tests() -> None:
    """Test-only: reset the idempotency guard so a test can re-install with a
    different term_engine. Does NOT unpatch DecodingTask.__init__ (the patch
    wraps, doesn't need reverting for correctness — a second install() call is
    just a no-op via `_installed`); this only resets the guard itself."""
    global _installed
    _installed = False
