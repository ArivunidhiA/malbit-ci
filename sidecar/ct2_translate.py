"""CT2 fast-draft translation tier (plan `docs/plans/2026-08-17/07-mt.md`
WP-M7; master-checklist items 18/30, 47-if-time).

An OPTIONAL, draft-tier-ONLY CPU int8 NMT engine via CTranslate2, running
Helsinki-NLP's opus-mt-tc-big-{ko-en,en-ko} models entirely off the Metal
queue that Whisper (mlx-whisper) and qwen3 (Ollama) already contend for.
CTranslate2 has no Apple GPU path at all (`Device` enum is `{CPU, CUDA}`
upstream) -- that is the point: a CPU-only tier is the only kind that can run
concurrently with the two GPU tenants instead of queuing behind them.

NEVER authoritative. `main.py`'s `_run_final_translation` reads
`self.translator` (the Ollama/qwen3 `OllamaTranslator`) exclusively and never
imports this module -- the committed/final line is untouched by this file's
existence. This engine only ever fills the optional, best-effort
`draft_mt`/`draft_retract` caption tier (`main.py::_init_draft_translator`,
`MALBIT_DRAFT_MT=ct2`), the same seam `qwen-tiny` already occupies. Default
is `off`; nothing here runs unless an operator explicitly sets
`MALBIT_DRAFT_MT=ct2`.

Terminology strategy -- MEASURED, not assumed (2026-08-19, real corpus: 35
real protected/glossary-term hits drawn from `recordings/*/utterances.jsonl`
+ 46 constructed-but-realistic sentences for terms absent from the available
recordings, n=81 after excluding 8 accidental substring matches found by
cross-checking against `terminology._compile_term`'s own word-boundary
regex):

  * Tagging the source with the SAME `[[P0]]`/`[[G0]]` placeholders the
    Ollama/qwen3 path uses and asking CT2 to translate the tagged string
    survived the SentencePiece tokenize/decode round trip verbatim in only
    40/81 (49%) of cases -- WORSE than not tagging at all.
  * Sending the plain, UNTAGGED source and applying
    `TerminologyEngine.substitute_terms()` (direct post-hoc glossary
    enforcement -- the same strategy `MarianTranslator` in `translate.py`
    already uses, for the same underlying reason: this model family mangles
    bracket-delimited sentinel tokens it never saw in training) measured
    ~75% survival on the same clean 81-item set once natural passthrough is
    counted.

So: this engine sends the model the RAW untagged source and enforces
`domain_glossary.json` pairs post-hoc via `substitute_terms()`. It does
**not** implement the `[[P*]]` placeholder contract, and it does **not**
guarantee `protected_terms.json` acronym survival the way the FINAL tier
does -- that is a measured, disclosed, best-effort property of the DRAFT
line only. Invariant 4 ("Protected terms ... must pass through untranslated")
is a statement about the product's committed/final output, which this module
never produces; it continues to hold exactly as before, enforced by
`OllamaTranslator`'s placeholder protect->translate->restore on the qwen3
final tier, unmodified by anything in this file.

Optional dependency, same pattern as `MarianTranslator` in `translate.py`:
`ctranslate2` and `sentencepiece` are imported lazily on first use, and
`is_available()` reports `False` (never raises) when either package or the
configured model directory is missing -- setting `MALBIT_DRAFT_MT=ct2`
without ever installing/staging the model degrades to "no draft", not a
crash.

Model provenance for anyone re-provisioning `MALBIT_CT2_MODEL_DIR`: the
Hugging Face repos named by the plan (`Helsinki-NLP/opus-mt-tc-big-ko-en` /
`...-en-ko`) convert "successfully" through the standard
`ct2-transformers-converter` (HF `transformers`) path but the converted
model is silently wrong for this repo family -- its packaged `vocab.json`
does not correspond 1:1 with `source.spm`'s own piece ids (confirmed by
direct inspection: `source.spm.id_to_piece(256)` is a Korean piece,
`vocab.json`'s / the converted model's index 256 is an unrelated English
piece), so every Korean input decodes to near-total `<unk>` and the model
free-runs into repetition-loop garbage. This reproduces identically through
plain `transformers.MarianTokenizer` + `MarianMTModel.generate()`, so it is
not a CTranslate2-specific bug. The models actually measured (and the ones
`MALBIT_CT2_MODEL_DIR` should be staged with) were converted from the
ORIGINAL Marian-format Tatoeba-Challenge release archives
(`object.pouta.csc.fi/Tatoeba-MT-models/{kor-eng,eng-kor}/opusTCv20210807-
sepvoc_transformer-big_2022-07-28.zip`, the same "Original Model" link on
each HF model card) via CTranslate2's OWN native `ct2-opus-mt-converter`,
after reformatting that archive's plain (one-token-per-line) `.src.vocab` /
`.trg.vocab` files into the `"token": id` shape CTranslate2's Marian-format
vocab parser expects (it otherwise only understands the older
`token: id`-per-line YAML vocab shape, not this newer archive's plain-list
format) -- same weights, same CC-BY-4.0 license, correct wiring. This is a
one-time, offline, dev/research provisioning step, never a production
runtime network call (see `docs/NETWORK.md`; zero-egress in every
production code path in this module).
"""
import os
import threading

from model_access_policy import refuse_real_model
from terminology import TerminologyEngine
from translate_validators import (
    _has_repetition_loop,
    has_meaningful_source,
    has_min_hangul,
)

# Item 18/30 (17 Aug speed catalog / plan 07 WP-M7): CT2 int8 fast-draft
# tier. Off unless MALBIT_DRAFT_MT=ct2 (see main.py::_init_draft_translator);
# this module does nothing on import and nothing at process start on its
# own -- the flag gates construction, not just use.
CT2_MODEL_DIR = ""


# P-core thread pool sizing (plan WP-M7 Phase B: "inter_threads=1,
# intra_threads<=4"). inter_threads=1 because this tier only ever serves one
# request at a time per direction (the caller is the single-flight draft-MT
# worker, see main.py's _LatestDraftMTWorker) -- a second translation stream
# has nothing to parallelize across.
CT2_INTRA_THREADS = 4
# Measured 2026-08-19 (Phase A corpus, int8/CPU, M-series P-cores): beam=4
# stayed well inside the Phase A p95<=300ms admission bar and reads
# materially better than beam=1 (greedy) on the same sentences, so the
# extra beam width is spent rather than banked as idle latency headroom.
CT2_BEAM_SIZE = 4
# A draft caption is a short utterance-at-a-time line, never a paragraph;
# this bounds worst-case decode time the same way translate.py's
# _token_cap_for_duration bounds the Ollama final tier.
CT2_MAX_DECODING_LENGTH = 160

DIRECTIONS = ("ko-en", "en-ko")


class _DirectionEngine:
    """One loaded CT2 model plus its source/target SentencePiece tokenizers,
    for a single translation direction. Construction is the only place that
    touches disk/loads weights; `translate()` is pure CPU inference."""

    def __init__(self, translator, sp_src, sp_tgt):
        self._translator = translator
        self._sp_src = sp_src
        self._sp_tgt = sp_tgt

    def translate(self, text: str, *, beam_size: int,
                  max_decoding_length: int) -> str:
        pieces = self._sp_src.encode(text, out_type=str)
        if not pieces:
            return ""
        results = self._translator.translate_batch(
            [pieces], beam_size=beam_size,
            max_decoding_length=max_decoding_length,
        )
        hypotheses = results[0].hypotheses
        if not hypotheses:
            return ""
        return self._sp_tgt.decode(hypotheses[0])


class CT2Translator:
    """Optional CT2 int8 NMT fast-draft engine implementing the same
    `translate_draft(text, direction) -> str` contract as
    `OllamaTranslator.translate_draft` and `MarianTranslator` in
    translate.py: best-effort, returns "" on ANY failure, never a source
    passthrough, never raises. DRAFT TIER ONLY -- see module docstring."""

    name = "ct2"

    def __init__(self, term_engine: TerminologyEngine,
                 model_dir: str | None = None):
        self.term_engine = term_engine
        self._model_dir = CT2_MODEL_DIR if model_dir is None else model_dir
        self._lock = threading.Lock()
        self._engines: dict[str, _DirectionEngine | None] = {}
        # Mirrors OllamaTranslator._draft_translate_failures /
        # MarianTranslator's exception-to-TranslationError pattern: a
        # best-effort tier still counts its own failures rather than
        # swallowing them silently.
        self.translate_failures = 0

    # -- availability -----------------------------------------------------

    def _direction_dir(self, direction: str) -> str | None:
        if not self._model_dir:
            return None
        candidate = os.path.join(self._model_dir, direction)
        required = ("model.bin", "source.spm", "target.spm")
        if not all(os.path.exists(os.path.join(candidate, f)) for f in required):
            return None
        return candidate

    def is_available(self, direction: str | None = None) -> bool:
        """True when ctranslate2/sentencepiece import successfully AND the
        configured model directory has the files a direction needs. With no
        `direction`, True if ANY direction is usable."""
        try:
            import ctranslate2  # noqa: F401
            import sentencepiece  # noqa: F401
        except Exception:
            return False
        if direction is not None:
            return self._direction_dir(direction) is not None
        return any(self._direction_dir(d) is not None for d in DIRECTIONS)

    # -- lazy per-direction engine construction ----------------------------

    def _get_engine(self, direction: str) -> _DirectionEngine | None:
        if direction in self._engines:
            return self._engines[direction]
        with self._lock:
            if direction in self._engines:
                return self._engines[direction]
            model_dir = self._direction_dir(direction)
            if model_dir is None:
                self._engines[direction] = None
                return None
            try:
                import ctranslate2
                import sentencepiece as spm
            except Exception:
                self._engines[direction] = None
                return None
            # M-65-style seam (see MarianTranslator._get_pipeline in
            # translate.py): the last product-owned point before a REAL CT2
            # model may load. A controlled test double (an injected fake
            # `ctranslate2` module) stays usable; the genuine library is
            # refused under MALBIT_FORBID_REAL_MODELS=1 so a test that
            # forgets to fake this out fails loudly instead of quietly
            # loading real weights.
            translator_cls = getattr(ctranslate2, "Translator", None)
            refuse_real_model(
                "CT2/CTranslate2", model_dir,
                real=str(getattr(translator_cls, "__module__", "")
                          ).startswith("ctranslate2"),
            )
            try:
                translator = ctranslate2.Translator(
                    model_dir, device="cpu",
                    inter_threads=1, intra_threads=CT2_INTRA_THREADS,
                )
                sp_src = spm.SentencePieceProcessor()
                sp_src.Load(os.path.join(model_dir, "source.spm"))
                sp_tgt = spm.SentencePieceProcessor()
                sp_tgt.Load(os.path.join(model_dir, "target.spm"))
            except Exception:
                self._engines[direction] = None
                return None
            engine = _DirectionEngine(translator, sp_src, sp_tgt)
            self._engines[direction] = engine
            return engine

    # -- translation --------------------------------------------------------

    def translate_draft(self, text: str, direction: str) -> str:
        """Best-effort CPU NMT draft translation for the volatile caption
        tier. Returns "" on ANY validator failure or missing dependency/
        model -- a draft is never a passthrough of the source, and a
        misconfigured/absent CT2 install degrades this tier to inert rather
        than crashing the pipeline (see is_available()).

        Terminology: the plain source goes to the model (measured better
        than the [[P*]] placeholder path for this engine -- see module
        docstring), then `term_engine.substitute_terms()` enforces
        `domain_glossary.json` pairs post-hoc. `protected_terms.json`
        acronym survival on this tier is a measured, best-effort property
        (~75%), not the FINAL tier's structural guarantee.
        """
        if direction not in DIRECTIONS:
            return ""
        if not has_meaningful_source(text):
            return ""
        engine = self._get_engine(direction)
        if engine is None:
            return ""
        try:
            raw = engine.translate(
                text, beam_size=CT2_BEAM_SIZE,
                max_decoding_length=CT2_MAX_DECODING_LENGTH,
            )
        except Exception:
            self.translate_failures += 1
            return ""
        raw = (raw or "").strip()
        if not raw:
            return ""
        if _has_repetition_loop(raw):
            self.translate_failures += 1
            return ""
        try:
            restored = self.term_engine.substitute_terms(raw, direction)
        except Exception:
            self.translate_failures += 1
            return ""
        restored = (restored or "").strip()
        if not restored:
            return ""
        # Symmetric to OllamaTranslator.translate_draft's own en-ko script
        # guard: never surface raw Latin as a Korean draft line.
        if direction == "en-ko" and not has_min_hangul(restored):
            return ""
        return restored
