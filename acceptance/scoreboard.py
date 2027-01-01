"""Score public replay observations from the rendered caption window."""

import hashlib
import json
import math
import platform
import random
import re
import subprocess
import tempfile
import unicodedata
from importlib import metadata
from itertools import pairwise
from pathlib import Path
from statistics import mean

from jiwer import cer, wer
from rapidfuzz.distance import Levenshtein
from sacrebleu.metrics import CHRF


ASR_REVISION = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
ASR_FILES = {
    "config.json": ("b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379", 268),
    "weights.safetensors": ("951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6", 1613977612),
}
TRANSLATION_MANIFEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
TRANSLATION_MANIFEST_PATH = "manifests/registry.ollama.ai/library/qwen3/8b"


def _normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def _file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _verify_model_blob(path, digest, *, size):
    if path.stat().st_size != size:
        raise ValueError(f"unexpected size for scoreboard model file {path.name}")
    if _file_digest(path) != digest:
        raise ValueError(f"unexpected digest for scoreboard model file {path.name}")
    return digest


def _verify_translation_blobs(cache, manifest):
    if hashlib.sha256(manifest).hexdigest() != TRANSLATION_MANIFEST:
        raise ValueError("unexpected Qwen manifest digest for the scoreboard")
    document = json.loads(manifest)
    blobs = set()
    for entry in (document["config"], *document["layers"]):
        digest = entry["digest"].removeprefix("sha256:")
        blobs.add(_verify_model_blob(cache / "blobs" / f"sha256-{digest}", digest, size=entry["size"]))
    return sorted(blobs)


def install_translation_manifest(home, manifest):
    """Install exact pinned bytes after provisioning and validating the runner's blobs."""
    cache = home / ".ollama/models"
    _verify_translation_blobs(cache, manifest)
    path = cache / TRANSLATION_MANIFEST_PATH
    if path.read_bytes() != manifest:
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / path.name
            staged.write_bytes(manifest)
            staged.replace(path)


def verify_model_cache(home):
    """Check the exact public model artifacts used by the baseline replay."""
    asr = home / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo"
    revision = (asr / "refs/main").read_text().strip()
    if revision != ASR_REVISION:
        raise ValueError("unexpected Whisper cache revision for the scoreboard")
    files = {
        name: _verify_model_blob(asr / "snapshots" / revision / name, digest, size=size)
        for name, (digest, size) in ASR_FILES.items()
    }
    mt = home / ".ollama/models"
    blobs = _verify_translation_blobs(mt, (mt / TRANSLATION_MANIFEST_PATH).read_bytes())
    return {
        "asr_cache_model": "mlx-community/whisper-large-v3-turbo",
        "asr_cache_revision": revision,
        "asr_cache_files_sha256": files,
        "translation_cache_model": "qwen3:8b",
        "translation_cache_manifest_sha256": TRANSLATION_MANIFEST,
        "translation_cache_blob_sha256": blobs,
    }


def _mixed_text(text, loanwords):
    for korean, english in loanwords:
        text = text.replace(korean, english)
    return text


def _pier(tagged_reference, hypothesis):
    # Score the tagged reference positions in the full word-level alignment.
    reference = []
    tagged = set()
    for index, span in enumerate(re.split(r"<tag ([^>]+)>", tagged_reference)):
        words = _normalized(span).split()
        if index % 2:
            tagged.update(range(len(reference), len(reference) + len(words)))
        reference.extend(words)
    if not tagged:
        return None
    words = _normalized(re.sub(r"([a-z0-9])(?=[가-힣])", r"\1 ", hypothesis, flags=re.I)).split()
    # The shared tail token keeps edits beyond the last annotated word outside its span.
    edits = Levenshtein.editops([*reference, "<end>"], [*words, "<end>"])
    return sum(edit.src_pos in tagged for edit in edits) / len(tagged)


def build_identity(commit, binary, model_cache):
    return {
        "source_commit": commit,
        "binary_sha256": _file_digest(binary),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hardware": {
            name: subprocess.check_output(["/usr/sbin/sysctl", "-n", name], text=True).strip()
            for name in ("hw.model", "hw.memsize", "hw.physicalcpu")
        },
        "scoring_schema": 4,
        "metric_versions": {name: metadata.version(name) for name in ("jiwer", "sacrebleu", "rapidfuzz")},
        **model_cache,
    }


def record_confirmation(rows, observation):
    """Keep the latest confirmed wording and first confirmation time per rendered row."""
    kind = observation["kind"]
    if observation["draft"] or kind not in {"source", "target"}:
        return
    language, text = observation["language"], observation["text"]
    key = observation.get("lineage") or (kind, language, text)
    first_seen = rows[key][3] if key in rows else observation["observedAt"]
    rows[key] = (kind, language, text, first_seen)


def _draft_erasure(drafts):
    characters_erased = 0
    words_erased = 0
    final_length = 0
    for revisions in drafts.values():
        if len(revisions) < 2 or revisions[-1][1] or not any(draft for _, draft in revisions):
            continue
        final_length += len(revisions[-1][0])
        text_revisions = (text.removesuffix("▍").rstrip() if draft else text for text, draft in revisions)
        for previous, current in pairwise(text_revisions):
            removed = _units_erased(previous, current)
            characters_erased += removed
            if removed:
                words_erased += _units_erased(previous.split(), current.split())
    if not final_length:
        return None, None, None
    return characters_erased, words_erased, characters_erased / final_length


def _units_erased(previous, current):
    for index, (old, new) in enumerate(zip(previous, current)):
        if old != new:
            return len(previous) - index
    return max(0, len(previous) - len(current))


def results_table(scores):
    def display(value, spec=""):
        return "—" if value is None else format(value, spec)

    lines = [
        "| Clip | ASR error | PIER | chrF++ | First final source vs EOF (s) | Words erased | Peak RSS (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for score in scores:
        error = next((f"{key.upper()} {score[key]:.1%}" for key in ("cer", "wer", "mer") if key in score), "—")
        if "unexpected_caption" in score:
            error = "Caption observed" if score["unexpected_caption"] else "Quiet"
        pier = display(score.get("pier"), ".1%")
        chrf = display(score.get("chrf_plus_plus"), ".2f")
        delay = display(score["first_source_delay_seconds"], ".3f")
        erased = display(score["draft_words_erased"])
        rss = score["peak_process_tree_kib"] / 1024
        lines.append(f"| {score['clip']} | {error} | {pier} | {chrf} | {delay} | {erased} | {rss:.0f} |")
    noise = [score["unexpected_caption"] for score in scores if "unexpected_caption" in score]
    if noise:
        lines.extend(["", f"Noise and silence clips with visible text: {sum(noise)}/{len(noise)} ({sum(noise) / len(noise):.1%})."])
    return "\n".join(lines) + "\n"


def paired_comparison(baseline, candidate):
    """Compare clip-aligned observations without treating missing values as zero."""
    if any(run.get("evidence_complete") is not True for run in (baseline, candidate)):
        raise ValueError("both scoreboard runs must have complete replay evidence")
    for key in ("scoring_schema", "metric_versions", "network_cut", "platform", "machine", "hardware"):
        if key not in baseline or key not in candidate or baseline[key] != candidate[key]:
            raise ValueError(f"scoreboard runs disagree on {key}")
        valid = type(baseline[key]) is bool if key == "network_cut" else bool(baseline[key])
        if not valid:
            raise ValueError(f"invalid scoreboard identity field: {key}")

    def index(run):
        rows = {row["clip"]: row for row in run["clips"]}
        if not rows or len(rows) != len(run["clips"]) or any(not isinstance(clip, str) or not clip.strip() for clip in rows):
            raise ValueError("scoreboard clip IDs must be nonempty and unique")
        return rows

    before, after = index(baseline), index(candidate)
    if before.keys() != after.keys():
        raise ValueError("scoreboard runs have different clip IDs")
    metrics = ("cer", "wer", "mer", "pier", "chrf_plus_plus", "first_source_delay_seconds",
               "first_translation_delay_seconds", "draft_words_erased", "normalized_draft_erasure",
               "peak_process_tree_kib", "unexpected_caption")
    pairs = {}
    totals = {}
    for clip, previous in sorted(before.items()):
        current = after[clip]
        audio_digest = previous["audio_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", audio_digest) or audio_digest != current["audio_sha256"]:
            raise ValueError(f"scoreboard audio hashes differ for {clip}")
        reference_keys = ("kind", "direction", "source_reference", "translation_reference")
        if previous["kind"] == "mixed":
            reference_keys += ("pier_reference", "loanwords")
        for key in reference_keys:
            if key not in previous or key not in current or previous[key] != current[key]:
                raise ValueError(f"scoreboard reference differs for {clip}: {key}")
        for metric in metrics:
            left, right = previous.get(metric), current.get(metric)
            label = f"{previous['kind']}/{previous['direction']}/{metric}"
            if metric in previous or metric in current:
                totals[label] = totals.get(label, 0) + 1
            if left is None or right is None:
                continue
            if not math.isfinite(left) or not math.isfinite(right):
                raise ValueError(f"nonfinite scoreboard measurement for {clip}: {metric}")
            pairs.setdefault(label, []).append((left, right))

    results = {}
    for label, values in sorted(pairs.items()):
        left, right = zip(*values)
        deltas = [b - a for a, b in values]
        interval = None
        if len(values) > 1:
            rng = random.Random(0)
            estimates = sorted(mean(rng.choices(deltas, k=len(values))) for _ in range(2000))
            interval = [estimates[50], estimates[1949]]
        results[label] = {
            "pairs": len(values), "eligible_clips": totals[label], "baseline": mean(left), "candidate": mean(right),
            "delta": mean(deltas), "delta_ci95": interval,
        }
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compare two matched Malbit scoreboard reports.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        results = paired_comparison(
            json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()),
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, indent=2, allow_nan=False))


def score_clip(clip, sources, targets, drafts, *, input_end, peak_kib, visible_text=()):
    language, target_language = clip.direction.split("-")
    source = " ".join(text for text, _ in sources)
    target = " ".join(text for text, _ in targets)
    ref, hyp = _normalized(clip.source), _normalized(source)
    characters_erased, words_erased, normalized_erasure = _draft_erasure(drafts)
    has_korean = any("HANGUL" in unicodedata.name(char, "") for char in target)
    has_english = any(char.isascii() and char.isalpha() for char in target)
    target_matches = has_korean if target_language == "ko" else has_english and not has_korean

    def delay(rows):
        return (rows[0][1] - input_end) / 1000 if rows and input_end is not None else None

    result = {
        "clip": clip.path.stem,
        "kind": clip.kind,
        "direction": clip.direction,
        "audio_sha256": _file_digest(clip.path),
        "source_reference": clip.source,
        "translation_reference": clip.translation_reference,
        "rendered_source": source,
        "rendered_translation": target,
        "draft_observation_scope": "rendered transcript rows observed through confirmation",
        "rendered_drafts": {language: list(revisions) for language, revisions in drafts.items()},
        "first_source_delay_seconds": delay(sources),
        "first_translation_delay_seconds": delay(targets),
        "draft_characters_erased": characters_erased,
        "draft_words_erased": words_erased,
        "normalized_draft_erasure": normalized_erasure,
        "peak_process_tree_kib": peak_kib,
    }
    if clip.kind == "noise":
        result["unexpected_caption"] = bool(visible_text or source or target)
    elif clip.kind == "mixed":
        mixed_tokens = r"([가-힣])"
        ref = _normalized(_mixed_text(clip.source, clip.loanwords))
        hyp = _normalized(_mixed_text(source, clip.loanwords))
        result["mer"] = wer(re.sub(mixed_tokens, r" \1 ", ref), re.sub(mixed_tokens, r" \1 ", hyp))
        result["pier_reference"] = clip.pier_reference
        result["loanwords"] = dict(clip.loanwords)
        result["pier"] = _pier(_mixed_text(clip.pier_reference, clip.loanwords), hyp)
    else:
        if language == "ko":
            result["cer"] = cer(ref.replace(" ", ""), hyp.replace(" ", ""))
        else:
            result["wer"] = wer(ref, hyp)
        result["chrf_plus_plus"] = (
            CHRF(word_order=2).sentence_score(target, [clip.translation_reference]).score
            if target_matches else 0.0
        )
    return result


if __name__ == "__main__":
    main()
