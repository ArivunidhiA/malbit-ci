"""Fixed shared source resources; data only, never output/request authority."""
import copy
import hashlib
import json
import re
from pathlib import Path

RESOURCE_SHA256 = "5357a0cca998541dc36b469bff87c499e681720e92fe1f6449d6fa47eb7e2739"
_RESOURCE_PATH = Path(__file__).with_name("minutes-generation-resources.v1.json")
_RESOURCE_FIELDS = frozenset({
    "resource_schema", "extract_prompt", "live_extract_prompt", "merge_segments_intro",
    "merge_candidates_intro", "minutes_schema", "policy_revision",
    "korean_prompt", "korean_schema", "consolidate_prompt",
    "reconcile_prompt", "reconcile_schema", "regroup_prompt", "regroup_schema",
    "screen_prompt", "screen_schema",
})


def _pairs(rows):
    result = {}
    for key, value in rows:
        if key in result:
            raise ValueError("duplicate fixed minutes resource field")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError("nonfinite fixed minutes resource scalar")


def _load():
    with _RESOURCE_PATH.open("rb") as handle:
        raw = handle.read(65537)
    if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != RESOURCE_SHA256:
        raise ValueError("fixed minutes resource build identity mismatch")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                       parse_constant=_nonfinite)
    if (type(value) is not dict or set(value) != _RESOURCE_FIELDS
            or value["resource_schema"] != "malbit.minutes-generation-resources.v1"
            or type(value["minutes_schema"]) is not dict
            or type(value["korean_schema"]) is not dict
            or type(value["reconcile_schema"]) is not dict
            or type(value["regroup_schema"]) is not dict
            or type(value["screen_schema"]) is not dict
            or any(type(value[key]) is not str for key in _RESOURCE_FIELDS
                   - {"minutes_schema", "korean_schema", "reconcile_schema",
                      "regroup_schema", "screen_schema"})
            or any(value["live_extract_prompt"].count(tag) != 1
                   for tag in ("{open_delimiter}", "{body}", "{close_delimiter}"))
            or any(value["screen_prompt"].count(tag) != 1
                   for tag in ("{terms}", "{lines}"))
            or value["regroup_prompt"].count("{bullets}") != 1
            or value["regroup_prompt"].count("{max_topics}") < 1
            or value["reconcile_prompt"].count("{topics}") != 1
            or value["reconcile_prompt"].count("{bullets}") != 1
            or value["reconcile_prompt"].count("{max_topics}") != 1
            or value["korean_prompt"].count("{lines_json}") != 1
            or value["consolidate_prompt"].count("{bullets}") != 1
            or value["consolidate_prompt"].count("{max_topics}") != 1
            or value["merge_candidates_intro"].count("{candidate_count}") != 1):
        raise ValueError("fixed minutes resource shape mismatch")
    return value


_RESOURCE = _load()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def schema():
    return copy.deepcopy(_RESOURCE["minutes_schema"])


def extract_prompt():
    return _RESOURCE["extract_prompt"]


def live_extract_prompt():
    return _RESOURCE["live_extract_prompt"]


def korean_schema():
    return copy.deepcopy(_RESOURCE["korean_schema"])


def korean_prompt(lines_json, *, retry_instructions="", headings_only=False):
    # str.replace, not format: the prompt text carries literal JSON braces.
    # Keep the shared prefix cacheable. Insert instructions before untrusted input.
    template = _RESOURCE["korean_prompt"]
    if headings_only:
        # The pinned examples all teach sentence endings, never title phrases.
        start = template.index("Examples (invented):")
        template = template[:start] + template[template.index("Rules:", start):]
    if retry_instructions:
        prefix, data = template.rsplit("Input:\n", 1)
        template = prefix + retry_instructions + "Input:\n" + data
    return template.replace("{lines_json}", lines_json)


def consolidate_prompt(bullets, *, max_topics):
    # str.replace, not format: the prompt text carries literal JSON braces.
    return (_RESOURCE["consolidate_prompt"]
            .replace("{max_topics}", str(int(max_topics)))
            .replace("{bullets}", bullets))


def reconcile_schema():
    return copy.deepcopy(_RESOURCE["reconcile_schema"])


def reconcile_prompt(topics, bullets, *, max_topics):
    # str.replace, not format: the prompt text carries literal JSON braces.
    return (_RESOURCE["reconcile_prompt"]
            .replace("{max_topics}", str(int(max_topics)))
            .replace("{topics}", topics)
            .replace("{bullets}", bullets))


def regroup_schema():
    return copy.deepcopy(_RESOURCE["regroup_schema"])


def regroup_prompt(bullets, *, max_topics):
    # str.replace, not format: the prompt text carries literal JSON braces.
    return (_RESOURCE["regroup_prompt"]
            .replace("{max_topics}", str(int(max_topics)))
            .replace("{bullets}", bullets))


def screen_schema():
    return copy.deepcopy(_RESOURCE["screen_schema"])


def screen_prompt(terms, lines):
    # One pass over the template, so text inside a value is never expanded again.
    values = {"terms": terms, "lines": lines}
    return re.sub(r"\{(terms|lines)\}", lambda m: values[m[1]],
                  _RESOURCE["screen_prompt"])


def policy_revision():
    return _RESOURCE["policy_revision"]


def merge_prompt(candidates, *, segments):
    # Preserve actual default JSON escaping/spaces used for model prompt DATA.
    dumped = [json.dumps(candidate) for candidate in candidates]
    intro = (_RESOURCE["merge_segments_intro"] if segments
             else _RESOURCE["merge_candidates_intro"].format(candidate_count=len(candidates)))
    return intro + "\n\nCandidates:\n" + "\n---\n".join(dumped) + "\n"


def prompt_digest():
    return hashlib.sha256(_canonical({
        "extract": extract_prompt(),
        "live_extract": live_extract_prompt(),
        "merge_segments": merge_prompt([], segments=True),
        "merge_candidates": merge_prompt([], segments=False),
        "korean": _RESOURCE["korean_prompt"],
        "korean_headings": korean_prompt("{lines_json}", headings_only=True),
        "consolidate": _RESOURCE["consolidate_prompt"],
        "reconcile": _RESOURCE["reconcile_prompt"],
        "regroup": _RESOURCE["regroup_prompt"],
        "screen": _RESOURCE["screen_prompt"],
    })).hexdigest()


def schema_digest():
    return hashlib.sha256(_canonical(
        [_RESOURCE["minutes_schema"], _RESOURCE["korean_schema"],
         _RESOURCE["reconcile_schema"], _RESOURCE["regroup_schema"],
         _RESOURCE["screen_schema"]])).hexdigest()


def policy_digest():
    return hashlib.sha256(policy_revision().encode("utf-8")).hexdigest()
