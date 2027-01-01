"""Existing strict core authority decoder, portable and shared unchanged."""

import json
import math
from output_budget_errors import OutputBudgetRefused


def _strict_object(raw):
    def strict_fields(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise OutputBudgetRefused("external proof duplicate JSON field")
            value[key] = item
        return value

    def nonfinite(value):
        raise OutputBudgetRefused("external proof nonfinite JSON scalar")

    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise OutputBudgetRefused("external proof nonfinite JSON scalar")
        return parsed

    try:
        value = json.loads(
            raw,
            object_pairs_hook=strict_fields,
            parse_constant=nonfinite,
            parse_float=finite_float,
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise OutputBudgetRefused("external proof JSON authority") from exc
    if type(value) is not dict:
        raise OutputBudgetRefused("external proof object authority")
    return value


def _decode_object(raw):
    depth = nodes = 0
    quoted = escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            nodes += 1
            if depth > 64 or nodes > 100000:
                raise OutputBudgetRefused("external proof JSON structural bound")
        elif byte in (93, 125):
            depth -= 1
    value = _strict_object(raw)
    # Byte/depth checks above bound decoding; this post-parse count is NOT a
    # streaming preallocation guarantee. Native Seed counts values/containers,
    # not object keys; keep that exact acceptance-bound parity.
    stack = [value]
    seen = 0
    while stack:
        item = stack.pop()
        seen += 1
        if seen > 100000:
            raise OutputBudgetRefused("external proof JSON node bound")
        if type(item) is dict:
            stack.extend(item.values())
        elif type(item) is list:
            stack.extend(item)
    return value


def decode_source_object(raw):
    """Fixed renewal-source role: unchanged minutes lexical64/1M bounds."""
    # Both approved callers additionally cap bytes (32MiB manifest,4MiB row).
    # Require strict UTF8 explicitly: json.loads(bytes) otherwise detects UTF16.
    text = raw.decode("utf-8")
    depth = nodes = 0
    quoted = escaped = False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
            continue
        if character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
            nodes += 1
            if depth > 64 or nodes > 1000000:
                raise OutputBudgetRefused("renewal source JSON structural bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise OutputBudgetRefused("renewal source JSON structure")
        elif character in ",:":
            nodes += 1
            if nodes > 1000000:
                raise OutputBudgetRefused("renewal source JSON structural bound")
    if quoted or depth != 0:
        raise OutputBudgetRefused("renewal source JSON structure")
    return _strict_object(text)
