#!/usr/bin/env python3
"""Prove the release pytest partition is complete, disjoint, and intentional."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "sidecar/.venv312/bin/python"
SUITE_ROOTS = (
    "sidecar/tests",
    "eval/tests",
    "implementation/registry/tests",
    "audiocap/tests",
    "learning/tests",
    "scripts/tests",
)
SILVER_FILE = "eval/tests/test_silver_consensus.py"
TIMED_FUNCTIONS = (
    "test_a11_many_fact_many_candidate_postpass_has_a_bounded_runtime",
    "test_a12_hostile_overflow_is_digest_bounded_linear_and_mutation_sensitive",
    "test_a12_nonproductive_internal_connector_scan_is_bounded",
    "test_a13_hostile_open_units_are_bounded_private_and_mutation_sensitive",
    "test_a13_many_structured_open_quantities_preserve_all_unit_claims",
    "test_a15_long_formatting_is_bounded_private_and_mutation_sensitive",
    "test_a16_overflow_evidence_is_bounded_private_and_linear",
    "test_a16_wrapper_lookahead_and_provenance_carry_scale_linearly",
    "test_a16_dense_owner_partition_is_bounded_and_does_not_drop_tail",
    "test_a14_owner_tail_overflow_is_private_bounded_and_mutation_sensitive",
    "test_a14_two_thousand_unit_bearing_owners_keep_every_tail_bounded",
    "test_a17_one_thousand_parser_links_are_linear_one_envelope_and_private",
)
_PARAMETERIZED_TIMED_FUNCTION = (
    "test_a12_hostile_overflow_is_digest_bounded_linear_and_mutation_sensitive"
)
TIMED_NODE_IDS = tuple(
    f"{SILVER_FILE}::{name}" for name in TIMED_FUNCTIONS if name != _PARAMETERIZED_TIMED_FUNCTION
) + (
    f"{SILVER_FILE}::{_PARAMETERIZED_TIMED_FUNCTION}[en-fifty-x]",
    f"{SILVER_FILE}::{_PARAMETERIZED_TIMED_FUNCTION}[ko-\\ubc31\\uc624\\uc2ed-\\uac00]",
)


class PartitionError(RuntimeError):
    pass


def _collect(arguments: list[str]) -> set[str]:
    environment = os.environ.copy()
    environment.pop("PYTEST_ADDOPTS", None)
    environment.pop("PYTEST_PLUGINS", None)
    for name in tuple(environment):
        if name.startswith("PYTHON"):
            environment.pop(name, None)
    environment.update(
        {
            "MALBIT_EVAL_MOCK": "1",
            "MALBIT_FORBID_REAL_MODELS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "MALBIT_EXPECT_PRIVATE_EVAL_CORPORA": os.environ.get(
                "MALBIT_EXPECT_PRIVATE_EVAL_CORPORA", "0"
            ),
        }
    )
    completed = subprocess.run(
        [
            str(PYTHON),
            "-m",
            "pytest",
            *arguments,
            "--collect-only",
            "-q",
            "--strict-markers",
            "-m",
            "not allow_real_models",
        ],
        cwd=ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if completed.returncode != 0:
        raise PartitionError(
            f"pytest collection failed ({completed.returncode}): "
            f"{completed.stdout[-1000:]}{completed.stderr[-1000:]}"
        )
    return {
        line.strip()
        for line in completed.stdout.splitlines()
        if "::" in line and not line.lstrip().startswith("<")
    }


def verify_partition(
    baseline: set[str], ordinary: set[str], silver: set[str], performance: set[str]
) -> dict[str, object]:
    groups = {
        "ordinary": ordinary,
        "silver_correctness": silver,
        "performance": performance,
    }
    if not baseline or any(not nodeids for nodeids in groups.values()):
        raise PartitionError("pytest partition cannot contain an empty baseline or group")
    expected_performance = set(TIMED_NODE_IDS)
    if performance != expected_performance:
        raise PartitionError(
            "pytest performance partition does not match the reviewed timed nodes: "
            f"missing={sorted(expected_performance - performance)}, "
            f"extra={sorted(performance - expected_performance)}"
        )
    names = tuple(groups)
    overlaps = {
        f"{left}:{right}": sorted(groups[left] & groups[right])
        for index, left in enumerate(names)
        for right in names[index + 1 :]
        if groups[left] & groups[right]
    }
    selected = set().union(*groups.values())
    missing = sorted(baseline - selected)
    extra = sorted(selected - baseline)
    if overlaps or missing or extra:
        raise PartitionError(
            f"pytest partition drift: overlaps={overlaps}, missing={missing}, extra={extra}"
        )
    payload: dict[str, object] = {
        "schema": "malbit.pytest-partition.v1",
        "baseline_count": len(baseline),
        "ordinary_count": len(ordinary),
        "silver_correctness_count": len(silver),
        "performance_count": len(performance),
        "timed_function_count": len(TIMED_FUNCTIONS),
        "timed_case_count": len(TIMED_NODE_IDS),
        "baseline_nodeids_sha256": hashlib.sha256(
            ("\n".join(sorted(baseline)) + "\n").encode("utf-8")
        ).hexdigest(),
        "complete": True,
        "pairwise_disjoint": True,
    }
    payload["payload_sha256"] = hashlib.sha256(
        (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    ).hexdigest()
    return payload


def main() -> int:
    try:
        baseline = _collect(list(SUITE_ROOTS))
        ordinary = _collect([*SUITE_ROOTS, f"--ignore={SILVER_FILE}"])
        silver = _collect([SILVER_FILE, *(f"--deselect={node}" for node in TIMED_NODE_IDS)])
        performance = _collect(list(TIMED_NODE_IDS))
        print(json.dumps(verify_partition(baseline, ordinary, silver, performance), sort_keys=True))
        return 0
    except (PartitionError, OSError, subprocess.SubprocessError) as exc:
        print(f"pytest partition verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
