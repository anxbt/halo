"""Unit tests for Multi-LCB Scala 131-problem alignment, code/entrypoint extraction, diagnostics, and output comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from scala_sandbox import (
    compare_outputs_multilcb,
    detect_float_tolerance,
    extract_scala_entrypoint,
    extract_scala_source,
    parse_scalac_diagnostics,
)


def test_dataset_matches_published_131_exactly():
    pub = json.loads((HERE / "data/published_reference_131.json").read_text(encoding="utf-8"))
    prompts = [
        json.loads(ln)
        for ln in (HERE / "data/multilcb_scala_131_prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(prompts) == 131
    pub_ids = set(pub["GPT-OSS-20B (High)"]["tasks"].keys())
    our_ids = {r["problem_id"] for r in prompts}
    assert our_ids == pub_ids
    assert sum(1 for r in prompts if r["platform"] == "atcoder") == 82
    assert sum(1 for r in prompts if r["platform"] == "leetcode") == 49
    for r in prompts:
        assert "<param:" not in r["user_prompt"]
        assert "```scala" in r["user_prompt"]


def test_extract_scala_source_and_entrypoints():
    msg = "Explanation:\n```scala\n// YOUR CODE HERE\nobject Solution {\n  def main(args: Array[String]): Unit = println(1)\n}\n```"
    code = extract_scala_source(msg)
    assert code.startswith("object Solution")
    assert extract_scala_entrypoint(code) == "Solution"
    assert extract_scala_entrypoint("object Helper {}\nobject Main { def main(a: Array[String]) = () }") == "Main"
    assert extract_scala_entrypoint("@main def runSolve(): Unit = println(42)") == "runSolve"


def test_parse_scalac_diagnostics():
    d = parse_scalac_diagnostics("Found: Int\nRequired: String\nNot found: value foo\n")
    assert d["has_type_error"] and d["has_name_error"]
    assert "type_implicit" in d["error_categories"] and "name_import" in d["error_categories"]
    d2 = parse_scalac_diagnostics("Procedure syntax no longer supported")
    assert d2["has_scala2_migration_error"]


def test_compare_outputs_multilcb_parity():
    assert compare_outputs_multilcb("True\n", "true\n")
    assert compare_outputs_multilcb("3.14159", "3.141592653589793", 1e-5)
    assert not compare_outputs_multilcb("10", "11", 1e-5)
    assert detect_float_tolerance("Error does not exceed 10^-3") == 1e-3
