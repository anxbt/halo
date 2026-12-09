"""Build problem_ledger.jsonl: one row per problem with every attempt, repair, Python ref and bridge."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from curate_datasets import _LEAK_RE, _load_jsonl

OUTCOME_ORDER = ["solved_initially", "solved_by_high", "solved_by_repair", "solved_by_bridge"]


def _slim(a: dict[str, Any], source_file: str) -> dict[str, Any]:
    analysis = a.get("harmony_analysis", "")
    return {
        "attempt_id": a["attempt_id"],
        "parent_attempt_id": a.get("parent_attempt_id"),
        "stage_kind": a["stage_kind"],
        "turn_index": a.get("turn_index", 0),
        "reasoning_effort": a.get("reasoning_effort"),
        "temperature": a.get("temperature"),
        "reasoning_trace": analysis,
        "final_text": a.get("harmony_final", ""),
        "scala_code": a.get("extracted_scala_code", ""),
        "status": a.get("status"),
        "passed": a.get("passed"),
        "total": a.get("total"),
        "all_passed": bool(a.get("all_passed")),
        "error": a.get("error_excerpt", ""),
        "scalac_error_codes": a.get("scalac_error_codes", []),
        "total_output_tokens": a.get("total_output_tokens"),
        "mentions_python": bool(_LEAK_RE.search(analysis)),
        "source_file": source_file,
    }


def _root_stage(a: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    """Stage kind of the first attempt in a repair chain (python_bridge => bridge repair)."""
    seen = set()
    cur = a
    while cur.get("parent_attempt_id") and cur["parent_attempt_id"] in by_id and cur["attempt_id"] not in seen:
        seen.add(cur["attempt_id"])
        cur = by_id[cur["parent_attempt_id"]]
    if cur is a and "__brep" in a["attempt_id"]:
        return "python_bridge"
    return cur["stage_kind"]


def build_ledger(pool_path: Path, graded_paths: list[Path], teacher_paths: list[Path]) -> list[dict[str, Any]]:
    pool = {r["problem_id"]: r for r in _load_jsonl(pool_path)}
    teacher: dict[str, dict[str, Any]] = {}
    for tp in teacher_paths:
        for r in _load_jsonl(tp):
            if r.get("verified_pass") and r.get("code"):
                teacher.setdefault(r["problem_id"], r)

    by_pid: dict[str, list[dict[str, Any]]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for gp in graded_paths:
        for a in _load_jsonl(gp):
            if a["problem_id"] not in pool:
                continue
            s = _slim(a, gp.name)
            by_pid.setdefault(a["problem_id"], []).append(s)
            by_id.setdefault(a["attempt_id"], s)

    rows = []
    for pid in sorted(by_pid):
        prob, attempts = pool[pid], by_pid[pid]
        initial = [a for a in attempts if a["stage_kind"] == "direct_draft"]
        high = [a for a in attempts if a["stage_kind"] == "high_fallback"]
        bridge = [a for a in attempts if a["stage_kind"] == "python_bridge"]
        repairs = [a for a in attempts if a["stage_kind"] == "compiler_repair"]
        repair, bridge_repair = [], []
        for a in repairs:
            (bridge_repair if _root_stage(a, by_id) == "python_bridge" else repair).append(a)

        groups = {
            "solved_initially": initial,
            "solved_by_high": high,
            "solved_by_repair": repair,
            "solved_by_bridge": bridge + bridge_repair,
        }
        final_outcome, best = "unsolved", None
        for outcome in OUTCOME_ORDER:
            passes = [a for a in groups[outcome] if a["all_passed"] and a["scala_code"]]
            if passes:
                final_outcome = outcome
                best = min(passes, key=lambda a: a["total_output_tokens"] or 0)
                break

        if pid in teacher:
            t = teacher[pid]
            python_reference = {"source": t.get("teacher_model"), "lang": t.get("lang"), "code": t["code"], "verified": True}
        elif prob.get("reference_solution"):
            python_reference = {"source": "dataset", "lang": prob.get("reference_lang") or "python",
                                "code": prob["reference_solution"], "verified": None}
        else:
            python_reference = None

        rows.append({
            "problem_id": pid,
            "prompt_messages": [
                {"role": "system", "content": prob["system_prompt"]},
                {"role": "user", "content": prob["user_prompt"]},
            ],
            "initial_attempts": initial,
            "initial_pass_count": sum(a["all_passed"] for a in initial),
            "solved_initially": any(a["all_passed"] for a in initial),
            "high_fallback_attempts": high,
            "repair_attempts": repair,
            "solved_by_repair": any(a["all_passed"] for a in repair),
            "python_reference": python_reference,
            "bridge_attempts": bridge,
            "bridge_repair_attempts": bridge_repair,
            "solved_by_bridge": any(a["all_passed"] for a in bridge + bridge_repair),
            "final_outcome": final_outcome,
            "best_attempt_id": best["attempt_id"] if best else None,
            "best_trace_is_clean": final_outcome in ("solved_initially", "solved_by_high"),
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True, help="Reads graded_*.jsonl and teacher_*verified*.jsonl here.")
    p.add_argument("--out-jsonl", type=Path, default=None, help="Default: <run-dir>/problem_ledger.jsonl")
    args = p.parse_args()
    graded = sorted(args.run_dir.glob("graded_*.jsonl"))
    teacher = sorted(args.run_dir.glob("teacher_*verified*.jsonl"))
    rows = build_ledger(args.pool_jsonl, graded, teacher)
    out = args.out_jsonl or args.run_dir / "problem_ledger.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"problems": len(rows), "outcomes": dict(Counter(r["final_outcome"] for r in rows)),
                      "graded_files": len(graded), "teacher_files": len(teacher), "out": str(out)}))


if __name__ == "__main__":
    main()
