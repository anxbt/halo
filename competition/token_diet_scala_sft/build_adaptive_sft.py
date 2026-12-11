"""Adaptive-thinking SFT rows, all at ``Reasoning: high``: the 20B's own shortest low-effort pass on problems it
already solves (3+/8 at low), and gpt-oss-120b's shortest high-effort pass on problems it rarely solves (0-2/8).

The model learns to think briefly where little thought is needed and at length where it is. Rows longer than
``--max-length`` are dropped, never truncated, so every kept row ends with its full answer.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from curate_datasets import _UNGRADABLE_IDS, _UNGRADABLE_RE

TEMPLATE_TOKENS = 64  # harmony headers around system, user and assistant turns
# Baseten's gpt-oss-120b drops the first token of the analysis channel; these restore the word it cut.
_DROPPED_FIRST_WORD = {"need": "We", "have": "We", "are": "We", "must": "We", "can": "We", "problem": "The",
                       "problem:": "The", "task:": "The"}


def restore_first_word(thinking: str) -> str:
    """Put back the analysis channel's dropped first word where it is unambiguous; otherwise trim the stray gap."""
    if not thinking.startswith((" ", ",")):
        return thinking
    head = thinking.split(None, 1)[0]
    prefix = _DROPPED_FIRST_WORD.get(head)
    return f"{prefix}{thinking}" if prefix else thinking.lstrip(" ,")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _shortest_pass(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("all_passed") and r.get("extracted_scala_code"):
            cur = best.get(r["problem_id"])
            if cur is None or r["total_output_tokens"] < cur["total_output_tokens"]:
                best[r["problem_id"]] = r
    return best


def _row(prob: dict[str, Any], src: dict[str, Any], kind: str, thinking: str) -> dict[str, Any]:
    return {
        "row_id": f"adaptive:{prob['problem_id']}",
        "domain": "scala3",
        "problem_id": prob["problem_id"],
        "source_attempt_id": src["attempt_id"],
        "source_model": src["model_id"],
        "acquisition_mode": kind,
        "reasoning_effort": "high",
        "messages": [
            {"role": "system", "content": prob["system_prompt"]},
            {"role": "user", "content": prob["user_prompt"]},
            {"role": "assistant", "thinking": thinking, "content": src["harmony_final"]},
        ],
        "total_tokens": src["total_output_tokens"],
    }


def build(pool: list[dict[str, Any]], base_low: list[dict[str, Any]], teacher_high: list[dict[str, Any]],
          max_length: int, min_easy_passes: int) -> tuple[list[dict[str, Any]], Counter]:
    probs = {
        r["problem_id"]: r for r in pool
        if not r.get("is_dryrun_50") and r["problem_id"] not in _UNGRADABLE_IDS and not _UNGRADABLE_RE.search(r["user_prompt"])
    }
    low = [r for r in base_low if r.get("stage_kind") == "direct_draft" and r.get("reasoning_effort") == "low"]
    low_passes = Counter(r["problem_id"] for r in low if r.get("all_passed"))
    base_best = _shortest_pass([r for r in low if r.get("valid_harmony")])
    teacher_best = _shortest_pass(teacher_high)

    rows, stats = [], Counter()
    for pid, prob in sorted(probs.items()):
        if low_passes[pid] >= min_easy_passes and pid in base_best:
            src, kind, thinking = base_best[pid], "base_low_shortest", base_best[pid]["harmony_analysis"]
        elif pid in teacher_best:
            src, kind = teacher_best[pid], "teacher_high_shortest"
            thinking = restore_first_word(src["harmony_analysis"])
        else:
            stats["no_pass"] += 1
            continue
        if src["prompt_tokens"] + src["total_output_tokens"] + TEMPLATE_TOKENS > max_length:
            stats[f"{kind}_too_long"] += 1
            continue
        rows.append(_row(prob, src, kind, thinking))
        stats[kind] += 1
    return rows, stats


def main() -> None:
    assert restore_first_word(" need to solve") == "We need to solve"
    assert restore_first_word(" problem: given") == "The problem: given"
    assert restore_first_word(", we need x") == "we need x"
    assert restore_first_word("We need") == "We need"

    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--base-graded-jsonl", type=Path, required=True, help="graded low-effort base rollouts")
    p.add_argument("--teacher-graded-jsonl", type=Path, required=True, help="graded gpt-oss-120b high-effort answers")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=24576)
    p.add_argument("--min-easy-passes", type=int, default=3)
    p.add_argument("--smoke-rows", type=int, default=16, help="longest rows, written to sft_adaptive_smoke.jsonl")
    args = p.parse_args()

    rows, stats = build(_load_jsonl(args.pool_jsonl), _load_jsonl(args.base_graded_jsonl),
                        _load_jsonl(args.teacher_graded_jsonl), args.max_length, args.min_easy_passes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "sft_adaptive.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    longest = sorted(rows, key=lambda r: r["total_tokens"], reverse=True)[: args.smoke_rows]
    (args.out_dir / "sft_adaptive_smoke.jsonl").write_text("".join(json.dumps(r) + "\n" for r in longest), encoding="utf-8")
    tok = Counter()
    for r in rows:
        tok[r["acquisition_mode"]] += r["total_tokens"]
    print(json.dumps({"rows": len(rows), "stats": dict(stats), "output_tokens": dict(tok),
                      "smoke_max_tokens": longest[0]["total_tokens"] if longest else 0}, indent=2))


if __name__ == "__main__":
    main()
