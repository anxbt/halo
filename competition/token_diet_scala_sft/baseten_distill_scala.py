"""High-effort Scala answers from gpt-oss-120b (Baseten Model API) on problems the 20B base rarely solves at low effort.

Sends each problem's own system and user prompt unchanged, so the rows grade with ``modal_grade_scala.py`` and train
the 20B on the exact prompts it sees. Resumable: attempts already written without an error are skipped.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from baseten_teacher_ref import PRICING_PER_1M, stream_chat
from curate_datasets import _UNGRADABLE_IDS, _UNGRADABLE_RE


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def select_hard(pool: list[dict[str, Any]], graded: list[dict[str, Any]], max_low_passes: int) -> list[dict[str, Any]]:
    """Train problems (no dev, no ungradable) whose low-effort rollouts pass at most ``max_low_passes`` times."""
    passes: Counter[str] = Counter()
    seen: set[str] = set()
    for g in graded:
        if g.get("reasoning_effort") == "low" and g.get("stage_kind") == "direct_draft":
            seen.add(g["problem_id"])
            passes[g["problem_id"]] += bool(g.get("all_passed"))
    return [
        r for r in pool
        if r["problem_id"] in seen and passes[r["problem_id"]] <= max_low_passes
        and not r.get("is_dryrun_50")
        and r["problem_id"] not in _UNGRADABLE_IDS and not _UNGRADABLE_RE.search(r["user_prompt"])
    ]


def _call(row: dict[str, Any], k: int, args: argparse.Namespace) -> dict[str, Any]:
    aid = f"{row['problem_id']}__distill120b_{k}_high"
    seed = random.Random(aid).randrange(2**31)
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": row["system_prompt"]},
            {"role": "user", "content": row["user_prompt"]},
        ],
        "reasoning_effort": "high",
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    res = stream_chat(body, aid, args.timeout_s)
    pin, pout = PRICING_PER_1M[args.model]
    return {
        "attempt_id": aid,
        "parent_attempt_id": None,
        "problem_id": row["problem_id"],
        "stage_kind": "teacher_high_distill",
        "turn_index": 0,
        "model_id": args.model,
        "reasoning_effort": "high",
        "temperature": args.temperature,
        "request_seed": seed,
        "prompt_tokens": res["prompt_tokens"],
        "total_output_tokens": res["completion_tokens"],
        "harmony_analysis": res["reasoning"],
        "harmony_final": res["content"],
        "finish_reason": res["finish_reason"],
        "error": res["error"],
        "est_cost_usd": round((res["prompt_tokens"] * pin + res["completion_tokens"] * pout) / 1e6, 6),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--graded-jsonl", type=Path, required=True, help="low-effort base rollouts (graded_initial.jsonl)")
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--max-low-passes", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=28672)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--timeout-s", type=int, default=1800)
    p.add_argument("--limit", type=int, default=0, help="first N problems only (smoke test)")
    args = p.parse_args()

    hard = select_hard(_load_jsonl(args.pool_jsonl), _load_jsonl(args.graded_jsonl), args.max_low_passes)
    if args.limit:
        hard = hard[: args.limit]
    done = {r["attempt_id"]: r for r in (_load_jsonl(args.out_jsonl) if args.out_jsonl.exists() else []) if not r.get("error")}
    jobs = [(r, k) for r in hard for k in range(args.samples) if f"{r['problem_id']}__distill120b_{k}_high" not in done]
    print(f"[distill] {len(hard)} hard problems x {args.samples} = {len(hard) * args.samples}; {len(done)} done, {len(jobs)} to run", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for r in done.values():
            fh.write(json.dumps(r) + "\n")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_call, r, k, args) for r, k in jobs]
            spent = sum(r["est_cost_usd"] for r in done.values())
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                spent += rec["est_cost_usd"]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"[distill] {i}/{len(jobs)} {rec['attempt_id']} finish={rec['finish_reason']} "
                      f"out_tok={rec['total_output_tokens']} think_chars={len(rec['harmony_analysis'])} "
                      f"err={rec['error'][:80]!r} spent=${spent:.3f}", flush=True)


if __name__ == "__main__":
    main()
