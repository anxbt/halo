"""Grade Multi-LCB Scala 3.4.2 runs on Baseten, calibrate against multi-lcb.github.io, and compare Base vs Ckpt-250."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scala_sandbox import (
    ScalaGradeResult,
    detect_float_tolerance,
    extract_scala_entrypoint,
    extract_scala_source,
    run_scala_on_baseten,
    wait_until_baseten_clean,
)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return float(xs[lo]) if lo == hi else float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def summarize_group(rows: list[dict[str, Any]], *, budget_tokens: int | None = None) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"attempts": 0}
    valid = [r for r in rows if r["grade"]["status"] != "infra_error"]
    nv = len(valid)
    passed = [r for r in valid if r["grade"]["all_passed"]]
    compiled = [r for r in valid if r["grade"]["compiled"]]
    truncated = [r for r in rows if r["finish_reason"] == "length"]
    no_code = [r for r in rows if not r["grade"]["extracted"]]
    infra = [r for r in rows if r["grade"]["status"] == "infra_error"]

    total_toks = [r["total_tokens"] for r in valid]
    reas_toks = [r["reasoning_tokens"] for r in valid]
    final_toks = [r["final_tokens"] for r in valid]

    n_pass = len(passed)
    status_counts: Counter[str] = Counter()
    err_cats: Counter[str] = Counter()
    for r in rows:
        g = r["grade"]
        status_counts[g["status"]] += 1
        err_cats.update(g.get("error_categories", []))

    pass_le_8k = sum(1 for r in valid if r["grade"]["all_passed"] and r["total_tokens"] <= 8192)
    out: dict[str, Any] = {
        "attempts": n,
        "graded_attempts": nv,
        "infra_errors": len(infra),
        "pass_count": n_pass,
        "pass_at_1": round(n_pass / nv, 4) if nv else 0.0,
        "pass_le_8192_rate": round(pass_le_8k / nv, 4) if nv else 0.0,
        "first_try_compile_count": len(compiled),
        "first_try_compile_rate": round(len(compiled) / nv, 4) if nv else 0.0,
        "type_error_rate": round(sum(1 for r in valid if r["grade"]["has_type_error"]) / nv, 4) if nv else 0.0,
        "name_error_rate": round(sum(1 for r in valid if r["grade"]["has_name_error"]) / nv, 4) if nv else 0.0,
        "syntax_error_rate": round(sum(1 for r in valid if r["grade"]["has_syntax_error"]) / nv, 4) if nv else 0.0,
        "scala2_migration_error_rate": round(
            sum(1 for r in valid if r["grade"]["has_scala2_migration_error"]) / nv, 4
        ) if nv else 0.0,
        "error_category_counts": dict(err_cats.most_common()),
        "mean_total_tokens": round(statistics.fmean(total_toks), 2) if total_toks else 0.0,
        "p50_total_tokens": round(percentile(total_toks, 0.50), 1),
        "p90_total_tokens": round(percentile(total_toks, 0.90), 1),
        "p95_total_tokens": round(percentile(total_toks, 0.95), 1),
        "mean_reasoning_tokens": round(statistics.fmean(reas_toks), 2) if reas_toks else 0.0,
        "mean_final_tokens": round(statistics.fmean(final_toks), 2) if final_toks else 0.0,
        "tokens_per_passing_solution": round(sum(total_toks) / n_pass, 2) if n_pass else None,
        "reasoning_tokens_per_passing_solution": round(sum(reas_toks) / n_pass, 2) if n_pass else None,
        "truncation_rate": round(len(truncated) / n, 4),
        "no_code_rate": round(len(no_code) / n, 4),
        "status_counts": dict(status_counts),
    }
    if budget_tokens is not None and nv > 0:
        in_b = sum(1 for r in valid if r["grade"]["all_passed"] and r["total_tokens"] <= budget_tokens)
        out["budget_tokens"] = budget_tokens
        out["pass_within_budget_count"] = in_b
        out["pass_within_budget_rate"] = round(in_b / nv, 4)
    return out


def calibration_check(graded_rows: list[dict[str, Any]], published_ref: dict[str, Any]) -> dict[str, Any]:
    """Compare our measured Base (High) and Base (Low) against multi-lcb.github.io's published 131-task scores."""
    pub_high = published_ref["GPT-OSS-20B (High)"]
    pub_def = published_ref["GPT-OSS-20B"]
    high_rows = [r for r in graded_rows if r["effort"] == "high" and r["grade"]["status"] != "infra_error"]
    by_pid: dict[str, list[int]] = defaultdict(list)
    for r in high_rows:
        by_pid[r["problem_id"]].append(int(r["grade"]["all_passed"]))

    ours_vec, pub_vec, disagreements = [], [], []
    for pid, task in sorted(pub_high["tasks"].items()):
        if pid not in by_pid:
            continue
        ours_p = statistics.fmean(by_pid[pid])
        pub_p = float(task["pass"])
        ours_vec.append(ours_p)
        pub_vec.append(pub_p)
        if (pub_p >= 0.8 and ours_p == 0.0) or (pub_p == 0.0 and ours_p == 1.0):
            sample = next(r for r in high_rows if r["problem_id"] == pid)
            disagreements.append(
                {
                    "problem_id": pid,
                    "platform": task["platform"],
                    "difficulty": task["difficulty"],
                    "published_high_pass": pub_p,
                    "ours_high_pass": ours_p,
                    "sample_status": sample["grade"]["status"],
                    "sample_excerpt": sample["grade"]["error_excerpt"][:180],
                }
            )

    # Pearson correlation across the 131 problems.
    corr = None
    if len(ours_vec) >= 2:
        mx, my = statistics.fmean(ours_vec), statistics.fmean(pub_vec)
        num = sum((x - mx) * (y - my) for x, y in zip(ours_vec, pub_vec))
        den = math.sqrt(sum((x - mx) ** 2 for x in ours_vec) * sum((y - my) ** 2 for y in pub_vec))
        corr = round(num / den, 4) if den > 0 else 0.0

    ours_overall = round(statistics.fmean(ours_vec), 4) if ours_vec else 0.0
    pub_overall = round(pub_high["overall_pass"], 4)
    ours_by_plat = {}
    for plat in ("atcoder", "leetcode"):
        pr = [r for r in high_rows if r["platform"] == plat]
        ours_by_plat[plat] = round(statistics.fmean(r["grade"]["all_passed"] for r in pr), 4) if pr else 0.0

    diff_pts = round(100.0 * (ours_overall - pub_overall), 2)
    return {
        "published_high_overall": pub_overall,
        "ours_high_overall": ours_overall,
        "delta_percentage_points": diff_pts,
        "within_5pt_calibration_band": abs(diff_pts) <= 5.0,
        "published_high_by_platform": {k: round(v, 4) for k, v in pub_high["by_platform"].items()},
        "ours_high_by_platform": ours_by_plat,
        "published_default_overall": round(pub_def["overall_pass"], 4),
        "per_problem_pearson_r": corr,
        "strong_disagreement_count": len(disagreements),
        "strong_disagreements_sample": disagreements[:15],
    }


def paired_model_comparison(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    *,
    budget_tokens: int | None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CIs comparing candidate (Checkpoint 250) minus base per effort."""
    result: dict[str, Any] = {}
    for effort in sorted({r["effort"] for r in base_rows} & {r["effort"] for r in cand_rows}):
        b_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        c_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in base_rows:
            if r["effort"] == effort and r["grade"]["status"] != "infra_error":
                b_by_pid[r["problem_id"]].append(r)
        for r in cand_rows:
            if r["effort"] == effort and r["grade"]["status"] != "infra_error":
                c_by_pid[r["problem_id"]].append(r)
        pids = sorted(set(b_by_pid) & set(c_by_pid))
        rng = random.Random(seed)
        d_pass, d_bud, d_comp, d_tok, d_reas = [], [], [], [], []
        for _ in range(n_resamples):
            samp = [rng.choice(pids) for _ in range(len(pids))]
            bs = [r for pid in samp for r in b_by_pid[pid]]
            cs = [r for pid in samp for r in c_by_pid[pid]]
            d_pass.append(statistics.fmean(r["grade"]["all_passed"] for r in cs) - statistics.fmean(r["grade"]["all_passed"] for r in bs))
            d_comp.append(statistics.fmean(r["grade"]["compiled"] for r in cs) - statistics.fmean(r["grade"]["compiled"] for r in bs))
            d_tok.append(statistics.fmean(r["total_tokens"] for r in cs) - statistics.fmean(r["total_tokens"] for r in bs))
            d_reas.append(statistics.fmean(r["reasoning_tokens"] for r in cs) - statistics.fmean(r["reasoning_tokens"] for r in bs))
            if budget_tokens is not None:
                d_bud.append(
                    statistics.fmean(r["grade"]["all_passed"] and r["total_tokens"] <= budget_tokens for r in cs)
                    - statistics.fmean(r["grade"]["all_passed"] and r["total_tokens"] <= budget_tokens for r in bs)
                )

        def _ci(xs: list[float]) -> list[float]:
            return [round(percentile(xs, 0.025), 4), round(percentile(xs, 0.975), 4)]

        b_all = [r for pid in pids for r in b_by_pid[pid]]
        c_all = [r for pid in pids for r in c_by_pid[pid]]
        b_sum = summarize_group(b_all, budget_tokens=budget_tokens)
        c_sum = summarize_group(c_all, budget_tokens=budget_tokens)
        result[effort] = {
            "paired_problem_ids": len(pids),
            "base": b_sum,
            "checkpoint_250": c_sum,
            "delta_pass_at_1": round(c_sum["pass_at_1"] - b_sum["pass_at_1"], 4),
            "delta_pass_at_1_ci95": _ci(d_pass),
            "delta_compile_rate": round(c_sum["first_try_compile_rate"] - b_sum["first_try_compile_rate"], 4),
            "delta_compile_rate_ci95": _ci(d_comp),
            "delta_mean_total_tokens": round(c_sum["mean_total_tokens"] - b_sum["mean_total_tokens"], 2),
            "delta_mean_total_tokens_ci95": _ci(d_tok),
            "delta_mean_reasoning_tokens": round(c_sum["mean_reasoning_tokens"] - b_sum["mean_reasoning_tokens"], 2),
            "delta_mean_reasoning_tokens_ci95": _ci(d_reas),
            "delta_pass_within_budget_ci95": _ci(d_bud) if d_bud else None,
        }
    return result


def grade_scala_run(
    raw_file: Path,
    prompts_file: Path,
    published_file: Path,
    out_dir: Path,
    *,
    compare_base_graded: Path | None = None,
    budget_tokens_override: int | None = None,
) -> dict[str, Any]:
    raw_rows = [json.loads(ln) for ln in raw_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompt_by_id = {
        r["problem_id"]: r
        for r in (json.loads(ln) for ln in prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    published_ref = json.loads(published_file.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    results_by_idx: dict[int, ScalaGradeResult] = {}
    code_by_idx: dict[int, str] = {}
    submissions: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        prob = prompt_by_id[row["problem_id"]]
        n_tests = int(prob["num_public_tests"]) + int(prob["num_private_tests"])
        if row["finish_reason"] == "length":
            code_by_idx[idx] = ""
            results_by_idx[idx] = ScalaGradeResult(
                extracted=False, compiled=False, passed=0, total=n_tests, all_passed=False, status="truncated"
            )
            continue
        code = extract_scala_source(row.get("final_text", ""))
        code_by_idx[idx] = code
        if not code:
            results_by_idx[idx] = ScalaGradeResult(
                extracted=False, compiled=False, passed=0, total=n_tests, all_passed=False, status="no_code"
            )
            continue
        submissions.append(
            {
                "id": idx,
                "problem_id": row["problem_id"],
                "code": code,
                "entrypoint": extract_scala_entrypoint(code),
                "tolerance": detect_float_tolerance(prob["question_content"]),
                "num_tests": n_tests,
            }
        )

    print(
        f"[report-scala] {len(raw_rows)} completions -> {len(submissions)} Scala submissions "
        f"({len(raw_rows) - len(submissions)} truncated/no_code)",
        flush=True,
    )
    release_files = sorted({prompt_by_id[s["problem_id"]]["release_file"] for s in submissions}) or ["test6.jsonl"]
    results_by_idx.update(
        run_scala_on_baseten(submissions, run_timeout=15.0, compile_timeout=60.0, release_files=release_files)
    )

    graded_rows = [
        {**row, "extracted_code": code_by_idx[idx], "grade": results_by_idx[idx].to_dict()}
        for idx, row in enumerate(raw_rows)
    ]
    graded_rows.sort(key=lambda r: (r["effort"], r["experiment_seed"], r["problem_id"]))

    by_effort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in graded_rows:
        by_effort[r["effort"]].append(r)

    if budget_tokens_override is not None:
        budget_tokens = budget_tokens_override
    else:
        lo_toks = [r["total_tokens"] for r in by_effort.get("low", []) if r["grade"]["status"] != "infra_error"]
        budget_tokens = math.floor(1.10 * statistics.fmean(lo_toks)) if lo_toks else None

    summary: dict[str, Any] = {
        "scala_version": "3.4.2",
        "grading_elapsed_s": round(time.monotonic() - t0, 2),
        "budget_tokens": budget_tokens,
        "by_effort": {},
        "by_effort_platform": {},
        "by_effort_difficulty": {},
        "by_effort_seed": {},
    }
    for effort, rows in sorted(by_effort.items()):
        summary["by_effort"][effort] = summarize_group(rows, budget_tokens=budget_tokens)
        for field_name, out_key in (("platform", "by_effort_platform"), ("difficulty", "by_effort_difficulty"), ("experiment_seed", "by_effort_seed")):
            buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                buckets[str(r[field_name])].append(r)
            summary[out_key][effort] = {k: summarize_group(v, budget_tokens=budget_tokens) for k, v in sorted(buckets.items())}

    summary["calibration_vs_published"] = calibration_check(graded_rows, published_ref)

    if compare_base_graded is not None:
        base_rows = [json.loads(ln) for ln in compare_base_graded.read_text(encoding="utf-8").splitlines() if ln.strip()]
        summary["paired_ckpt250_vs_base"] = paired_model_comparison(base_rows, graded_rows, budget_tokens=budget_tokens)

    remaining = wait_until_baseten_clean(timeout=90.0)
    summary["baseten_active_sandboxes_after_cleanup"] = len(remaining)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graded_131.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in graded_rows), encoding="utf-8"
    )
    tsv_lines = [
        "\t".join(
            [
                "model_mode", "effort", "seed", "problem_id", "platform", "difficulty", "finish_reason",
                "total_tokens", "reasoning_tokens", "final_tokens", "status", "compiled",
                "all_passed", "passed", "total", "error_categories",
            ]
        )
    ]
    for r in graded_rows:
        g = r["grade"]
        tsv_lines.append(
            "\t".join(
                str(x)
                for x in [
                    r.get("model_mode", "base"), r["effort"], r["experiment_seed"], r["problem_id"],
                    r["platform"], r["difficulty"], r["finish_reason"], r["total_tokens"],
                    r["reasoning_tokens"], r["final_tokens"], g["status"], int(g["compiled"]),
                    int(g["all_passed"]), g["passed"], g["total"], ",".join(g["error_categories"]),
                ]
            )
        )
    (out_dir / "scala_pairs.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-file", required=True, type=Path)
    parser.add_argument("--prompts-file", required=True, type=Path)
    parser.add_argument("--published-file", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--compare-base-graded", type=Path, default=None)
    parser.add_argument("--budget-tokens", type=int, default=None)
    args = parser.parse_args()
    summary = grade_scala_run(
        args.raw_file,
        args.prompts_file,
        args.published_file,
        args.out_dir,
        compare_base_graded=args.compare_base_graded,
        budget_tokens_override=args.budget_tokens,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
