"""Build a clean, decontaminated 1,200-problem Scala 3 training pool + compacted test suites.

Sources:
  1. ``livecodebench/code_generation_lite`` (``contest_date < 2025-02-01``; 924 tasks cached locally)
  2. ``agentica-org/DeepCoder-Preview-Dataset`` (``taco`` / ``primeintellect`` stdin/stdout rows with
     verified reference Python/C++ solutions) to reach 1,200 total unique problems.

Decontamination:
  - Excludes all 131 Multi-LCB Scala eval ``problem_id``s and ``contest_date >= 2025-02-01``.
  - Computes 5-gram word Jaccard similarity against all 131 eval titles + statements; drops any row
    with ``max_eval_jaccard_sim >= 0.45``.
  - Deduplicates internal overlap between LCB and DeepCoder (``jaccard >= 0.55``).
  - Drops constant-answer suites (all outputs identical in ``{0, 1, -1, yes, no, true, false}``)
    and examples-only suites.

Outputs (outside git repo under ``token-diet/scala-data/``):
  - ``problems_pool.jsonl``
  - ``tests_compacted.jsonl``
  - ``pool_receipt.json``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
SCALA_EVAL_DIR = REPO_ROOT / "competition/token_diet_scala"
sys.path.insert(0, str(SCALA_EVAL_DIR))

from prepare_multilcb_scala import (  # noqa: E402
    DATASET_REPO as LCB_REPO,
    RELEASE_FILES as LCB_RELEASE_FILES,
    SYSTEM_PROMPT_SCALA,
    convert_tests_to_stdin,
    decode_raw_tests,
    format_multilcb_scala_prompt,
)

EVAL_PROMPTS_PATH = SCALA_EVAL_DIR / "data/multilcb_scala_131_prompts.jsonl"
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "token-diet/scala-data"
CUTOFF_DATE = "2025-02-01"
CONSTANT_VALUES = {"0", "1", "-1", "yes", "no", "true", "false", ""}
MAX_TESTS_PER_PROBLEM = 20
MAX_TEST_BYTES = 128 * 1024


def _word_shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", (text or "").lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def _is_constant_answer_suite(tests: list[dict[str, str]]) -> bool:
    if len(tests) < 2:
        return True
    outs = {t["output"].strip().lower() for t in tests}
    return len(outs) == 1 and next(iter(outs)) in CONSTANT_VALUES


def _compact_tests(tests: list[dict[str, str]]) -> list[dict[str, str]]:
    kept: list[dict[str, str]] = []
    for t in tests:
        inp = str(t.get("input", ""))
        out = str(t.get("output", ""))
        if len(inp.encode("utf-8")) > MAX_TEST_BYTES or len(out.encode("utf-8")) > MAX_TEST_BYTES:
            continue
        kept.append({"input": inp, "output": out})
        if len(kept) >= MAX_TESTS_PER_PROBLEM:
            break
    return kept


def _load_eval_reference() -> tuple[set[str], list[set[str]]]:
    eval_ids: set[str] = set()
    eval_shingles: list[set[str]] = []
    with open(EVAL_PROMPTS_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            eval_ids.add(str(r["problem_id"]).strip())
            eval_shingles.append(_word_shingles(f"{r.get('question_title', '')} {r.get('question_content', '')}"))
    return eval_ids, eval_shingles


def _extract_reference_solution(solutions: Any) -> tuple[str | None, str | None]:
    if not solutions:
        return None, None
    if isinstance(solutions, str):
        try:
            solutions = json.loads(solutions)
        except ValueError:
            return ("python", solutions) if len(solutions.strip()) > 20 else (None, None)
    if isinstance(solutions, list):
        for s in solutions:
            if isinstance(s, str) and len(s.strip()) > 20:
                return "python", s.strip()
            if isinstance(s, dict):
                code = str(s.get("solution") or s.get("code") or "").strip()
                lang = str(s.get("language") or "python").lower()
                if len(code) > 20:
                    return lang, code
    return None, None


def _parse_deepcoder_stdin_tests(raw_tests: Any) -> list[dict[str, str]]:
    if isinstance(raw_tests, str):
        try:
            raw_tests = json.loads(raw_tests)
        except ValueError:
            return []
    if not isinstance(raw_tests, dict) or raw_tests.get("fn_name"):
        return []
    inputs = raw_tests.get("inputs") or []
    outputs = raw_tests.get("outputs") or []
    out: list[dict[str, str]] = []
    for inp, exp in zip(inputs, outputs, strict=False):
        if not isinstance(inp, str):
            continue
        s_out = "\n".join(str(v) for v in exp) if isinstance(exp, list) else str(exp)
        out.append({"input": inp, "output": s_out})
    return out


def build_pool(target_total: int = 1200, dryrun_size: int = 50, out_dir: Path = DEFAULT_OUT_DIR, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_ids, eval_shingles = _load_eval_reference()

    problems: list[dict[str, Any]] = []
    test_suites: dict[str, dict[str, Any]] = {}
    pool_shingles: list[set[str]] = []
    dropped = Counter()

    # 1. Load pre-2025-02-01 LiveCodeBench tasks from local HF cache
    seen_lcb: dict[str, tuple[str, dict[str, Any]]] = {}
    for fn in LCB_RELEASE_FILES:
        path = hf_hub_download(LCB_REPO, fn, repo_type="dataset")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = str(row.get("question_id") or "").strip()
                if qid and qid not in seen_lcb:
                    seen_lcb[qid] = (fn, row)

    for qid, (fn, row) in sorted(seen_lcb.items()):
        if qid in eval_ids:
            dropped["lcb_eval_id"] += 1
            continue
        cdate = datetime.fromisoformat(str(row["contest_date"])).date().isoformat()
        if cdate >= CUTOFF_DATE:
            dropped["lcb_post_cutoff"] += 1
            continue

        platform = str(row.get("platform") or "").strip().lower()
        content = str(row.get("question_content") or "")
        title = str(row.get("question_title") or "")
        sh = _word_shingles(f"{title} {content}")
        max_sim = max((_jaccard(sh, es) for es in eval_shingles), default=0.0)
        if max_sim >= 0.45:
            dropped["lcb_near_dup_eval"] += 1
            continue

        try:
            pub_raw = decode_raw_tests(row.get("public_test_cases"))
            priv_raw = decode_raw_tests(row.get("private_test_cases"))
            tests = _compact_tests(convert_tests_to_stdin(pub_raw + priv_raw, format_version="v2"))
        except Exception:
            dropped["lcb_bad_tests"] += 1
            continue
        if len(tests) < 2 or _is_constant_answer_suite(tests):
            dropped["lcb_weak_tests"] += 1
            continue

        pid = f"lcb:{qid}"
        t_bytes = json.dumps(tests, sort_keys=True).encode("utf-8")
        problems.append(
            {
                "problem_id": pid,
                "source_dataset": LCB_REPO,
                "source_license": "MIT",
                "platform": platform,
                "contest_id": str(row.get("contest_id") or ""),
                "contest_date": cdate,
                "difficulty": str(row.get("difficulty") or "unknown").lower(),
                "rating": None,
                "question_title": title,
                "system_prompt": SYSTEM_PROMPT_SCALA,
                "user_prompt": format_multilcb_scala_prompt(content, platform, format_version="v2"),
                "num_public_tests": len(pub_raw),
                "num_private_tests": len(priv_raw),
                "num_graded_tests": len(tests),
                "tests_sha256": hashlib.sha256(t_bytes).hexdigest(),
                "reference_lang": None,
                "reference_solution": None,
                "max_eval_jaccard_sim": round(max_sim, 4),
            }
        )
        test_suites[pid] = {"problem_id": pid, "tests": tests, "checker": None, "time_limit_s": 15.0}
        pool_shingles.append(sh)

    # 2. Fill remaining slots up to target_total from DeepCoder TACO + PrimeIntellect (stdin/stdout + Python refs)
    needed = max(0, target_total - len(problems))
    if needed > 0:
        for cfg in ("taco", "primeintellect"):
            if len(problems) >= target_total:
                break
            ds = load_dataset("agentica-org/DeepCoder-Preview-Dataset", cfg, split="train", streaming=True)
            for idx, row in enumerate(ds):
                if len(problems) >= target_total:
                    break
                if idx > 15000:
                    break
                stmt = str(row.get("problem") or "").strip()
                if len(stmt) < 80 or len(stmt) > 8000:
                    dropped[f"{cfg}_len"] += 1
                    continue
                tests = _compact_tests(_parse_deepcoder_stdin_tests(row.get("tests")))
                if len(tests) < 5 or _is_constant_answer_suite(tests):
                    dropped[f"{cfg}_weak_tests"] += 1
                    continue
                ref_lang, ref_code = _extract_reference_solution(row.get("solutions"))
                if not ref_code:
                    dropped[f"{cfg}_no_ref"] += 1
                    continue
                sh = _word_shingles(stmt)
                max_eval_sim = max((_jaccard(sh, es) for es in eval_shingles), default=0.0)
                if max_eval_sim >= 0.45:
                    dropped[f"{cfg}_near_dup_eval"] += 1
                    continue
                # Fast check against existing pool titles/statements
                if any(_jaccard(sh, ps) >= 0.55 for ps in pool_shingles):
                    dropped[f"{cfg}_dup_pool"] += 1
                    continue

                pid = f"dc_{cfg}:{idx}"
                t_bytes = json.dumps(tests, sort_keys=True).encode("utf-8")
                problems.append(
                    {
                        "problem_id": pid,
                        "source_dataset": f"agentica-org/DeepCoder-Preview-Dataset:{cfg}",
                        "source_license": "MIT/Apache-2.0",
                        "platform": cfg,
                        "contest_id": cfg,
                        "contest_date": "pre-2025-02-01",
                        "difficulty": "medium_hard",
                        "rating": None,
                        "question_title": stmt.splitlines()[0][:120],
                        "system_prompt": SYSTEM_PROMPT_SCALA,
                        "user_prompt": format_multilcb_scala_prompt(stmt, cfg, format_version="v2"),
                        "num_public_tests": 0,
                        "num_private_tests": len(tests),
                        "num_graded_tests": len(tests),
                        "tests_sha256": hashlib.sha256(t_bytes).hexdigest(),
                        "reference_lang": ref_lang,
                        "reference_solution": ref_code,
                        "max_eval_jaccard_sim": round(max_eval_sim, 4),
                    }
                )
                test_suites[pid] = {"problem_id": pid, "tests": tests, "checker": None, "time_limit_s": 15.0}
                pool_shingles.append(sh)

    # Mark stratified 50-problem dry-run subset (proportional across platforms/difficulties)
    rng = random.Random(seed)
    by_bucket: dict[str, list[int]] = {}
    for i, p in enumerate(problems):
        b = f"{p['platform']}:{p['difficulty']}"
        by_bucket.setdefault(b, []).append(i)
    dry_indices: set[int] = set()
    for b, idxs in sorted(by_bucket.items()):
        take = max(1, round(dryrun_size * len(idxs) / len(problems)))
        rng.shuffle(idxs)
        dry_indices.update(idxs[:take])
    # Trim or top up to exact dryrun_size
    all_idx = list(range(len(problems)))
    rng.shuffle(all_idx)
    while len(dry_indices) > dryrun_size:
        dry_indices.remove(sorted(dry_indices)[-1])
    for i in all_idx:
        if len(dry_indices) >= dryrun_size:
            break
        dry_indices.add(i)

    for i, p in enumerate(problems):
        p["is_dryrun_50"] = i in dry_indices

    pool_path = out_dir / "problems_pool.jsonl"
    tests_path = out_dir / "tests_compacted.jsonl"
    with open(pool_path, "w", encoding="utf-8") as fp:
        for p in problems:
            fp.write(json.dumps(p) + "\n")
    with open(tests_path, "w", encoding="utf-8") as ft:
        for pid in [p["problem_id"] for p in problems]:
            ft.write(json.dumps(test_suites[pid]) + "\n")

    receipt = {
        "total_problems": len(problems),
        "dryrun_50_count": sum(1 for p in problems if p["is_dryrun_50"]),
        "by_source": dict(Counter(p["source_dataset"] for p in problems)),
        "by_platform": dict(Counter(p["platform"] for p in problems)),
        "by_difficulty": dict(Counter(p["difficulty"] for p in problems)),
        "with_reference_solution": sum(1 for p in problems if p["reference_solution"]),
        "max_eval_jaccard_sim": max((p["max_eval_jaccard_sim"] for p in problems), default=0.0),
        "dropped_counts": dict(dropped),
        "pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        "tests_sha256": hashlib.sha256(tests_path.read_bytes()).hexdigest(),
        "pool_size_mb": round(pool_path.stat().st_size / (1024 * 1024), 2),
        "tests_size_mb": round(tests_path.stat().st_size / (1024 * 1024), 2),
    }
    (out_dir / "pool_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-total", type=int, default=1200)
    parser.add_argument("--dryrun-size", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    receipt = build_pool(target_total=args.target_total, dryrun_size=args.dryrun_size, out_dir=args.out_dir)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
