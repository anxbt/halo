"""Build reproducible, date-partitioned Multi-LCB Rust splits with SHA-256 receipts.

Uses ``livecodebench/code_generation_lite`` (``release_v6``) native STDIN/STDOUT problems
(AtCoder + Codeforces) with Multi-LCB's exact Rust system/user prompt template, so every
problem has clean, unambiguous STDIN/STDOUT public + private test cases and zero prompt
rewriting ambiguity.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import pickle
import random
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

RELEASE_FILES = [f"test{'' if i == 1 else i}.jsonl" for i in range(1, 7)]
DATASET_REPO = "livecodebench/code_generation_lite"
NATIVE_STDIN_PLATFORMS = ("atcoder", "codeforces")

# Exact Multi-LCB Rust prompt constants (from Multi-LCB/Multi-LCB lcb_runner/prompts/code_generation.py).
SYSTEM_PROMPT_RUST = (
    "You are an expert Rust programmer. You will be given a question (problem specification) "
    "and will generate a correct Rust program that matches the specification and passes all tests."
)

FORMAT_PROMPT_RUST = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the rust program runs, it reads the inputs, runs the algorithm and writes "
    "output to STDOUT.\n\n\n"
    "```rust\n"
    "// YOUR CODE HERE\n"
    "```\n\n"
    "### Answer: (use the provided format with backticks)\n\n"
)


class _StringOnlyUnpickler(pickle.Unpickler):
    """Restricts LiveCodeBench private-test unpickling to plain strings."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Refused class {module}.{name} in test payload")


def decode_test_cases(raw: str | None) -> list[dict[str, str]]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        payload = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        items = json.loads(_StringOnlyUnpickler(io.BytesIO(payload)).load())
    return [
        {"input": str(t.get("input", "")), "output": str(t.get("output", ""))}
        for t in items
        if isinstance(t, dict) and t.get("testtype") == "stdin"
    ]


def format_multilcb_rust_user_prompt(question_content: str) -> str:
    return f"### Question:\n{question_content.strip()}\n\n{FORMAT_PROMPT_RUST}"


def load_release_v6_stdin_problems() -> list[dict[str, Any]]:
    seen: set[str] = set()
    problems: list[dict[str, Any]] = []
    for filename in RELEASE_FILES:
        path = hf_hub_download(DATASET_REPO, filename, repo_type="dataset")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                platform = (row.get("platform") or "").strip().lower()
                if platform not in NATIVE_STDIN_PLATFORMS:
                    continue
                qid = str(row.get("question_id") or "").strip()
                if not qid or qid in seen:
                    continue
                pub = decode_test_cases(row.get("public_test_cases"))
                priv = decode_test_cases(row.get("private_test_cases"))
                tests = pub + priv
                if not tests:
                    continue
                contest_date = datetime.fromisoformat(str(row["contest_date"])).date().isoformat()
                seen.add(qid)
                content = str(row.get("question_content") or "").strip()
                problems.append(
                    {
                        "source": "multilcb_rust",
                        "problem_id": qid,
                        "platform": platform,
                        "contest_id": str(row.get("contest_id") or ""),
                        "contest_date": contest_date,
                        "difficulty": str(row.get("difficulty") or "unknown").lower(),
                        "question_title": str(row.get("question_title") or "").strip(),
                        "question_content": content,
                        "system_prompt": SYSTEM_PROMPT_RUST,
                        "user_prompt": format_multilcb_rust_user_prompt(content),
                        "num_public_tests": len(pub),
                        "num_private_tests": len(priv),
                        "tests": tests,
                    }
                )
    problems.sort(key=lambda r: (r["contest_date"], r["problem_id"]))
    return problems


def stratified_sample(rows: list[dict[str, Any]], k: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic difficulty-stratified sample preserving proportional Easy/Medium/Hard counts."""
    if len(rows) <= k:
        return list(rows)
    rng = random.Random(seed)
    by_diff: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_diff.setdefault(row["difficulty"], []).append(row)
    for bucket in by_diff.values():
        rng.shuffle(bucket)

    diffs = sorted(by_diff)
    total = len(rows)
    quotas = {d: int(round(k * len(by_diff[d]) / total)) for d in diffs}
    # Adjust rounding error deterministically on the largest buckets.
    while sum(quotas.values()) > k:
        largest = max(diffs, key=lambda d: quotas[d])
        quotas[largest] -= 1
    while sum(quotas.values()) < k:
        most_room = max(diffs, key=lambda d: len(by_diff[d]) - quotas[d])
        quotas[most_room] += 1

    selected: list[dict[str, Any]] = []
    for d in diffs:
        selected.extend(by_diff[d][: quotas[d]])
    selected.sort(key=lambda r: (r["contest_date"], r["problem_id"]))
    return selected


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_splits(out_dir: Path, *, val_size: int = 100, test_size: int = 200, seed: int = 42) -> dict[str, Any]:
    problems = load_release_v6_stdin_problems()
    if len(problems) < val_size + test_size:
        raise ValueError(f"Only {len(problems)} stdin/stdout problems found; need >= {val_size + test_size}")

    # Strict date-ordered holdout: newest test_size problems are sealed for final evaluation.
    test_rows = problems[-test_size:]
    earlier = problems[:-test_size]
    # Take val_size from the most recent window before test_rows (stratified across difficulties).
    val_pool_window = earlier[-min(len(earlier), val_size * 2) :]
    val_rows = stratified_sample(val_pool_window, val_size, seed=seed)
    val_ids = {r["problem_id"] for r in val_rows}
    train_pool_rows = [r for r in earlier if r["problem_id"] not in val_ids]

    # Paranoid anti-leakage assertion.
    test_ids = {r["problem_id"] for r in test_rows}
    train_ids = {r["problem_id"] for r in train_pool_rows}
    assert not (val_ids & test_ids)
    assert not (val_ids & train_ids)
    assert not (train_ids & test_ids)

    # Save prompt-only manifest for Modal inference (lightweight, no huge private test payloads uploaded to GPU!).
    def _prompt_only(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if k != "tests"}

    receipt: dict[str, Any] = {
        "dataset_repo": DATASET_REPO,
        "release": "release_v6",
        "platforms": list(NATIVE_STDIN_PLATFORMS),
        "seed": seed,
        "total_stdin_problems": len(problems),
        "counts": {
            "val": len(val_rows),
            "test": len(test_rows),
            "train_pool": len(train_pool_rows),
        },
        "difficulty_counts": {
            "val": dict(Counter(r["difficulty"] for r in val_rows)),
            "test": dict(Counter(r["difficulty"] for r in test_rows)),
            "train_pool": dict(Counter(r["difficulty"] for r in train_pool_rows)),
        },
        "platform_counts": {
            "val": dict(Counter(r["platform"] for r in val_rows)),
            "test": dict(Counter(r["platform"] for r in test_rows)),
            "train_pool": dict(Counter(r["platform"] for r in train_pool_rows)),
        },
        "date_ranges": {
            "val": [val_rows[0]["contest_date"], val_rows[-1]["contest_date"]],
            "test": [test_rows[0]["contest_date"], test_rows[-1]["contest_date"]],
            "train_pool": [train_pool_rows[0]["contest_date"], train_pool_rows[-1]["contest_date"]] if train_pool_rows else [],
        },
        "file_sha256": {},
    }

    # Write lightweight prompt files (committed-safe) and full test suites into a local data dir.
    receipt["file_sha256"]["multilcb_val_100_prompts.jsonl"] = write_jsonl(
        out_dir / "multilcb_val_100_prompts.jsonl", [_prompt_only(r) for r in val_rows]
    )
    receipt["file_sha256"]["multilcb_test_200_prompts.jsonl"] = write_jsonl(
        out_dir / "multilcb_test_200_prompts.jsonl", [_prompt_only(r) for r in test_rows]
    )
    # Full suites with private tests are stored in scratch/local cache (can exceed 10 MB git App limit).
    full_dir = out_dir / "local_suites"
    receipt["file_sha256"]["local_suites/multilcb_val_100.jsonl"] = write_jsonl(
        full_dir / "multilcb_val_100.jsonl", val_rows
    )
    receipt["file_sha256"]["local_suites/multilcb_test_200.jsonl"] = write_jsonl(
        full_dir / "multilcb_test_200.jsonl", test_rows
    )

    (out_dir / "data_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    receipt = build_splits(args.out_dir, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
