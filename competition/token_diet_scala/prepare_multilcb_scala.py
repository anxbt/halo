"""Build the exact 131-problem Multi-LCB Scala calibration dataset (2025-02-01..2025-04-06).

Matches ``https://multi-lcb.github.io/data/lcb/GPT-OSS-20B%20(High)/scala.jsonl`` task-for-task
(82 AtCoder native STDIN/STDOUT + 49 LeetCode converted via Multi-LCB's ``prompt_enhancer`` v2),
storing lightweight prompts + published reference scores + SHA-256 receipts.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import pickle
import sys
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from prompt_enhancer import create_version_specific_enhancer
from prompt_enhancer.unified_converter import ConverterFactory

DATASET_REPO = "livecodebench/code_generation_lite"
RELEASE_FILES = [f"test{'' if i == 1 else i}.jsonl" for i in range(1, 7)]
PUBLISHED_BASE = "https://multi-lcb.github.io/data/lcb"

# Exact Multi-LCB Scala prompt constants (from Multi-LCB/lcb_runner/prompts/code_generation.py).
SYSTEM_PROMPT_SCALA = (
    "You are an expert Scala programmer. You will be given a question (problem specification) "
    "and will generate a correct Scala program that matches the specification and passes all tests."
)

FORMAT_WITHOUT_STARTER_SCALA = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the scala program runs, it reads the inputs, runs the algorithm and writes "
    "output to STDOUT.\n\n\n"
    "```scala\n"
    "// YOUR CODE HERE\n"
    "```\n\n"
    "### Answer: (use the provided format with backticks)\n\n"
)


class _StringOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Refused class {module}.{name} in test payload")


def decode_raw_tests(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        payload = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        items = json.loads(_StringOnlyUnpickler(io.BytesIO(payload)).load())
    return [t for t in items if isinstance(t, dict)]


def parse_raw_json_param(data: str) -> dict[str, Any]:
    """Exact replica of Multi-LCB ``Test.parse_raw_json``."""
    if not data.strip():
        return {"param_0": data}
    lines = [raw for raw in data.split("\n") if raw.strip() != ""]
    parsed_values = [json.loads(raw) for raw in lines]
    if len(parsed_values) > 1:
        return {f"param_{i}": val for i, val in enumerate(parsed_values)}
    if len(parsed_values) == 1:
        return {"param_0": parsed_values[0]}
    return {"param_0": ""}


def convert_tests_to_stdin(raw_tests: list[dict[str, Any]], format_version: str = "v2") -> list[dict[str, str]]:
    """Exact replica of Multi-LCB ``CodeGenerationProblem.__post_init__`` functional -> STDIN/STDOUT conversion."""
    func_indices: list[int] = []
    func_payload: list[dict[str, Any]] = []
    out: list[dict[str, str]] = []
    for idx, t in enumerate(raw_tests):
        ttype = str(t.get("testtype", "stdin")).lower()
        inp = str(t.get("input", ""))
        exp = str(t.get("output", ""))
        if ttype == "functional":
            func_indices.append(idx)
            new_in = parse_raw_json_param(inp)
            new_out = parse_raw_json_param(exp)
            func_payload.append({"input": new_in, "output": new_out["param_0"]})
            out.append({"input": "", "output": ""})
        else:
            out.append({"input": inp, "output": exp})

    if func_payload:
        converter = ConverterFactory.create_converter(format_version)
        converted = converter.convert_all_tests(func_payload)
        for pos, conv in zip(func_indices, converted, strict=True):
            s_in = conv["stdin"]
            if s_in and not s_in.endswith("\n"):
                s_in += "\n"
            s_out = conv["stdout"]
            if s_out and not s_out.endswith("\n"):
                s_out += "\n"
            out[pos] = {"input": s_in, "output": s_out}
    return out


def format_multilcb_scala_prompt(question_content: str, platform: str, format_version: str = "v2") -> str:
    """Exact replica of Multi-LCB ``get_enhanced_question_template_answer`` for Scala."""
    base_prompt = f"### Question:\n{question_content}\n\n"
    if platform == "leetcode":
        enhancer = create_version_specific_enhancer(format_version)
        enhanced = enhancer.enhance_prompt(base_prompt, question_content)
        enhanced += "```scala\n// YOUR CODE HERE\n```\n\n"
        enhanced += "### Answer: (use the provided format with backticks)\n\n"
        return enhanced.replace("<param:plang>", "scala").replace("<param:Plang>", "Scala").replace("<param:comment>", "//")
    return base_prompt + FORMAT_WITHOUT_STARTER_SCALA


def fetch_published_reference() -> dict[str, Any]:
    ref: dict[str, Any] = {}
    for model_name in ("GPT-OSS-20B (High)", "GPT-OSS-20B"):
        enc = urllib.parse.quote(model_name, safe="")
        meta = json.loads(urllib.request.urlopen(f"{PUBLISHED_BASE}/{enc}/meta.json").read().decode("utf-8"))
        rows = [
            json.loads(line)
            for line in urllib.request.urlopen(f"{PUBLISHED_BASE}/{enc}/scala.jsonl").read().decode("utf-8").splitlines()
            if line.strip()
        ]
        ref[model_name] = {
            "meta": meta,
            "count": len(rows),
            "overall_pass": round(sum(float(r["pass"]) for r in rows) / len(rows), 6),
            "by_platform": {
                p: round(
                    sum(float(r["pass"]) for r in rows if r["platform"] == p)
                    / sum(1 for r in rows if r["platform"] == p),
                    6,
                )
                for p in sorted({r["platform"] for r in rows})
            },
            "tasks": {str(r["task_id"]): r for r in rows},
        }
    return ref


def write_bytes_sha(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_scala_131(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    published = fetch_published_reference()
    target_tasks = published["GPT-OSS-20B (High)"]["tasks"]
    target_ids = set(target_tasks.keys())

    matched: dict[str, tuple[str, dict[str, Any]]] = {}
    for fn in RELEASE_FILES:
        path = hf_hub_download(DATASET_REPO, fn, repo_type="dataset")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = str(row.get("question_id") or "").strip()
                if qid in target_ids and qid not in matched:
                    matched[qid] = (fn, row)

    missing = sorted(target_ids - set(matched.keys()))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} Multi-LCB task IDs in release_v6: {missing[:10]}")

    prompt_rows: list[dict[str, Any]] = []
    leetcode_suites: dict[str, list[dict[str, str]]] = {}
    atcoder_files: Counter[str] = Counter()

    for qid in sorted(target_ids, key=lambda k: (target_tasks[k]["date"], k)):
        fn, row = matched[qid]
        platform = str(row.get("platform") or "").strip().lower()
        difficulty = str(row.get("difficulty") or "unknown").strip().lower()
        contest_date = datetime.fromisoformat(str(row["contest_date"])).date().isoformat()
        content = str(row.get("question_content") or "")
        pub_raw = decode_raw_tests(row.get("public_test_cases"))
        priv_raw = decode_raw_tests(row.get("private_test_cases"))
        tests = convert_tests_to_stdin(pub_raw + priv_raw, format_version="v2")
        if not tests:
            raise RuntimeError(f"Zero tests decoded for task {qid}")

        if platform == "leetcode":
            leetcode_suites[qid] = tests
        else:
            atcoder_files[fn] += 1

        prompt_rows.append(
            {
                "source": "multilcb_scala",
                "problem_id": qid,
                "platform": platform,
                "release_file": fn,
                "contest_id": str(row.get("contest_id") or ""),
                "contest_date": contest_date,
                "difficulty": difficulty,
                "question_title": str(row.get("question_title") or "").strip(),
                "question_content": content,
                "system_prompt": SYSTEM_PROMPT_SCALA,
                "user_prompt": format_multilcb_scala_prompt(content, platform, format_version="v2"),
                "num_public_tests": len(pub_raw),
                "num_private_tests": len(priv_raw),
                "published_high_pass": float(target_tasks[qid]["pass"]),
                "published_default_pass": float(published["GPT-OSS-20B"]["tasks"][qid]["pass"]),
            }
        )

    pub_sha = write_bytes_sha(
        out_dir / "published_reference_131.json",
        (json.dumps(published, indent=2) + "\n").encode("utf-8"),
    )
    prompts_sha = write_bytes_sha(
        out_dir / "multilcb_scala_131_prompts.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prompt_rows).encode("utf-8"),
    )
    lc_gz = gzip.compress(json.dumps(leetcode_suites, ensure_ascii=False).encode("utf-8"), compresslevel=6)
    lc_sha = write_bytes_sha(out_dir / "local_suites/leetcode_49_tests.json.gz", lc_gz)

    receipt = {
        "dataset_repo": DATASET_REPO,
        "release": "release_v6",
        "format_version": "v2",
        "enhance_prompts": True,
        "total_problems": len(prompt_rows),
        "platform_counts": dict(Counter(r["platform"] for r in prompt_rows)),
        "difficulty_counts": dict(Counter(r["difficulty"] for r in prompt_rows)),
        "atcoder_release_files": dict(atcoder_files),
        "date_range": [prompt_rows[0]["contest_date"], prompt_rows[-1]["contest_date"]],
        "leetcode_tests_gz_bytes": len(lc_gz),
        "published_reference_summary": {
            k: {"overall_pass": v["overall_pass"], "by_platform": v["by_platform"], "meta": v["meta"]}
            for k, v in published.items()
        },
        "file_sha256": {
            "published_reference_131.json": pub_sha,
            "multilcb_scala_131_prompts.jsonl": prompts_sha,
            "local_suites/leetcode_49_tests.json.gz": lc_sha,
        },
    }
    (out_dir / "data_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "data")
    args = parser.parse_args()
    receipt = build_scala_131(args.out_dir)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
