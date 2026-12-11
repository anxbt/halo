"""Build pool131.jsonl + tests131.jsonl, the grader inputs for the 131 Multi-LCB Scala problems.

Tests are decoded as prepare_multilcb_scala.py does (public + private, v2 stdin conversion).
test6.jsonl is livecodebench/code_generation_lite (Hugging Face dataset), file test6.jsonl.

  python3 build_tests131.py <test6.jsonl> <out dir>
"""

import json
import sys
from pathlib import Path

from prepare_multilcb_scala import convert_tests_to_stdin, decode_raw_tests

HERE = Path(__file__).resolve().parent

test6, out = Path(sys.argv[1]), Path(sys.argv[2])
prompts = {json.loads(l)["problem_id"]: json.loads(l) for l in (HERE / "data/multilcb_scala_131_prompts.jsonl").open()}
tests = {}
with test6.open(encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row.get("question_id") or "").strip()
        if qid in prompts and qid not in tests:
            raw = decode_raw_tests(row.get("public_test_cases")) + decode_raw_tests(row.get("private_test_cases"))
            tests[qid] = convert_tests_to_stdin(raw, format_version="v2")

missing = sorted(set(prompts) - set(tests))
assert not missing, f"missing {len(missing)}: {missing[:5]}"
for qid, p in prompts.items():
    want = int(p["num_public_tests"]) + int(p["num_private_tests"])
    assert len(tests[qid]) == want and all(t["input"] or t["output"] for t in tests[qid]), qid

out.mkdir(parents=True, exist_ok=True)
with (out / "pool131.jsonl").open("w") as f:
    for qid, p in prompts.items():
        f.write(json.dumps({"problem_id": qid, "num_graded_tests": len(tests[qid]), "user_prompt": p["user_prompt"]}) + "\n")
with (out / "tests131.jsonl").open("w") as f:
    for qid in prompts:
        f.write(json.dumps({"problem_id": qid, "tests": tests[qid]}) + "\n")
print("problems", len(tests), "tests", sum(len(v) for v in tests.values()))
