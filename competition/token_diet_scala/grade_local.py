"""Grade Scala generations on this machine with the same grader code that produced the reported results.

Runs the body of modal_grade_scala.grade_scala_remote in this process (Modal's ``.local()``: no account,
no network). It expects scalac 3.4.2 at /opt/scala3 and OpenJDK 23, so run it in Dockerfile.grader.
From competition/, with the inputs in the current directory:

  docker build -f token_diet_scala/Dockerfile.grader -t td-scala-grader .
  docker run --rm --network none -v "$PWD:/work" td-scala-grader \
      --generations-jsonl /work/gens.jsonl --pool-jsonl /work/pool131.jsonl \
      --tests-jsonl /work/tests131.jsonl --out-jsonl /work/graded.jsonl

gens.jsonl comes from ``score_runs.py convert``; pool131/tests131 from ``build_tests131.py``.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "token_diet_scala_sft"))
import modal_grade_scala as grader  # noqa: E402


def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--generations-jsonl", required=True)
    p.add_argument("--pool-jsonl", required=True)
    p.add_argument("--tests-jsonl", required=True)
    p.add_argument("--out-jsonl", required=True)
    # Fewer workers than cores, as on Modal: JVM GC/JIT threads need headroom or slow runs become false TLEs.
    p.add_argument("--workers", type=int, default=max(1, min(grader.WORKERS, (os.cpu_count() or 2) - 2)))
    args = p.parse_args()

    gens = _jsonl(args.generations_jsonl)
    pool = {r["problem_id"]: r for r in _jsonl(args.pool_jsonl)}
    tests = {r["problem_id"]: r["tests"] for r in _jsonl(args.tests_jsonl)}
    to_grade, pre = grader.prepare_gens(gens, pool)
    print(f"[grade-local] {len(to_grade)} of {len(gens)} attempts have code; workers={args.workers}", flush=True)
    tests_needed = {s["problem_id"]: tests[s["problem_id"]] for s in to_grade}
    graded = {r["attempt_id"]: r for r in grader.grade_scala_remote.local(to_grade, tests_needed, args.workers)}

    rows = [grader.merge_graded(g, graded.get(g["attempt_id"]), pre.get(g["attempt_id"])) for g in gens]
    out = Path(args.out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"total_graded": len(rows), "status_counts": Counter(r["status"] for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
