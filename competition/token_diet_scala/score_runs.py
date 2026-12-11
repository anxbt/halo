"""Turn eval generations into grader input, and score graded runs against a base run.

  python3 score_runs.py convert <results_dir> <run_id> <out_gens.jsonl>
  python3 score_runs.py score <graded_base.jsonl> <graded_other.jsonl> ...

``score`` prints pass@1 per run and the per-problem paired bootstrap 95% interval against the first file.
"""

import json
import random
import sys
from collections import Counter, defaultdict
from statistics import mean


def convert(results_dir, run_id, out):
    rows = [json.loads(l) for l in open(f"{results_dir}/{run_id}/raw_generations.jsonl")]
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps({
                "attempt_id": f"{run_id}|{r['experiment_seed']}|{r['problem_id']}",
                "problem_id": r["problem_id"], "experiment_seed": r["experiment_seed"],
                "harmony_final": r["final_text"] or "", "finish_reason": r["finish_reason"],
                "total_tokens": r["total_tokens"],
            }) + "\n")
    print(out, len(rows))


def load(path):
    rows = [json.loads(l) for l in open(path)]
    per = defaultdict(list)
    for r in rows:
        per[r["problem_id"]].append(r["status"] == "pass")
    return rows, {p: mean(v) for p, v in per.items()}


def score(paths):
    base_rows, base = load(paths[0])
    rng = random.Random(0)
    for path in paths:
        rows, rate = load(path)
        pids = sorted(set(base) & set(rate))
        d = [rate[p] - base[p] for p in pids]
        boots = sorted(mean(rng.choice(d) for _ in d) for _ in range(5000))
        st = Counter(r["status"] for r in rows)
        print(f"{path.split('/')[-1]:28s} pass@1 {100 * mean(rate[p] for p in pids):5.1f}%  "
              f"solved@n {sum(rate[p] > 0 for p in pids):3d}/{len(pids)}  "
              f"vs base {100 * mean(d):+5.1f} pp [95% CI {100 * boots[125]:+5.1f}, {100 * boots[4875]:+5.1f}]  "
              f"mean tok {mean(r['total_tokens'] for r in rows):6.0f}  "
              f"compile_err {st['compile_error']:3d} trunc {st['truncated']:3d} n={len(rows)}")


if __name__ == "__main__":
    {"convert": lambda a: convert(*a), "score": score}[sys.argv[1]](sys.argv[2:])
