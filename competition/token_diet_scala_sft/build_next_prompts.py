"""Build batched Modal job JSONL files for the 4-step Scala 3 data-generation ladder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

INITIAL_SCHEDULE = [
    ("low", 0.6, 8192),
    ("low", 0.7, 8192),
    ("low", 0.8, 8192),
    ("low", 0.8, 8192),
    ("low", 0.9, 8192),
    ("low", 0.9, 8192),
    ("low", 1.0, 8192),
    ("low", 1.0, 8192),
]


def _seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def initial_jobs(row: dict[str, Any]) -> list[dict[str, Any]]:
    """The 8 direct drafts for one pool row."""
    pid = row["problem_id"]
    msgs = [
        {"role": "system", "content": row["system_prompt"]},
        {"role": "user", "content": row["user_prompt"]},
    ]
    jobs: list[dict[str, Any]] = []
    for idx, (effort, temp, max_tok) in enumerate(INITIAL_SCHEDULE):
        aid = f"{pid}__init_{idx}_{effort}"
        jobs.append({
            "attempt_id": aid,
            "parent_attempt_id": None,
            "problem_id": pid,
            "stage_kind": "direct_draft",
            "turn_index": 0,
            "reasoning_effort": effort,
            "temperature": temp,
            "max_tokens": max_tok,
            "request_seed": _seed(aid),
            "messages": msgs,
        })
    return jobs


def repair_jobs(
    row: dict[str, Any],
    attempts: list[dict[str, Any]],
    id_tag: str = "rep1",
    only_statuses: tuple[str, ...] = ("compile_error", "tle"),
    include_high: bool = False,
) -> list[dict[str, Any]]:
    """Up to 2 repair turns for one problem's graded attempts (+ optional high fallback)."""
    pid = row["problem_id"]
    has_pass = any(a.get("all_passed") for a in attempts)
    jobs: list[dict[str, Any]] = []

    # 1. Pick up to 2 broken (compile_error or tle) drafts to repair
    ce_drafts = [a for a in attempts if a.get("status") in only_statuses and a.get("extracted_scala_code")]
    ce_drafts.sort(key=lambda a: (0 if a["reasoning_effort"] == "low" else 1, a.get("total_output_tokens", 0)))
    picked: list[dict[str, Any]] = []
    seen_ecodes: set[str] = set()
    for d in ce_drafts:
        ec = d["status"] + ":" + ",".join(d.get("scalac_error_codes") or [])
        if len(picked) < 2 and (ec not in seen_ecodes or len(picked) == 0):
            picked.append(d)
            seen_ecodes.add(ec)
    for d in ce_drafts:
        if len(picked) >= 2:
            break
        if d not in picked:
            picked.append(d)

    for idx, d in enumerate(picked):
        effort = "low"
        max_tok = 8192
        if d.get("status") == "tle":
            repair_user = (
                "Your Scala 3 program compiled cleanly, but froze in an infinite loop on Test 0 (15s Time Limit Exceeded: "
                f"`{d.get('error_excerpt', 'test 0: TLE')}`).\n\n"
                "Inspect your input reader (`FastScanner` / `readByte` / `while` loops) and loop indices carefully—remember "
                "Scala has no `++` operator, so any buffer index like `buffer(ptr)` MUST explicitly advance `ptr += 1` before returning! "
                "Fix the infinite loop / performance bug and output the complete corrected Scala 3 program inside a single ```scala code block."
            )
        else:
            repair_user = (
                "Your Scala 3 code failed to compile with `scalac 3.4.2`:\n\n"
                f"```text\n{d.get('scalac_stderr_clean', d.get('error_excerpt', ''))[:1500]}\n```\n\n"
                "Fix the compilation error and output the complete, corrected Scala 3 program inside a single ```scala code block."
            )
        aid = f"{pid}__{id_tag}_{idx}_{effort}"
        jobs.append({
            "attempt_id": aid,
            "parent_attempt_id": d["attempt_id"],
            "problem_id": pid,
            "stage_kind": "compiler_repair",
            "turn_index": 1,
            "reasoning_effort": effort,
            "temperature": 0.65,
            "max_tokens": max_tok,
            "request_seed": _seed(aid),
            "messages": [
                {"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": row["user_prompt"]},
                {"role": "assistant", "content": d.get("harmony_final") or f"```scala\n{d['extracted_scala_code']}\n```"},
                {"role": "user", "content": repair_user},
            ],
        })

    # 2. Optional capped high-effort fallback (disabled by default after dry-run showed 26/26 truncated)
    if include_high and not has_pass:
        for idx, temp in enumerate((0.8, 1.0)):
            aid = f"{pid}__high_{idx}"
            jobs.append({
                "attempt_id": aid,
                "parent_attempt_id": None,
                "problem_id": pid,
                "stage_kind": "high_fallback",
                "turn_index": 0,
                "reasoning_effort": "high",
                "temperature": temp,
                "max_tokens": 12288,
                "request_seed": _seed(aid),
                "messages": [
                    {"role": "system", "content": row["system_prompt"]},
                    {"role": "user", "content": row["user_prompt"]},
                ],
            })
    return jobs


def bridge_jobs(row: dict[str, Any], teacher_ref: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """3 Python->Scala bridge drafts for one unsolved problem; [] when no reference exists."""
    pid = row["problem_id"]
    ref_lang = row.get("reference_lang") or "python"
    ref_code = row.get("reference_solution")
    if teacher_ref:
        ref_lang = teacher_ref["lang"]
        ref_code = teacher_ref["code"]
    if not ref_code:
        return []
    bridge_user = (
        f"{row['user_prompt']}\n\n"
        f"### Verified Reference Algorithm ({ref_lang}):\n"
        f"```{ref_lang}\n{ref_code[:6000]}\n```\n\n"
        "Write a clean, idiomatic Scala 3 program implementing this algorithm that reads from stdin and writes to stdout. "
        "Reason about the problem directly as a standalone Scala 3 solution without mentioning the reference snippet."
    )
    jobs: list[dict[str, Any]] = []
    for idx, (effort, temp, max_tok) in enumerate((("low", 0.5, 8192), ("low", 0.8, 8192), ("low", 1.0, 8192))):
        aid = f"{pid}__bridge_{idx}_{effort}"
        jobs.append({
            "attempt_id": aid,
            "parent_attempt_id": None,
            "problem_id": pid,
            "stage_kind": "python_bridge",
            "turn_index": 0,
            "reasoning_effort": effort,
            "temperature": temp,
            "max_tokens": max_tok,
            "request_seed": _seed(aid),
            "messages": [
                {"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": bridge_user},
            ],
        })
    return jobs


def build_initial(
    pool_path: Path,
    out_jsonl: Path,
    only_dryrun: bool = False,
    exclude_dryrun: bool = False,
    only_pids: set[str] | None = None,
) -> int:
    pool = _load_jsonl(pool_path)
    if only_dryrun:
        pool = [r for r in pool if r.get("is_dryrun_50")]
    if exclude_dryrun:
        pool = [r for r in pool if not r.get("is_dryrun_50")]
    if only_pids is not None:
        pool = [r for r in pool if r["problem_id"] in only_pids]
    jobs = [j for row in pool for j in initial_jobs(row)]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
    print(f"[prompts:initial] problems={len(pool)} jobs={len(jobs)} -> {out_jsonl}")
    return len(jobs)


def build_repair_and_high(
    pool_path: Path,
    graded_initial_path: Path,
    out_jsonl: Path,
    only_dryrun: bool = False,
    exclude_dryrun: bool = False,
    include_high: bool = False,
    id_tag: str = "rep1",
    only_statuses: tuple[str, ...] = ("compile_error", "tle"),
    only_pids: set[str] | None = None,
) -> int:
    pool = {
        r["problem_id"]: r
        for r in _load_jsonl(pool_path)
        if (not only_dryrun or r.get("is_dryrun_50"))
        and (not exclude_dryrun or not r.get("is_dryrun_50"))
        and (only_pids is None or r["problem_id"] in only_pids)
    }
    graded = [r for r in _load_jsonl(graded_initial_path) if r["problem_id"] in pool]

    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in graded:
        by_pid.setdefault(r["problem_id"], []).append(r)

    jobs: list[dict[str, Any]] = []
    for pid, row in sorted(pool.items()):
        jobs += repair_jobs(row, by_pid.get(pid, []), id_tag, only_statuses, include_high)
    repair_count = sum(1 for j in jobs if j["stage_kind"] == "compiler_repair")
    high_count = len(jobs) - repair_count

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
    print(f"[prompts:repair_and_high] repair_jobs={repair_count} high_jobs={high_count} total={len(jobs)} -> {out_jsonl}")
    return len(jobs)


def build_python_bridge(
    pool_path: Path,
    graded_paths: list[Path],
    out_jsonl: Path,
    only_dryrun: bool = False,
    exclude_dryrun: bool = False,
    teacher_refs_jsonl: Path | None = None,
    only_pids: set[str] | None = None,
) -> int:
    pool = {
        r["problem_id"]: r
        for r in _load_jsonl(pool_path)
        if (not only_dryrun or r.get("is_dryrun_50"))
        and (not exclude_dryrun or not r.get("is_dryrun_50"))
        and (only_pids is None or r["problem_id"] in only_pids)
    }
    ext_refs: dict[str, dict[str, Any]] = {}
    if teacher_refs_jsonl and teacher_refs_jsonl.exists():
        for r in _load_jsonl(teacher_refs_jsonl):
            if r.get("verified_pass") and r.get("code"):
                ext_refs[r["problem_id"]] = r

    passed_pids: set[str] = set()
    for gp in graded_paths:
        for r in _load_jsonl(gp):
            if r.get("all_passed"):
                passed_pids.add(r["problem_id"])

    jobs: list[dict[str, Any]] = []
    for pid, row in sorted(pool.items()):
        if pid not in passed_pids:
            jobs += bridge_jobs(row, ext_refs.get(pid))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
    print(f"[prompts:python_bridge] jobs={len(jobs)} -> {out_jsonl}")
    return len(jobs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["initial", "repair_and_high", "python_bridge"], required=True)
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--graded-jsonl", type=Path, nargs="*", default=[])
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--teacher-refs-jsonl", type=Path, default=None)
    p.add_argument("--only-dryrun", action="store_true")
    p.add_argument("--exclude-dryrun", action="store_true")
    p.add_argument("--include-high-fallback", action="store_true")
    p.add_argument("--id-tag", default="rep1")
    p.add_argument("--only-tle", action="store_true")
    p.add_argument("--only-problem-ids", nargs="*", default=None)
    args = p.parse_args()
    only_pids = set(args.only_problem_ids) if args.only_problem_ids else None

    if args.stage == "initial":
        build_initial(
            args.pool_jsonl,
            args.out_jsonl,
            only_dryrun=args.only_dryrun,
            exclude_dryrun=args.exclude_dryrun,
            only_pids=only_pids,
        )
    elif args.stage == "repair_and_high":
        if not args.graded_jsonl:
            raise ValueError("--graded-jsonl required for repair_and_high")
        sts = ("tle",) if args.only_tle else ("compile_error", "tle")
        build_repair_and_high(
            args.pool_jsonl,
            args.graded_jsonl[0],
            args.out_jsonl,
            only_dryrun=args.only_dryrun,
            exclude_dryrun=args.exclude_dryrun,
            include_high=args.include_high_fallback,
            id_tag=args.id_tag,
            only_statuses=sts,
            only_pids=only_pids,
        )
    elif args.stage == "python_bridge":
        build_python_bridge(
            args.pool_jsonl,
            args.graded_jsonl,
            args.out_jsonl,
            only_dryrun=args.only_dryrun,
            exclude_dryrun=args.exclude_dryrun,
            teacher_refs_jsonl=args.teacher_refs_jsonl,
            only_pids=only_pids,
        )


if __name__ == "__main__":
    main()
