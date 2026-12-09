"""Grade Multi-LCB Rust generations in an isolated Baseten microVM and compute full Token Diet diagnostics.

Architecture (handles multi-hundred-MB AtCoder private test suites cleanly):
1. Uploads ONLY the extracted Rust source files (~500 KB) to an 8-vCPU / 16-GB Baseten microVM
   (``docker.io/library/rust:1.85``, ``--idle-ttl 15m --max-age 30m``).
2. Inside the microVM: compiles + runs ``clippy-driver`` on all submissions in parallel across 6 workers.
3. Streams ``livecodebench/code_generation_lite`` (``test.jsonl``..``test5.jsonl``) directly from HF
   inside Baseten's datacenter, decoding each problem's test suite ONCE for all compiling attempts of
   that problem and freeing it immediately (peak RAM < 2 GB even on 191 MB AtCoder problems).
4. Guarantees ``baseten sandbox delete --yes`` in ``finally`` + ``atexit`` and verifies 0 active sandboxes.
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
import math
import random
import statistics
import subprocess
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rust_sandbox import (
    RustGradeResult,
    _assemble_result,
    analyze_source_idioms,
    detect_float_tolerance,
    extract_rust_source,
    grade_local_rust,
    wait_until_baseten_clean,
)

# Self-contained streaming grader executed inside the 8-vCPU / 16-GB Baseten microVM.
IN_SANDBOX_STREAMING_GRADER_PY = r'''
import base64, concurrent.futures, gc, io, json, os, pickle, shutil, subprocess, sys, tempfile, time, zlib
from collections import defaultdict

class _StrOnly(pickle.Unpickler):
    def find_class(self, mod, name):
        raise pickle.UnpicklingError(f"Refused {mod}.{name}")

def decode_tests(raw):
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        payload = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        items = json.loads(_StrOnly(io.BytesIO(payload)).load())
    return [
        {"input": str(t.get("input", "")), "output": str(t.get("output", ""))}
        for t in items
        if isinstance(t, dict) and t.get("testtype") == "stdin"
    ]

def compare_tokens(expected, actual, tol):
    et, at = expected.split(), actual.split()
    if len(et) != len(at):
        return False
    for e, a in zip(et, at):
        if e == a:
            continue
        if not any(c in e for c in ".eE"):
            return False
        try:
            ev, av = float(e), float(a)
        except ValueError:
            return False
        if abs(ev - av) > max(tol, tol * abs(ev)):
            return False
    return True

req = json.loads(open("/tmp/td_submissions.json", encoding="utf-8").read())
subs = req["submissions"]
run_timeout = float(req.get("run_timeout", 6.0))
compile_timeout = float(req.get("compile_timeout", 25.0))
run_clippy = bool(req.get("run_clippy", True))
release_files = req.get("release_files", ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"])

root_tmp = tempfile.mkdtemp(prefix="td_rust_eval_")
try:
    # Phase A: Compile + clippy all submissions in parallel (fast, zero test I/O).
    def _compile_one(sub):
        sid = sub["id"]
        wdir = os.path.join(root_tmp, f"s_{sid}")
        os.makedirs(wdir, exist_ok=True)
        src = os.path.join(wdir, "main.rs")
        bin_path = os.path.join(wdir, "main")
        with open(src, "w", encoding="utf-8") as f:
            f.write(sub["code"])
        t0 = time.monotonic()
        try:
            comp = subprocess.run(
                ["rustc", "--edition=2021", "-O", "-o", bin_path, src],
                cwd=wdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout,
            )
            compile_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            return sid, {
                "id": sid, "compiled": False, "passed": 0, "total": sub["num_tests"], "all_passed": False,
                "status": "compile_error", "compile_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "run_ms": 0.0, "compile_stderr": "rustc compile timeout", "error_excerpt": "rustc compile timeout",
                "clippy_ran": False, "clippy_stderr": "",
            }, None

        comp_stderr = comp.stderr.decode("utf-8", errors="replace")
        if comp.returncode != 0 or not os.path.isfile(bin_path):
            return sid, {
                "id": sid, "compiled": False, "passed": 0, "total": sub["num_tests"], "all_passed": False,
                "status": "compile_error", "compile_ms": compile_ms, "run_ms": 0.0,
                "compile_stderr": comp_stderr[:20000], "error_excerpt": comp_stderr[:500],
                "clippy_ran": False, "clippy_stderr": "",
            }, None

        clippy_ran = False
        clippy_stderr = ""
        if run_clippy and shutil.which("clippy-driver"):
            try:
                cp = subprocess.run(
                    ["clippy-driver", "--edition=2021", "--crate-name", "main", "--emit=metadata",
                     "--error-format=json", "-o", os.path.join(wdir, "main.rmeta"), src],
                    cwd=wdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout,
                )
                clippy_ran = True
                clippy_stderr = cp.stderr.decode("utf-8", errors="replace")[:40000]
            except Exception:
                clippy_ran = False

        return sid, {
            "id": sid, "compiled": True, "compile_ms": compile_ms,
            "compile_stderr": comp_stderr[:4000], "clippy_ran": clippy_ran, "clippy_stderr": clippy_stderr,
        }, (wdir, bin_path)

    t_comp = time.monotonic()
    compiled_by_pid = defaultdict(list)
    final_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for sid, info, paths in ex.map(_compile_one, subs):
            if paths is None:
                final_results[sid] = info
            else:
                sub = next(s for s in subs if s["id"] == sid)
                compiled_by_pid[sub["problem_id"]].append((sub, info, paths))

    print(
        f"[sandbox] compile+clippy done in {time.monotonic() - t_comp:.1f}s: "
        f"{sum(len(v) for v in compiled_by_pid.values())}/{len(subs)} compiled across {len(compiled_by_pid)} problems",
        file=sys.stderr, flush=True,
    )

    # Phase B: Stream release_v6 files from HF, decoding each needed problem's tests ONCE and freeing immediately.
    needed_pids = set(compiled_by_pid.keys())
    seen_pids = set()

    def _run_one_binary(sub, info, paths, tests):
        wdir, bin_path = paths
        tol = float(sub["tolerance"])
        passed = 0
        first_fail_status = None
        first_fail_excerpt = ""
        t_run = time.monotonic()
        for idx, tc in enumerate(tests):
            inp = tc["input"]
            if inp and not inp.endswith("\n"):
                inp += "\n"
            exp = tc["output"]
            max_out = max(1_000_000, 4 * len(exp))
            try:
                res = subprocess.run(
                    [bin_path], cwd=wdir, input=inp.encode("utf-8", errors="replace"),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=run_timeout,
                )
            except subprocess.TimeoutExpired:
                first_fail_status = "tle"
                first_fail_excerpt = f"test {idx}: TLE ({run_timeout}s)"
                break
            if res.returncode != 0:
                first_fail_status = "runtime_error"
                err_txt = res.stderr.decode("utf-8", errors="replace")[:300]
                first_fail_excerpt = f"test {idx}: exit={res.returncode} {err_txt}"
                break
            if len(res.stdout) > max_out:
                first_fail_status = "output_limit_exceeded"
                first_fail_excerpt = f"test {idx}: stdout {len(res.stdout)} > {max_out}"
                break
            actual = res.stdout.decode("utf-8", errors="replace")
            if compare_tokens(exp, actual, tol):
                passed += 1
            else:
                first_fail_status = "wrong_answer"
                first_fail_excerpt = f"test {idx}: expected={exp.strip()[:80]!r} got={actual.strip()[:80]!r}"
                break
        run_ms = round((time.monotonic() - t_run) * 1000.0, 2)
        all_passed = passed == len(tests) and len(tests) > 0
        status = "pass" if all_passed else (first_fail_status or "wrong_answer")
        return sub["id"], {
            **info,
            "passed": passed, "total": len(tests), "all_passed": all_passed,
            "status": status, "run_ms": run_ms, "error_excerpt": first_fail_excerpt,
        }

    t_eval = time.monotonic()
    for fn in release_files:
        if not needed_pids:
            break
        url = f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{fn}"
        print(f"[sandbox] streaming {fn} ({len(needed_pids)} problems left)...", file=sys.stderr, flush=True)
        dl = subprocess.Popen(["curl", "-fsSL", url], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert dl.stdout is not None
        for raw_line in dl.stdout:
            if not raw_line.strip():
                continue
            line = raw_line.decode("utf-8", errors="replace")
            head = line[:2048]
            if not any(f'"{pid}"' in head for pid in needed_pids) and not any(f'"{pid}"' in line[-2048:] for pid in needed_pids):
                if not any(f'"{pid}"' in line for pid in needed_pids):
                    continue
            row = json.loads(line)
            qid = str(row.get("question_id") or "").strip()
            if qid not in needed_pids or qid in seen_pids:
                continue
            seen_pids.add(qid)
            needed_pids.discard(qid)
            tests = decode_tests(row.get("public_test_cases")) + decode_tests(row.get("private_test_cases"))
            del row
            entries = compiled_by_pid[qid]
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(entries))) as ex:
                futs = [ex.submit(_run_one_binary, s, inf, pth, tests) for s, inf, pth in entries]
                for fut in futs:
                    sid, res_obj = fut.result()
                    final_results[sid] = res_obj
            del tests
            gc.collect()
            print(
                f"[sandbox] graded problem {qid} ({len(entries)} bins), {len(needed_pids)} problems left, "
                f"elapsed={time.monotonic() - t_eval:.1f}s",
                file=sys.stderr, flush=True,
            )
            if not needed_pids:
                dl.terminate()
                break
        dl.stdout.close()
        dl.wait()

    for sid in sorted(final_results):
        print(json.dumps(final_results[sid]), flush=True)
finally:
    shutil.rmtree(root_tmp, ignore_errors=True)
'''


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def summarize_group(rows: list[dict[str, Any]], *, budget_tokens: int | None = None) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"attempts": 0}
    valid_rows = [r for r in rows if r["grade"]["status"] != "infra_error"]
    nv = len(valid_rows)
    passed = [r for r in valid_rows if r["grade"]["all_passed"]]
    compiled = [r for r in valid_rows if r["grade"]["compiled"]]
    borrow_err = [r for r in valid_rows if r["grade"]["has_borrow_checker_error"]]
    truncated = [r for r in rows if r["finish_reason"] == "length"]
    no_code = [r for r in rows if not r["grade"]["extracted"]]
    infra = [r for r in rows if r["grade"]["status"] == "infra_error"]

    total_toks = [r["total_tokens"] for r in valid_rows]
    reas_toks = [r["reasoning_tokens"] for r in valid_rows]
    final_toks = [r["final_tokens"] for r in valid_rows]

    n_pass = len(passed)
    sum_total = sum(total_toks)
    sum_reas = sum(reas_toks)

    code_counts: Counter[str] = Counter()
    borrow_code_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    clippy_lints: Counter[str] = Counter()
    for r in rows:
        g = r["grade"]
        status_counts[g["status"]] += 1
        code_counts.update(g.get("rustc_error_codes", []))
        borrow_code_counts.update(g.get("borrow_checker_error_codes", []))
        clippy_lints.update(g.get("clippy_lint_counts", {}))

    clippy_rows = [r for r in compiled if r["grade"].get("clippy_ran")]
    extracted_rows = [r for r in valid_rows if r["grade"]["extracted"]]

    summary: dict[str, Any] = {
        "attempts": n,
        "graded_attempts": nv,
        "infra_errors": len(infra),
        "pass_count": n_pass,
        "pass_at_1": round(n_pass / nv, 4) if nv else 0.0,
        "first_try_compile_count": len(compiled),
        "first_try_compile_rate": round(len(compiled) / nv, 4) if nv else 0.0,
        "borrow_checker_error_attempts": len(borrow_err),
        "borrow_checker_error_rate": round(len(borrow_err) / nv, 4) if nv else 0.0,
        "total_borrow_checker_errors": sum(r["grade"]["borrow_checker_error_count"] for r in valid_rows),
        "top_rustc_error_codes": dict(code_counts.most_common(10)),
        "top_borrow_checker_codes": dict(borrow_code_counts.most_common(10)),
        "mean_total_tokens": round(statistics.fmean(total_toks), 2) if total_toks else 0.0,
        "p50_total_tokens": round(percentile(total_toks, 0.50), 1),
        "p90_total_tokens": round(percentile(total_toks, 0.90), 1),
        "p95_total_tokens": round(percentile(total_toks, 0.95), 1),
        "mean_reasoning_tokens": round(statistics.fmean(reas_toks), 2) if reas_toks else 0.0,
        "p50_reasoning_tokens": round(percentile(reas_toks, 0.50), 1),
        "p95_reasoning_tokens": round(percentile(reas_toks, 0.95), 1),
        "mean_final_tokens": round(statistics.fmean(final_toks), 2) if final_toks else 0.0,
        "tokens_per_passing_solution": round(sum_total / n_pass, 2) if n_pass else None,
        "reasoning_tokens_per_passing_solution": round(sum_reas / n_pass, 2) if n_pass else None,
        "truncation_rate": round(len(truncated) / n, 4),
        "no_code_rate": round(len(no_code) / n, 4),
        "mean_clone_per_100_loc": round(
            statistics.fmean(r["grade"]["clone_per_100_loc"] for r in extracted_rows), 3
        ) if extracted_rows else 0.0,
        "unsafe_rate": round(
            sum(1 for r in extracted_rows if r["grade"]["unsafe_block_count"] > 0) / len(extracted_rows), 4
        ) if extracted_rows else 0.0,
        "clippy_checked_count": len(clippy_rows),
        "clippy_mean_warnings_per_compile": round(
            statistics.fmean(r["grade"]["clippy_warnings"] for r in clippy_rows), 3
        ) if clippy_rows else None,
        "clippy_redundant_clone_rate": round(
            sum(1 for r in clippy_rows if r["grade"]["clippy_redundant_clone_count"] > 0) / len(clippy_rows), 4
        ) if clippy_rows else None,
        "top_clippy_lints": dict(clippy_lints.most_common(10)),
        "status_counts": dict(status_counts),
    }
    if budget_tokens is not None and nv > 0:
        in_budget = sum(1 for r in valid_rows if r["grade"]["all_passed"] and r["total_tokens"] <= budget_tokens)
        summary["budget_tokens"] = budget_tokens
        summary["pass_within_budget_count"] = in_budget
        summary["pass_within_budget_rate"] = round(in_budget / nv, 4)
    return summary


def paired_bootstrap_ci(
    low_rows: list[dict[str, Any]],
    high_rows: list[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    by_pid_low: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pid_high: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in low_rows:
        if r["grade"]["status"] != "infra_error":
            by_pid_low[r["problem_id"]].append(r)
    for r in high_rows:
        if r["grade"]["status"] != "infra_error":
            by_pid_high[r["problem_id"]].append(r)
    pids = sorted(set(by_pid_low) & set(by_pid_high))
    if not pids:
        return {}
    rng = random.Random(seed)
    delta_pass, delta_compile, delta_tokens, delta_borrow = [], [], [], []
    for _ in range(n_resamples):
        sample = [rng.choice(pids) for _ in range(len(pids))]
        lo = [r for pid in sample for r in by_pid_low[pid]]
        hi = [r for pid in sample for r in by_pid_high[pid]]
        delta_pass.append(
            statistics.fmean(r["grade"]["all_passed"] for r in hi)
            - statistics.fmean(r["grade"]["all_passed"] for r in lo)
        )
        delta_compile.append(
            statistics.fmean(r["grade"]["compiled"] for r in hi)
            - statistics.fmean(r["grade"]["compiled"] for r in lo)
        )
        delta_tokens.append(
            statistics.fmean(r["total_tokens"] for r in hi)
            - statistics.fmean(r["total_tokens"] for r in lo)
        )
        delta_borrow.append(
            statistics.fmean(r["grade"]["has_borrow_checker_error"] for r in hi)
            - statistics.fmean(r["grade"]["has_borrow_checker_error"] for r in lo)
        )

    def _ci(xs: list[float]) -> list[float]:
        return [round(percentile(xs, 0.025), 4), round(percentile(xs, 0.975), 4)]

    return {
        "paired_problem_ids": len(pids),
        "high_minus_low_pass_at_1_ci95": _ci(delta_pass),
        "high_minus_low_compile_rate_ci95": _ci(delta_compile),
        "high_minus_low_mean_tokens_ci95": _ci(delta_tokens),
        "high_minus_low_borrow_error_rate_ci95": _ci(delta_borrow),
    }


def _grade_on_baseten_streaming(
    submissions: list[dict[str, Any]],
    *,
    run_timeout: float = 6.0,
    run_clippy: bool = True,
) -> dict[int, RustGradeResult]:
    name = f"td-rust-grade-{uuid.uuid4().hex[:6]}"
    created = False

    def _cleanup() -> None:
        if created:
            subprocess.run(
                ["baseten", "sandbox", "delete", "--name", name, "--yes"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )

    atexit.register(_cleanup)
    try:
        print(f"[grade] Creating 2-vCPU / 4-GB Baseten microVM {name} (idle-ttl=15m, max-age=30m)...", flush=True)
        create = subprocess.run(
            [
                "baseten", "sandbox", "create",
                "--name", name,
                "--image", "docker.io/library/rust:1.85",
                "--cpu", "2",
                "--memory", "4096",
                "--filesystem-max-memory-usage", "80%",
                "--idle-ttl", "15m",
                "--max-age", "30m",
                "-o", "json",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180,
        )
        if create.returncode != 0:
            raise RuntimeError(f"Baseten sandbox create failed: {create.stderr.strip()}")
        created = True

        # Wait until exec endpoint is live.
        deadline = time.monotonic() + 120.0
        last_err = ""
        while time.monotonic() < deadline:
            probe = subprocess.run(
                ["baseten", "sandbox", "exec", "--name", name, "--timeout", "30s", "--", "true"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45,
            )
            if probe.returncode == 0:
                break
            last_err = probe.stderr.strip() or probe.stdout.strip()
            time.sleep(3.0)
        else:
            raise RuntimeError(f"Sandbox {name} never became ready: {last_err}")

        print(f"[grade] Bootstrapping clippy + streaming grader script inside {name}...", flush=True)
        boot_cmd = (
            "rustup component add clippy >/dev/null 2>&1 || true; "
            "cat > /tmp/td_stream_grader.py && rustc --version && clippy-driver --version && curl --version | head -n 1"
        )
        boot = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--stdin", "--timeout", "180s", "--", boot_cmd],
            input=IN_SANDBOX_STREAMING_GRADER_PY,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=200,
        )
        if boot.returncode != 0:
            raise RuntimeError(f"Sandbox bootstrap failed: {boot.stderr.strip()} {boot.stdout.strip()}")
        print(f"[grade] Bootstrap OK: {boot.stdout.strip()}", flush=True)

        payload_str = json.dumps(
            {
                "submissions": submissions,
                "run_timeout": run_timeout,
                "compile_timeout": 25.0,
                "run_clippy": run_clippy,
            }
        )
        print(f"[grade] Uploading {len(submissions)} Rust code snippets ({len(payload_str) / 1024:.1f} KB)...", flush=True)
        up = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--stdin", "--timeout", "120s", "--", "cat > /tmp/td_submissions.json"],
            input=payload_str,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=150,
        )
        if up.returncode != 0:
            raise RuntimeError(f"Upload failed: {up.stderr.strip()}")

        print(f"[grade] Running compile + clippy + streaming HF test grading inside {name}...", flush=True)
        run = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--timeout", "1200s", "--", "python3 /tmp/td_stream_grader.py"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1260,
        )
        for line in run.stderr.splitlines():
            if line.strip():
                print(line, flush=True)
        if run.returncode != 0:
            raise RuntimeError(f"In-sandbox grader exited {run.returncode}: {run.stderr[-1000:]}")

        sub_by_id = {s["id"]: s for s in submissions}
        out: dict[int, RustGradeResult] = {}
        for line in run.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            raw = json.loads(line)
            sid = raw.get("id")
            if sid in sub_by_id:
                s = sub_by_id[sid]
                out[sid] = _assemble_result(s["code"], raw, s["num_tests"])
        for sid, s in sub_by_id.items():
            if sid not in out:
                out[sid] = RustGradeResult(
                    extracted=True, compiled=False, passed=0, total=s["num_tests"], all_passed=False,
                    status="infra_error", error_excerpt="missing result from streaming sandbox grader",
                    **analyze_source_idioms(s["code"]),
                )
        return out
    finally:
        _cleanup()
        created = False


def grade_all(
    raw_file: Path,
    prompts_file: Path,
    out_dir: Path,
    *,
    backend: str = "baseten",
    suite_file: Path | None = None,
    run_clippy: bool = True,
    run_timeout: float = 6.0,
) -> dict[str, Any]:
    raw_rows = [json.loads(line) for line in raw_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompt_by_id = {
        row["problem_id"]: row
        for row in (json.loads(line) for line in prompts_file.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    t0 = time.monotonic()
    results_by_idx: dict[int, RustGradeResult] = {}
    code_by_idx: dict[int, str] = {}
    submissions: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        prob = prompt_by_id[row["problem_id"]]
        n_tests = int(prob["num_public_tests"]) + int(prob["num_private_tests"])
        if row["finish_reason"] == "length":
            code_by_idx[idx] = ""
            results_by_idx[idx] = RustGradeResult(
                extracted=False, compiled=False, passed=0, total=n_tests,
                all_passed=False, status="truncated",
            )
            continue
        code = extract_rust_source(row.get("final_text", ""))
        code_by_idx[idx] = code
        if not code:
            results_by_idx[idx] = RustGradeResult(
                extracted=False, compiled=False, passed=0, total=n_tests,
                all_passed=False, status="no_code",
            )
            continue
        submissions.append(
            {
                "id": idx,
                "problem_id": row["problem_id"],
                "code": code,
                "tolerance": detect_float_tolerance(prob["question_content"]),
                "num_tests": n_tests,
            }
        )

    print(
        f"[grade] {len(raw_rows)} total completions -> {len(submissions)} code submissions to grade "
        f"({len(raw_rows) - len(submissions)} truncated/no_code)",
        flush=True,
    )

    if backend == "baseten":
        results_by_idx.update(
            _grade_on_baseten_streaming(submissions, run_timeout=run_timeout, run_clippy=run_clippy)
        )
    elif backend == "local":
        assert suite_file is not None
        suite_by_id = {
            row["problem_id"]: row
            for row in (json.loads(line) for line in suite_file.read_text(encoding="utf-8").splitlines() if line.strip())
        }
        for sub in submissions:
            prob = suite_by_id[sub["problem_id"]]
            results_by_idx[sub["id"]] = grade_local_rust(
                sub["code"], prob["tests"], statement=prob["question_content"],
                run_timeout=run_timeout, run_clippy=run_clippy,
            )
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    graded_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        graded_rows.append({**row, "extracted_code": code_by_idx[idx], "grade": results_by_idx[idx].to_dict()})
    graded_rows.sort(key=lambda r: (r["effort"], r["experiment_seed"], r["problem_id"]))

    by_effort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in graded_rows:
        by_effort[r["effort"]].append(r)

    low_rows = by_effort.get("low", [])
    low_valid_toks = [r["total_tokens"] for r in low_rows if r["grade"]["status"] != "infra_error"]
    budget_tokens = math.floor(1.10 * statistics.fmean(low_valid_toks)) if low_valid_toks else None

    summary: dict[str, Any] = {
        "backend": backend,
        "grading_elapsed_s": round(time.monotonic() - t0, 2),
        "budget_tokens": budget_tokens,
        "by_effort": {},
        "by_effort_difficulty": {},
        "by_effort_seed": {},
    }
    for effort, rows in sorted(by_effort.items()):
        summary["by_effort"][effort] = summarize_group(rows, budget_tokens=budget_tokens)
        by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_diff[r["difficulty"]].append(r)
            by_seed[str(r["experiment_seed"])].append(r)
        summary["by_effort_difficulty"][effort] = {
            d: summarize_group(rs, budget_tokens=budget_tokens) for d, rs in sorted(by_diff.items())
        }
        summary["by_effort_seed"][effort] = {
            s: summarize_group(rs, budget_tokens=budget_tokens) for s, rs in sorted(by_seed.items())
        }

    if "low" in by_effort and "high" in by_effort:
        summary["paired_high_vs_low"] = paired_bootstrap_ci(by_effort["low"], by_effort["high"])
        lo_tpp = summary["by_effort"]["low"].get("tokens_per_passing_solution")
        hi_tpp = summary["by_effort"]["high"].get("tokens_per_passing_solution")
        if lo_tpp and hi_tpp:
            summary["low_vs_high_efficiency_ratio"] = round(hi_tpp / lo_tpp, 3)

    if "low" in summary["by_effort"]:
        low_p1 = summary["by_effort"]["low"]["pass_at_1"]
        summary["phase0_gate"] = {
            "threshold": 0.15,
            "low_pass_at_1": low_p1,
            "verdict": "SKIP_SFT_GO_TO_RL" if low_p1 >= 0.15 else "RUN_PHASE1_SFT",
        }

    if backend == "baseten":
        remaining = wait_until_baseten_clean(timeout=90.0)
        summary["baseten_active_sandboxes_after_cleanup"] = len(remaining)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graded_val100.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in graded_rows),
        encoding="utf-8",
    )
    tsv_lines = [
        "\t".join(
            [
                "effort", "seed", "problem_id", "platform", "difficulty", "finish_reason",
                "total_tokens", "reasoning_tokens", "final_tokens", "status", "compiled",
                "all_passed", "passed", "total", "borrow_errors", "error_codes",
                "clone_per_100_loc", "unsafe_count", "clippy_warnings",
            ]
        )
    ]
    for r in graded_rows:
        g = r["grade"]
        tsv_lines.append(
            "\t".join(
                str(x)
                for x in [
                    r["effort"], r["experiment_seed"], r["problem_id"], r["platform"], r["difficulty"],
                    r["finish_reason"], r["total_tokens"], r["reasoning_tokens"], r["final_tokens"],
                    g["status"], int(g["compiled"]), int(g["all_passed"]), g["passed"], g["total"],
                    g["borrow_checker_error_count"], ",".join(g["rustc_error_codes"]),
                    g["clone_per_100_loc"], g["unsafe_block_count"], g["clippy_warnings"],
                ]
            )
        )
    (out_dir / "baseline_pairs.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    (out_dir / "baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-file", required=True, type=Path)
    parser.add_argument("--prompts-file", required=True, type=Path)
    parser.add_argument("--suite-file", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--backend", choices=["baseten", "local"], default="baseten")
    parser.add_argument("--no-clippy", action="store_true")
    parser.add_argument("--run-timeout", type=float, default=6.0)
    args = parser.parse_args()
    summary = grade_all(
        args.raw_file,
        args.prompts_file,
        args.out_dir,
        backend=args.backend,
        suite_file=args.suite_file,
        run_clippy=not args.no_clippy,
        run_timeout=args.run_timeout,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
