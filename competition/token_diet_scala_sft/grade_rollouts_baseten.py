"""Parallel Baseten Scala 3.4.2 + OpenJDK 23 grader for generated training rollouts.

Reads ``generations.jsonl``, ``problems_pool.jsonl``, and ``tests_compacted.jsonl``, shards
problems across up to ``--workers`` (<=8) 2-vCPU/4-GB Baseten microVMs, compiles with
``scalac 3.4.2``, runs every compacted ``stdin``/``stdout`` test, cleans ANSI codes from
compiler diagnostics, and guarantees sandbox teardown via ``atexit`` + ``wait_until_baseten_clean``.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import concurrent.futures
import io
import json
import re
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SCALA_EVAL_DIR = REPO_ROOT / "competition/token_diet_scala"
sys.path.insert(0, str(SCALA_EVAL_DIR))

from scala_sandbox import (  # noqa: E402
    SCALA_TARBALL_URL,
    SCALA_VERSION,
    detect_float_tolerance,
    extract_scala_entrypoint,
    extract_scala_source,
    parse_scalac_diagnostics,
    wait_until_baseten_clean,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ECODE_RE = re.compile(r"-- \[(E\d{3})\]")

_IN_SANDBOX_GRADER = r'''
import concurrent.futures, glob, json, os, shutil, subprocess, sys, tempfile, time

SCALA_HOME = "/opt/scala3"
SCALAC = f"{SCALA_HOME}/bin/scalac"
SCALA_JARS = ":".join(sorted(glob.glob(f"{SCALA_HOME}/lib/*.jar")))

def compare_tokens(expected, actual, tol):
    et, at = expected.split(), actual.split()
    if len(et) != len(at):
        return False
    for e, a in zip(et, at):
        if e == a:
            continue
        if e.lower() in ("true", "false") and e.lower() == a.lower():
            continue
        if any(c in e for c in ".eE") or any(c in a for c in ".eE"):
            try:
                ev, av = float(e), float(a)
                if abs(ev - av) <= max(tol, tol * abs(ev)):
                    continue
            except ValueError:
                pass
        return False
    return True

def resolve_entry_class(wdir, preferred):
    classes = sorted(p[:-6] for p in os.listdir(wdir) if p.endswith(".class") and "$" not in p)
    if preferred in classes:
        return preferred
    for cls in classes:
        jp = subprocess.run(["javap", "-cp", wdir, cls], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if "public static void main(java.lang.String[])" in jp.stdout:
            return cls
    return preferred

with open("/tmp/grade_bundle/tests.jsonl", encoding="utf-8") as ft:
    tests_map = {row["problem_id"]: row["tests"] for row in (json.loads(l) for l in ft if l.strip())}

with open("/tmp/grade_bundle/subs.jsonl", encoding="utf-8") as fs:
    subs = [json.loads(l) for l in fs if l.strip()]

root_tmp = tempfile.mkdtemp(prefix="td_sft_grade_")
try:
    def _grade_one(sub):
        aid = sub["attempt_id"]
        pid = sub["problem_id"]
        tests = tests_map.get(pid, [])
        wdir = tempfile.mkdtemp(dir=root_tmp, prefix="s_")
        src = os.path.join(wdir, "main.scala")
        with open(src, "w", encoding="utf-8") as f:
            f.write(sub["code"])
        t0 = time.monotonic()
        try:
            comp = subprocess.run(
                [SCALAC, "-d", wdir, src],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )
        except subprocess.TimeoutExpired:
            return {
                "attempt_id": aid, "compiled": False, "passed": 0, "total": len(tests),
                "all_passed": False, "status": "compile_error", "entrypoint": sub["entrypoint"],
                "compile_ms": 60000.0, "run_ms": 0.0, "compile_stderr": "scalac timeout (60s)", "error_excerpt": "scalac timeout",
            }
        compile_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if comp.returncode != 0:
            err = (comp.stderr or comp.stdout or "").strip()
            return {
                "attempt_id": aid, "compiled": False, "passed": 0, "total": len(tests),
                "all_passed": False, "status": "compile_error", "entrypoint": sub["entrypoint"],
                "compile_ms": compile_ms, "run_ms": 0.0, "compile_stderr": err[:2500], "error_excerpt": err[:400],
            }
        entry = resolve_entry_class(wdir, sub["entrypoint"])
        tol = float(sub["tolerance"])
        cp = f"{wdir}:{SCALA_JARS}"
        passed = 0
        fail_status = None
        fail_excerpt = ""
        t_run = time.monotonic()
        for idx, tc in enumerate(tests):
            inp = tc["input"]
            if inp and not inp.endswith("\n"):
                inp += "\n"
            exp = tc["output"]
            max_out = max(1_000_000, 4 * len(exp))
            try:
                res = subprocess.run(
                    ["java", "-Xmx512m", "-Xss64m", "-cp", cp, entry],
                    cwd=wdir, input=inp.encode("utf-8", errors="replace"),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
                )
            except subprocess.TimeoutExpired:
                fail_status, fail_excerpt = "tle", f"test {idx}: TLE (15s)"
                break
            if res.returncode != 0:
                fail_status = "runtime_error"
                fail_excerpt = f"test {idx}: exit={res.returncode} {res.stderr.decode('utf-8', errors='replace')[:250]}"
                break
            if len(res.stdout) > max_out:
                fail_status, fail_excerpt = "output_limit_exceeded", f"test {idx}: stdout limit"
                break
            actual = res.stdout.decode("utf-8", errors="replace")
            if compare_tokens(exp, actual, tol):
                passed += 1
            else:
                fail_status = "wrong_answer"
                fail_excerpt = f"test {idx}: expected={exp.strip()[:70]!r} got={actual.strip()[:70]!r}"
                break
        run_ms = round((time.monotonic() - t_run) * 1000.0, 2)
        all_passed = passed == len(tests) and len(tests) > 0
        status = "pass" if all_passed else (fail_status or "wrong_answer")
        shutil.rmtree(wdir, ignore_errors=True)
        return {
            "attempt_id": aid, "compiled": True, "passed": passed, "total": len(tests),
            "all_passed": all_passed, "status": status, "entrypoint": entry,
            "compile_ms": compile_ms, "run_ms": run_ms, "compile_stderr": "", "error_excerpt": fail_excerpt,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(_grade_one, subs):
            print(json.dumps(res), flush=True)
finally:
    shutil.rmtree(root_tmp, ignore_errors=True)
'''


def _grade_shard_on_baseten(subs_shard: list[dict[str, Any]], tests_by_pid: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    name = f"td-sft-{uuid.uuid4().hex[:6]}"
    created = False

    def _cleanup() -> None:
        if created:
            subprocess.run(
                ["baseten", "sandbox", "delete", "--name", name, "--yes"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )
            subprocess.run(
                ["baseten", "sandbox", "image", "delete", "--name", name, "--yes"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )

    atexit.register(_cleanup)
    try:
        cr = subprocess.run(
            [
                "baseten", "sandbox", "create",
                "--name", name,
                "--image", "docker.io/library/eclipse-temurin:23-jdk",
                "--cpu", "2", "--memory", "4096",
                "--filesystem-max-memory-usage", "80%",
                "--idle-ttl", "15m", "--max-age", "45m", "-o", "json",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180,
        )
        if cr.returncode != 0:
            raise RuntimeError(f"Sandbox create failed ({name}): {cr.stderr.strip()}")
        created = True

        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline:
            p = subprocess.run(
                ["baseten", "sandbox", "exec", "--name", name, "--timeout", "30s", "--", "true"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45,
            )
            if p.returncode == 0:
                break
            time.sleep(2.5)
        else:
            raise RuntimeError(f"Sandbox {name} never became ready")

        # Install Scala 3.4.2
        setup_sh = (
            "set -euo pipefail; "
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates python3 >/dev/null; "
            f"mkdir -p /opt/scala3 && curl -fsSL --retry 3 '{SCALA_TARBALL_URL}' | tar -xz -C /opt/scala3 --strip-components=1; "
            "/opt/scala3/bin/scalac -version >/dev/null"
        )
        su = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--timeout", "10m", "--", setup_sh],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600,
        )
        if su.returncode != 0:
            raise RuntimeError(f"Scala install failed ({name}): {su.stderr[-1000:]}")

        # Upload shard bundle (subs.jsonl + needed tests.jsonl + grader.py)
        needed_pids = sorted({s["problem_id"] for s in subs_shard})
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for fname, payload in (
                ("subs.jsonl", "\n".join(json.dumps(s) for s in subs_shard) + "\n"),
                ("tests.jsonl", "\n".join(json.dumps(tests_by_pid[p]) for p in needed_pids) + "\n"),
                ("grader.py", _IN_SANDBOX_GRADER),
            ):
                b = payload.encode("utf-8")
                ti = tarfile.TarInfo(name=fname)
                ti.size = len(b)
                tar.addfile(ti, io.BytesIO(b))
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        up = subprocess.run(
            [
                "baseten", "sandbox", "exec", "--name", name, "--stdin", "--timeout", "180s", "--",
                "mkdir -p /tmp/grade_bundle && base64 -d | tar -xz -C /tmp/grade_bundle",
            ],
            input=b64, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=200,
        )
        if up.returncode != 0:
            raise RuntimeError(f"Bundle upload failed ({name}): {up.stderr}")

        run = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--timeout", "35m", "--", "python3 /tmp/grade_bundle/grader.py"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2200,
        )
        if run.returncode != 0:
            raise RuntimeError(f"Grader failed ({name}): {run.stderr[-1500:]}")

        out: dict[str, dict[str, Any]] = {}
        for line in run.stdout.splitlines():
            if line.strip().startswith("{"):
                obj = json.loads(line)
                out[obj["attempt_id"]] = obj
        return out
    finally:
        _cleanup()
        atexit.unregister(_cleanup)


def grade_generations(
    generations_path: Path,
    pool_path: Path,
    tests_path: Path,
    out_path: Path,
    workers: int = 4,
) -> dict[str, Any]:
    gens = [json.loads(l) for l in generations_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = {r["problem_id"]: r for r in (json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    tests_by_pid = {r["problem_id"]: r for r in (json.loads(l) for l in tests_path.read_text(encoding="utf-8").splitlines() if l.strip())}

    to_grade: list[dict[str, Any]] = []
    pre_results: dict[str, dict[str, Any]] = {}

    for g in gens:
        aid = g["attempt_id"]
        pid = g["problem_id"]
        code = extract_scala_source(g.get("harmony_final", ""))
        g["extracted_scala_code"] = code
        g["entrypoint"] = extract_scala_entrypoint(code) if code else ""
        g["loc"] = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("//")) if code else 0

        if not code:
            status = "truncated" if g.get("finish_reason") == "length" else "no_code"
            pre_results[aid] = {
                "compiled": False, "passed": 0, "total": pool[pid]["num_graded_tests"],
                "all_passed": False, "status": status, "compile_ms": 0.0, "run_ms": 0.0,
                "scalac_error_codes": [], "error_categories": [], "scalac_stderr_clean": "",
                "error_excerpt": status,
            }
        else:
            stmt = pool[pid]["user_prompt"]
            to_grade.append({
                "attempt_id": aid,
                "problem_id": pid,
                "code": code,
                "entrypoint": g["entrypoint"],
                "tolerance": detect_float_tolerance(stmt),
            })

    graded_map: dict[str, dict[str, Any]] = {}
    if to_grade:
        n_workers = max(1, min(workers, len(to_grade), 8))
        # Group by problem_id across shards so test suites aren't duplicated needlessly
        by_pid: dict[str, list[dict[str, Any]]] = {}
        for s in to_grade:
            by_pid.setdefault(s["problem_id"], []).append(s)
        shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, pid in enumerate(sorted(by_pid)):
            shards[i % n_workers].extend(by_pid[pid])
        shards = [sh for sh in shards if sh]

        print(f"[grade] Grading {len(to_grade)} compiled candidates across {len(shards)} Baseten sandboxes...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as ex:
            futs = [ex.submit(_grade_shard_on_baseten, sh, tests_by_pid) for sh in shards]
            for fut in futs:
                graded_map.update(fut.result())

        rem = wait_until_baseten_clean(timeout=90.0)
        if rem:
            print(f"[grade] Warning: {len(rem)} Baseten sandboxes still terminating", flush=True)

    status_counts: dict[str, int] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for g in gens:
            aid = g["attempt_id"]
            if aid in pre_results:
                res = pre_results[aid]
            else:
                raw = graded_map[aid]
                clean_stderr = _ANSI_RE.sub("", raw.get("compile_stderr", "")).strip()
                diag = parse_scalac_diagnostics(clean_stderr)
                ecodes = sorted(set(_ECODE_RE.findall(clean_stderr)))
                res = {
                    "compiled": bool(raw["compiled"]),
                    "passed": int(raw["passed"]),
                    "total": int(raw["total"]),
                    "all_passed": bool(raw["all_passed"]),
                    "status": raw["status"],
                    "entrypoint": raw.get("entrypoint", g["entrypoint"]),
                    "compile_ms": float(raw["compile_ms"]),
                    "run_ms": float(raw["run_ms"]),
                    "scalac_error_codes": ecodes,
                    "error_categories": diag["error_categories"],
                    "scalac_stderr_clean": clean_stderr,
                    "error_excerpt": _ANSI_RE.sub("", raw.get("error_excerpt", ""))[:400],
                }
            merged = {**g, **res}
            status_counts[merged["status"]] = status_counts.get(merged["status"], 0) + 1
            fh.write(json.dumps(merged) + "\n")

    summary = {"total_graded": len(gens), "status_counts": status_counts}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--generations-jsonl", type=Path, required=True)
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--tests-jsonl", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    grade_generations(args.generations_jsonl, args.pool_jsonl, args.tests_jsonl, args.out_jsonl, workers=args.workers)


if __name__ == "__main__":
    main()
