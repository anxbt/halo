"""Fast 16-vCPU Modal CPU grader for Scala 3.4.2 + OpenJDK 23 (zero GPU cost, ~$0.30/hr).

Uses the exact same ``scalac 3.4.2`` + ``OpenJDK 23`` + token-comparison + diagnostic-parsing
contract as ``scala_sandbox.py``, without Baseten's 20 GiB image quota or sandbox boot delays.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

SCALA_VERSION = "3.4.2"
SCALA_TARBALL_URL = f"https://github.com/scala/scala3/releases/download/{SCALA_VERSION}/scala3-{SCALA_VERSION}.tar.gz"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ECODE_RE = re.compile(r"-- \[(E\d{3})\]")

CPU_CORES = 16
WORKERS = 12  # < CPU_CORES: JVM GC/JIT threads need headroom, or slow-but-correct runs turn into false TLEs
MAX_CONTAINERS = 6
CHUNK = 48  # attempts per remote call; .map spreads chunks over MAX_CONTAINERS
MEM_MIB = 16384
HOURLY_USD = 3600 * (CPU_CORES * 0.0000131 + (MEM_MIB / 1024) * 0.00000222)

grader_image = (
    modal.Image.from_registry("eclipse-temurin:23-jdk", add_python="3.12")
    .run_commands(
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null",
        f"mkdir -p /opt/scala3 && curl -fsSL --retry 3 '{SCALA_TARBALL_URL}' | tar -xz -C /opt/scala3 --strip-components=1",
        "/opt/scala3/bin/scalac -version",
    )
)
app = modal.App("token-diet-scala-grader")


def _compare_tokens(expected: str, actual: str, tol: float) -> bool:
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


def _resolve_entry_class(wdir: str, preferred: str) -> str:
    classes = sorted(p[:-6] for p in os.listdir(wdir) if p.endswith(".class") and "$" not in p)
    if preferred in classes:
        return preferred
    for cls in classes:
        jp = subprocess.run(["javap", "-cp", wdir, cls], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if "public static void main(java.lang.String[])" in jp.stdout:
            return cls
    return preferred


@app.function(
    image=grader_image,
    cpu=CPU_CORES,
    memory=MEM_MIB,
    timeout=3600,
    retries=0,
    max_containers=MAX_CONTAINERS,
    scaledown_window=120,
)
def grade_scala_remote(
    subs: list[dict[str, Any]], tests_by_pid: dict[str, list[dict[str, str]]], workers: int = WORKERS
) -> list[dict[str, Any]]:
    started = time.monotonic()
    scala_home = "/opt/scala3"
    scalac = f"{scala_home}/bin/scalac"
    scala_jars = ":".join(sorted(glob.glob(f"{scala_home}/lib/*.jar")))
    root_tmp = tempfile.mkdtemp(prefix="td_scala_modal_")

    def _grade_one(sub: dict[str, Any]) -> dict[str, Any]:
        aid = sub["attempt_id"]
        pid = sub["problem_id"]
        tests = tests_by_pid.get(pid, [])
        wdir = tempfile.mkdtemp(dir=root_tmp, prefix="s_")
        src = os.path.join(wdir, "main.scala")
        try:
            with open(src, "w", encoding="utf-8") as f:
                f.write(sub["code"])
            t0 = time.monotonic()
            try:
                comp = subprocess.run(
                    [scalac, "-d", wdir, src],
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
            entry = _resolve_entry_class(wdir, sub["entrypoint"])
            tol = float(sub["tolerance"])
            cp = f"{wdir}:{scala_jars}"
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
                if _compare_tokens(exp, actual, tol):
                    passed += 1
                else:
                    fail_status = "wrong_answer"
                    fail_excerpt = f"test {idx}: expected={exp.strip()[:70]!r} got={actual.strip()[:70]!r}"
                    break
            run_ms = round((time.monotonic() - t_run) * 1000.0, 2)
            all_passed = passed == len(tests) and len(tests) > 0
            status = "pass" if all_passed else (fail_status or "wrong_answer")
            return {
                "attempt_id": aid, "compiled": True, "passed": passed, "total": len(tests),
                "all_passed": all_passed, "status": status, "entrypoint": entry,
                "compile_ms": compile_ms, "run_ms": run_ms, "compile_stderr": "", "error_excerpt": fail_excerpt,
            }
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    try:
        out: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for idx, res in enumerate(ex.map(_grade_one, subs), 1):
                out.append(res)
                if idx % 100 == 0 or idx == len(subs):
                    el = time.monotonic() - started
                    print(f"[modal-grade] {idx}/{len(subs)} elapsed_s={el:.1f} est_usd={el * HOURLY_USD / 3600:.4f}", flush=True)
        return out
    finally:
        shutil.rmtree(root_tmp, ignore_errors=True)


@app.function(
    image=grader_image,
    cpu=CPU_CORES,
    memory=MEM_MIB,
    timeout=1800,
    retries=0,
    max_containers=MAX_CONTAINERS,
    scaledown_window=120,
)
def grade_refs_remote(refs: list[dict[str, Any]], tests_by_pid: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    """Verify Python 3 or Java reference solutions against compacted stdin/stdout tests."""
    root_tmp = tempfile.mkdtemp(prefix="td_ref_modal_")

    def _grade_ref(ref: dict[str, Any]) -> dict[str, Any]:
        pid = ref["problem_id"]
        lang = ref["lang"].lower()
        code = ref["code"]
        tol = float(ref.get("tolerance", 1e-5))
        tests = tests_by_pid.get(pid, [])
        wdir = tempfile.mkdtemp(dir=root_tmp, prefix="r_")
        try:
            if lang == "java":
                m = re.search(r"public\s+class\s+(\w+)", code)
                cls = m.group(1) if m else "Main"
                src = os.path.join(wdir, f"{cls}.java")
                Path(src).write_text(code, encoding="utf-8")
                comp = subprocess.run(["javac", "-d", wdir, src], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
                if comp.returncode != 0:
                    return {**ref, "verified_pass": False, "passed": 0, "total": len(tests), "status": "compile_error", "error": comp.stderr[:400]}
                run_cmd = ["java", "-Xmx512m", "-Xss64m", "-cp", wdir, cls]
            else:
                src = os.path.join(wdir, "main.py")
                Path(src).write_text(code, encoding="utf-8")
                chk = subprocess.run(["python3", "-m", "py_compile", src], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
                if chk.returncode != 0:
                    return {**ref, "verified_pass": False, "passed": 0, "total": len(tests), "status": "compile_error", "error": chk.stderr[:400]}
                run_cmd = ["python3", src]

            passed = 0
            fail_st, fail_msg = None, ""
            for idx, tc in enumerate(tests):
                inp = tc["input"]
                if inp and not inp.endswith("\n"):
                    inp += "\n"
                exp = tc["output"]
                try:
                    res = subprocess.run(
                        run_cmd, cwd=wdir, input=inp.encode("utf-8", errors="replace"),
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
                    )
                except subprocess.TimeoutExpired:
                    fail_st, fail_msg = "tle", f"test {idx}: TLE"
                    break
                if res.returncode != 0:
                    fail_st, fail_msg = "runtime_error", f"test {idx}: {res.stderr.decode('utf-8', errors='replace')[:250]}"
                    break
                actual = res.stdout.decode("utf-8", errors="replace")
                if _compare_tokens(exp, actual, tol):
                    passed += 1
                else:
                    fail_st, fail_msg = "wrong_answer", f"test {idx}: exp={exp.strip()[:60]!r} got={actual.strip()[:60]!r}"
                    break
            ok = passed == len(tests) and len(tests) > 0
            return {**ref, "verified_pass": ok, "passed": passed, "total": len(tests), "status": "pass" if ok else (fail_st or "wrong_answer"), "error": fail_msg}
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            return list(ex.map(_grade_ref, refs))
    finally:
        shutil.rmtree(root_tmp, ignore_errors=True)


def _sandbox_helpers():
    sandbox_dir = str(Path(__file__).resolve().parents[1] / "token_diet_scala")
    if sandbox_dir not in sys.path:
        sys.path.insert(0, sandbox_dir)
    import scala_sandbox

    return scala_sandbox


def prepare_gens(
    gens: list[dict[str, Any]], pool: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Extract code from generations (mutates them). Returns (to_grade subs, pre_results for code-less rows)."""
    sb = _sandbox_helpers()
    to_grade: list[dict[str, Any]] = []
    pre_results: dict[str, dict[str, Any]] = {}
    for g in gens:
        aid = g["attempt_id"]
        pid = g["problem_id"]
        code = sb.extract_scala_source(g.get("harmony_final", ""))
        g["extracted_scala_code"] = code
        g["entrypoint"] = sb.extract_scala_entrypoint(code) if code else ""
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
            to_grade.append({
                "attempt_id": aid,
                "problem_id": pid,
                "code": code,
                "entrypoint": g["entrypoint"],
                "tolerance": sb.detect_float_tolerance(pool[pid]["user_prompt"]),
            })
    return to_grade, pre_results


def merge_graded(g: dict[str, Any], raw: dict[str, Any] | None, pre: dict[str, Any] | None) -> dict[str, Any]:
    """Graded row = generation + grade fields (same schema as daytona_grade_scala.py)."""
    if pre is not None:
        return {**g, **pre}
    assert raw is not None
    sb = _sandbox_helpers()
    clean_stderr = _ANSI_RE.sub("", raw.get("compile_stderr", "")).strip()
    diag = sb.parse_scalac_diagnostics(clean_stderr)
    ecodes = sorted(set(_ECODE_RE.findall(clean_stderr)))
    return {**g, **{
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
    }}


@app.local_entrypoint()
def main(
    generations_jsonl: str = "",
    pool_jsonl: str = "",
    tests_jsonl: str = "",
    out_jsonl: str = "",
    mode: str = "scala",
    refs_jsonl: str = "",
) -> None:
    detect_float_tolerance = _sandbox_helpers().detect_float_tolerance

    pool = {r["problem_id"]: r for r in (json.loads(l) for l in Path(pool_jsonl).read_text(encoding="utf-8").splitlines() if l.strip())}
    tests_all = {r["problem_id"]: r["tests"] for r in (json.loads(l) for l in Path(tests_jsonl).read_text(encoding="utf-8").splitlines() if l.strip())}

    if mode == "refs":
        refs = [json.loads(l) for l in Path(refs_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        to_verify = []
        pre = []
        pids = set()
        for r in refs:
            if not r.get("code"):
                pre.append({**r, "verified_pass": False, "passed": 0, "total": pool[r["problem_id"]]["num_graded_tests"], "status": "no_code", "error": "empty code"})
            else:
                pids.add(r["problem_id"])
                to_verify.append({**r, "tolerance": detect_float_tolerance(pool[r["problem_id"]]["user_prompt"])})
        verified = list(grade_refs_remote.remote(to_verify, {p: tests_all[p] for p in pids})) if to_verify else []
        all_out = pre + verified
        out_p = Path(out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("".join(json.dumps(x) + "\n" for x in all_out), encoding="utf-8")
        for x in sorted(all_out, key=lambda r: r["problem_id"]):
            print(
                f"[ref-verify] {x['problem_id']:15s} status={x.get('status'):14s} "
                f"passed={x.get('passed', 0)}/{x.get('total', 0)} err={str(x.get('error', ''))[:80]}",
                flush=True,
            )
        passed = sum(1 for x in all_out if x.get("verified_pass"))
        print(json.dumps({"total_refs": len(all_out), "verified_pass": passed}, indent=2), flush=True)
        return

    gens = [json.loads(l) for l in Path(generations_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    to_grade, pre_results = prepare_gens(gens, pool)

    graded_map: dict[str, dict[str, Any]] = {}
    if to_grade:
        chunks = [to_grade[i:i + CHUNK] for i in range(0, len(to_grade), CHUNK)]
        tests_per_chunk = [{s["problem_id"]: tests_all[s["problem_id"]] for s in c} for c in chunks]
        print(f"[grade] Grading {len(to_grade)} candidates in {len(chunks)} chunks on <= {MAX_CONTAINERS} x {CPU_CORES}-vCPU Modal CPU...", flush=True)
        for out in grade_scala_remote.map(chunks, tests_per_chunk):
            for res in out:
                graded_map[res["attempt_id"]] = res

    status_counts: dict[str, int] = {}
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for g in gens:
            merged = merge_graded(g, graded_map.get(g["attempt_id"]), pre_results.get(g["attempt_id"]))
            status_counts[merged["status"]] = status_counts.get(merged["status"], 0) + 1
            fh.write(json.dumps(merged) + "\n")

    print(json.dumps({"total_graded": len(gens), "status_counts": status_counts}, indent=2), flush=True)
