"""Ephemeral Daytona CPU Sandbox verifier for Scala 3.4.2 + OpenJDK 23 + Python 3.

Replaces ``modal_grade_scala.py`` with $0 Modal CPU spend using ``daytona[v0-sdk]``:
  - Builds/reuses cached 4-vCPU / 8-GiB / 10-GiB Daytona Snapshot ``td-scala-342-jdk23``
    (with automatic fallback to built-in ``daytona-large`` + fast ``/tmp`` JDK 23 / Scala 3.4.2 unpack).
  - Caps JVM concurrency explicitly at ``--workers-per-sandbox 4`` (avoiding Daytona's ``os.cpu_count()``
    host-core leak) with ``-Xmx512m -Xss64m`` per JVM.
  - Uploads one gzipped JSON batch per sandbox shard, checkpoints results incrementally to ``--out-jsonl``,
    and guarantees ``0`` lingering sandboxes via ``try/finally`` + ``--cleanup-only`` + ``ephemeral=True``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

SCALA_VERSION = "3.4.2"
SCALA_TARBALL_URL = f"https://github.com/scala/scala3/releases/download/{SCALA_VERSION}/scala3-{SCALA_VERSION}.tar.gz"
JDK23_TARBALL_URL = (
    "https://github.com/adoptium/temurin23-binaries/releases/download/"
    "jdk-23.0.2%2B7/OpenJDK23U-jdk_x64_linux_hotspot_23.0.2_7.tar.gz"
)
SNAPSHOT_NAME = "td-scala-342-jdk23"
PROJECT_LABEL = "token-diet-scala-grader"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ECODE_RE = re.compile(r"-- \[(E\d{3})\]")

INNER_WORKER_CODE = r'''
from __future__ import annotations
import argparse, concurrent.futures, glob, gzip, json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path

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

def _find_tool(custom_path: str, name: str) -> str:
    if os.path.isfile(custom_path) and os.access(custom_path, os.X_OK):
        return custom_path
    found = shutil.which(name)
    return found or custom_path

def _resolve_entry_class(wdir: str, preferred: str, javap_bin: str) -> str:
    classes = sorted(p[:-6] for p in os.listdir(wdir) if p.endswith(".class") and "$" not in p)
    if preferred in classes:
        return preferred
    for cls in classes:
        jp = subprocess.run([javap_bin, "-cp", wdir, cls], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if "public static void main(java.lang.String[])" in jp.stdout:
            return cls
    return preferred

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--payload", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["scala", "refs"], required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--scala-home", default="/opt/scala3")
    p.add_argument("--java-home", default="")
    args = p.parse_args()

    env = os.environ.copy()
    if args.java_home and os.path.isdir(args.java_home):
        env["JAVA_HOME"] = args.java_home
        env["PATH"] = f"{args.java_home}/bin:" + env.get("PATH", "")

    java_bin = _find_tool(f"{args.java_home}/bin/java" if args.java_home else "/usr/bin/java", "java")
    javac_bin = _find_tool(f"{args.java_home}/bin/javac" if args.java_home else "/usr/bin/javac", "javac")
    javap_bin = _find_tool(f"{args.java_home}/bin/javap" if args.java_home else "/usr/bin/javap", "javap")
    scalac_bin = f"{args.scala_home}/bin/scalac"
    scala_jars = ":".join(sorted(glob.glob(f"{args.scala_home}/lib/*.jar")))

    with gzip.open(args.payload, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    items = payload["items"]
    tests_by_pid = payload["tests_by_pid"]
    root_tmp = tempfile.mkdtemp(prefix="td_daytona_run_")

    def _grade_scala_one(sub: dict) -> dict:
        aid = sub["attempt_id"]
        pid = sub["problem_id"]
        tests = tests_by_pid.get(pid, [])
        wdir = tempfile.mkdtemp(dir=root_tmp, prefix="s_")
        src = os.path.join(wdir, "main.scala")
        try:
            Path(src).write_text(sub["code"], encoding="utf-8")
            t0 = time.monotonic()
            try:
                comp = subprocess.run(
                    [scalac_bin, "-d", wdir, src],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60, env=env,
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
            entry = _resolve_entry_class(wdir, sub["entrypoint"], javap_bin)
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
                        [java_bin, "-Xmx512m", "-Xss64m", "-cp", cp, entry],
                        cwd=wdir, input=inp.encode("utf-8", errors="replace"),
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, env=env,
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

    def _grade_ref_one(ref: dict) -> dict:
        pid = ref["problem_id"]
        lang = ref.get("lang", "python").lower()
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
                comp = subprocess.run([javac_bin, "-d", wdir, src], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60, env=env)
                if comp.returncode != 0:
                    return {**ref, "verified_pass": False, "passed": 0, "total": len(tests), "status": "compile_error", "error": comp.stderr[:400]}
                run_cmd = [java_bin, "-Xmx512m", "-Xss64m", "-cp", wdir, cls]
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
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, env=env,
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

    fn = _grade_scala_one if args.mode == "scala" else _grade_ref_one
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            results = list(ex.map(fn, items))
        with gzip.open(args.out, "wt", encoding="utf-8") as fh:
            json.dump(results, fh)
    finally:
        shutil.rmtree(root_tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
'''


def _load_daytona_client() -> Any:
    from daytona import Daytona, DaytonaConfig

    key = os.environ.get("DAYTONA_API_KEY", "").strip()
    api_url = os.environ.get("DAYTONA_API_URL", "").strip() or None
    if not key:
        env_path = Path(__file__).resolve().parents[3] / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    if k in ("DAYTONA_API_KEY", "daytona"):
                        key = v.strip().strip('"').strip("'")
                    elif k == "DAYTONA_API_URL" and not api_url:
                        api_url = v.strip().strip('"').strip("'") or None
    if not key:
        raise RuntimeError("Missing Daytona API key in DAYTONA_API_KEY or the .env one level above the repo (`daytona=...`)")
    cfg = DaytonaConfig(api_key=key, api_url=api_url) if api_url else DaytonaConfig(api_key=key)
    return Daytona(cfg).v0


def cleanup_grader_sandboxes(client: Any) -> int:
    res = client.list()
    items = list(getattr(res, "items", res) or [])
    deleted = 0
    for sb in items:
        labels = getattr(sb, "labels", None) or {}
        name = getattr(sb, "name", "") or ""
        if labels.get("project") == PROJECT_LABEL or name.startswith("td-scala-"):
            try:
                client.delete(sb)
                deleted += 1
            except Exception as exc:
                print(f"[daytona-cleanup] Warning deleting {getattr(sb, 'id', name)}: {exc}", flush=True)
    return deleted


def _ensure_snapshot_or_fallback(client: Any) -> tuple[str, bool]:
    """Return (snapshot_name, needs_runtime_bootstrap)."""
    from daytona.v0 import CreateSnapshotParams, Image, Resources

    try:
        snap = client.snapshot.get(SNAPSHOT_NAME)
        st = str(getattr(snap, "state", "")).lower()
        if "active" in st:
            return SNAPSHOT_NAME, False
    except Exception:
        pass

    try:
        print(f"[daytona] Building reusable 4-vCPU/8-GiB snapshot '{SNAPSHOT_NAME}' (one-time ~45-60s)...", flush=True)
        img = (
            Image.base("eclipse-temurin:23-jdk")
            .run_commands(
                "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 curl ca-certificates >/dev/null",
                f"mkdir -p /opt/scala3 && curl -fsSL --retry 3 '{SCALA_TARBALL_URL}' | tar -xz -C /opt/scala3 --strip-components=1",
                "/opt/scala3/bin/scalac -version && python3 --version",
            )
            .workdir("/tmp")
        )
        client.snapshot.create(
            CreateSnapshotParams(
                name=SNAPSHOT_NAME,
                image=img,
                resources=Resources(cpu=4, memory=8, disk=10),
            ),
            timeout=300,
        )
        print(f"[daytona] Snapshot '{SNAPSHOT_NAME}' ready!", flush=True)
        return SNAPSHOT_NAME, False
    except Exception as exc:
        print(f"[daytona] Custom snapshot unavailable ({type(exc).__name__}: {str(exc)[:140]}); using built-in 'daytona-large' + /tmp bootstrap.", flush=True)
        return "daytona-large", True


def _bootstrap_runtime_if_needed(sb: Any, needs_bootstrap: bool) -> tuple[str, str]:
    """Ensure OpenJDK 23 and Scala 3.4.2 exist in the sandbox; return (scala_home, java_home)."""
    if not needs_bootstrap:
        chk = sb.process.exec("bash -c 'test -x /opt/scala3/bin/scalac && java -version'", timeout=30)
        if chk.exit_code == 0:
            return "/opt/scala3", ""
    boot_cmd = (
        "bash -c 'set -euo pipefail; mkdir -p /tmp/td_rt; "
        f"if [ ! -x /tmp/td_rt/scala3/bin/scalac ]; then mkdir -p /tmp/td_rt/scala3 && curl -fsSL --retry 3 \"{SCALA_TARBALL_URL}\" | tar -xz -C /tmp/td_rt/scala3 --strip-components=1; fi; "
        f"if ! command -v javac >/dev/null 2>&1; then mkdir -p /tmp/td_rt/jdk23 && curl -fsSL --retry 3 \"{JDK23_TARBALL_URL}\" | tar -xz -C /tmp/td_rt/jdk23 --strip-components=1; fi'"
    )
    res = sb.process.exec(boot_cmd, timeout=180)
    if res.exit_code != 0:
        raise RuntimeError(f"Runtime bootstrap failed (exit={res.exit_code}): {res.result[:300]}")
    chk_jdk = sb.process.exec("bash -c 'test -x /tmp/td_rt/jdk23/bin/java && echo YES || echo NO'", timeout=15)
    java_home = "/tmp/td_rt/jdk23" if "YES" in (chk_jdk.result or "") else ""
    return "/tmp/td_rt/scala3", java_home


def _run_shard_on_daytona(
    client: Any,
    snapshot_name: str,
    needs_bootstrap: bool,
    shard_items: list[dict[str, Any]],
    tests_sub: dict[str, list[dict[str, str]]],
    mode: str,
    workers_per_sandbox: int,
) -> list[dict[str, Any]]:
    from daytona.v0 import CreateSandboxFromSnapshotParams

    if not shard_items:
        return []

    last_err: Exception | None = None
    for attempt in range(3):
        sb = None
        local_tmp = tempfile.mkdtemp(prefix="td_daytona_local_")
        try:
            sb_name = f"td-scala-{uuid.uuid4().hex[:8]}"
            sb = client.create(
                CreateSandboxFromSnapshotParams(
                    name=sb_name,
                    snapshot=snapshot_name,
                    labels={"project": PROJECT_LABEL},
                    ephemeral=True,
                    auto_stop_interval=15,
                    auto_delete_interval=15,
                ),
                timeout=120,
            )
            scala_home, java_home = _bootstrap_runtime_if_needed(sb, needs_bootstrap)
            sb.process.exec("bash -c 'mkdir -p /tmp/td_work'", timeout=20)

            worker_local = os.path.join(local_tmp, "inner_worker.py")
            payload_local = os.path.join(local_tmp, "payload.json.gz")
            Path(worker_local).write_text(INNER_WORKER_CODE, encoding="utf-8")

            shard_pids = {it["problem_id"] for it in shard_items}
            shard_payload = {
                "items": shard_items,
                "tests_by_pid": {p: tests_sub[p] for p in shard_pids if p in tests_sub},
            }
            with gzip.open(payload_local, "wt", encoding="utf-8") as fh:
                json.dump(shard_payload, fh)

            sb.fs.upload_file(worker_local, "/tmp/td_work/inner_worker.py")
            sb.fs.upload_file(payload_local, "/tmp/td_work/payload.json.gz")

            java_arg = f"--java-home '{java_home}'" if java_home else ""
            cmd = (
                "bash -c 'python3 /tmp/td_work/inner_worker.py "
                "--payload /tmp/td_work/payload.json.gz "
                "--out /tmp/td_work/results.json.gz "
                f"--mode {mode} --workers {workers_per_sandbox} "
                f"--scala-home {scala_home} {java_arg}'"
            )
            exec_res = sb.process.exec(cmd, timeout=1800)
            if exec_res.exit_code != 0:
                raise RuntimeError(f"inner_worker exit={exec_res.exit_code}: {(exec_res.result or '')[:400]}")

            raw_bytes = sb.fs.download_file("/tmp/td_work/results.json.gz")
            if isinstance(raw_bytes, (bytes, bytearray)):
                return json.loads(gzip.decompress(bytes(raw_bytes)).decode("utf-8"))
            with gzip.open(str(raw_bytes), "rt", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            last_err = exc
            print(f"[daytona] Shard attempt {attempt + 1}/3 failed: {type(exc).__name__}: {str(exc)[:180]}", flush=True)
            time.sleep(5 * (attempt + 1))
        finally:
            try:
                import shutil
                shutil.rmtree(local_tmp, ignore_errors=True)
            except Exception:
                pass
            if sb is not None:
                try:
                    client.delete(sb)
                except Exception:
                    pass
    raise RuntimeError(f"Daytona shard failed after 3 attempts: {last_err}")


def grade_batches_daytona(
    client: Any,
    items: list[dict[str, Any]],
    tests_all: dict[str, list[dict[str, str]]],
    mode: str,
    sandboxes: int = 4,
    workers_per_sandbox: int = 4,
    chunk_size: int = 240,
) -> list[dict[str, Any]]:
    if not items:
        return []
    snapshot_name, needs_bootstrap = _ensure_snapshot_or_fallback(client)
    all_results: list[dict[str, Any]] = []
    started = time.monotonic()

    for c_start in range(0, len(items), chunk_size):
        chunk = items[c_start : c_start + chunk_size]
        n_sb = min(max(1, sandboxes), len(chunk))
        shards = [chunk[i::n_sb] for i in range(n_sb) if chunk[i::n_sb]]
        needed_pids = {it["problem_id"] for it in chunk}
        tests_sub = {p: tests_all.get(p, []) for p in needed_pids}

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as ex:
            futs = [
                ex.submit(
                    _run_shard_on_daytona,
                    client,
                    snapshot_name,
                    needs_bootstrap,
                    sh,
                    tests_sub,
                    mode,
                    workers_per_sandbox,
                )
                for sh in shards
            ]
            for fut in futs:
                all_results.extend(fut.result())

        el = time.monotonic() - started
        print(f"[daytona-grade:{mode}] {len(all_results)}/{len(items)} completed (elapsed_s={el:.1f})", flush=True)

    return all_results


def run_smoke_test(pool_jsonl: Path, tests_jsonl: Path) -> None:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "competition/token_diet_scala"))
    from scala_sandbox import detect_float_tolerance

    dry_dir = pool_jsonl.parent / "runs/dryrun50-20261208-192443"
    graded_init = [json.loads(l) for l in (dry_dir / "graded_initial.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = {r["problem_id"]: r for r in (json.loads(l) for l in pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}
    tests_all = {r["problem_id"]: r["tests"] for r in (json.loads(l) for l in tests_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}

    want_statuses = ["pass", "compile_error", "tle", "wrong_answer"]
    picked_scala = []
    for st in want_statuses:
        match = next(r for r in graded_init if r["status"] == st and r.get("extracted_scala_code"))
        picked_scala.append(match)

    subs = [
        {
            "attempt_id": r["attempt_id"],
            "problem_id": r["problem_id"],
            "code": r["extracted_scala_code"],
            "entrypoint": r["entrypoint"],
            "tolerance": detect_float_tolerance(pool[r["problem_id"]]["user_prompt"]),
        }
        for r in picked_scala
    ]

    client = _load_daytona_client()
    try:
        got = {
            x["attempt_id"]: x
            for x in grade_batches_daytona(client, subs, tests_all, mode="scala", sandboxes=2, workers_per_sandbox=2)
        }
        for orig in picked_scala:
            aid = orig["attempt_id"]
            g = got[aid]
            print(f"[smoke:scala] {aid:32s} expected={orig['status']:14s} got={g['status']:14s} passed={g['passed']}/{g['total']}", flush=True)
            assert g["status"] == orig["status"], f"Mismatch on {aid}: expected {orig['status']}, got {g['status']}"

        glm_ver = [json.loads(l) for l in (dry_dir / "teacher_rem3_glm_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ref_in = [{**glm_ver[0], "tolerance": 1e-5}]
        got_ref = grade_batches_daytona(client, ref_in, tests_all, mode="refs", sandboxes=1, workers_per_sandbox=1)[0]
        print(f"[smoke:python] {got_ref['problem_id']} verified_pass={got_ref['verified_pass']} passed={got_ref['passed']}/{got_ref['total']}", flush=True)
        assert got_ref["verified_pass"] is True
    finally:
        cleanup_grader_sandboxes(client)

    rem = [
        sb for sb in (getattr(client.list(), "items", client.list()) or [])
        if (getattr(sb, "labels", None) or {}).get("project") == PROJECT_LABEL
    ]
    print(f"[smoke:done] Active grader sandboxes after teardown: {len(rem)}", flush=True)
    assert len(rem) == 0, f"Expected 0 active sandboxes, found {len(rem)}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--generations-jsonl", type=Path, default=None)
    p.add_argument("--pool-jsonl", type=Path, default=None)
    p.add_argument("--tests-jsonl", type=Path, default=None)
    p.add_argument("--out-jsonl", type=Path, default=None)
    p.add_argument("--mode", choices=["scala", "refs"], default="scala")
    p.add_argument("--refs-jsonl", type=Path, default=None)
    p.add_argument("--sandboxes", type=int, default=4)
    p.add_argument("--workers-per-sandbox", type=int, default=4)
    p.add_argument("--cleanup-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    client = _load_daytona_client()
    if args.cleanup_only:
        n = cleanup_grader_sandboxes(client)
        print(f"[daytona-cleanup] Deleted {n} grader sandboxes.", flush=True)
        return

    if args.smoke_test:
        assert args.pool_jsonl and args.tests_jsonl, "--pool-jsonl and --tests-jsonl required for --smoke-test"
        run_smoke_test(args.pool_jsonl, args.tests_jsonl)
        return

    assert args.pool_jsonl and args.tests_jsonl and args.out_jsonl
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "competition/token_diet_scala"))
    from scala_sandbox import (
        detect_float_tolerance,
        extract_scala_entrypoint,
        extract_scala_source,
        parse_scalac_diagnostics,
    )

    pool = {r["problem_id"]: r for r in (json.loads(l) for l in args.pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}
    tests_all = {r["problem_id"]: r["tests"] for r in (json.loads(l) for l in args.tests_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}

    try:
        if args.mode == "refs":
            assert args.refs_jsonl is not None
            refs = [json.loads(l) for l in args.refs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            existing_refs: dict[str, dict[str, Any]] = {}
            if args.out_jsonl.exists():
                for l in args.out_jsonl.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        obj = json.loads(l)
                        existing_refs[obj["problem_id"]] = obj

            to_verify = []
            pre = list(existing_refs.values())
            for r in refs:
                pid = r["problem_id"]
                if pid in existing_refs:
                    continue
                if not r.get("code"):
                    pre.append({
                        **r, "verified_pass": False, "passed": 0,
                        "total": pool[pid]["num_graded_tests"], "status": "no_code", "error": "empty code",
                    })
                else:
                    to_verify.append({**r, "tolerance": detect_float_tolerance(pool[pid]["user_prompt"])})

            verified = (
                grade_batches_daytona(
                    client, to_verify, tests_all, mode="refs",
                    sandboxes=args.sandboxes, workers_per_sandbox=args.workers_per_sandbox,
                )
                if to_verify else []
            )
            all_out = pre + verified
            args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            args.out_jsonl.write_text("".join(json.dumps(x) + "\n" for x in all_out), encoding="utf-8")
            passed = sum(1 for x in all_out if x.get("verified_pass"))
            print(json.dumps({"total_refs": len(all_out), "verified_pass": passed}, indent=2), flush=True)
            return

        assert args.generations_jsonl is not None
        gens = [json.loads(l) for l in args.generations_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        existing_graded: dict[str, dict[str, Any]] = {}
        if args.out_jsonl.exists():
            for l in args.out_jsonl.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    existing_graded[obj["attempt_id"]] = obj

        to_grade: list[dict[str, Any]] = []
        pre_results: dict[str, dict[str, Any]] = {}
        for g in gens:
            aid = g["attempt_id"]
            if aid in existing_graded:
                continue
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
                to_grade.append({
                    "attempt_id": aid,
                    "problem_id": pid,
                    "code": code,
                    "entrypoint": g["entrypoint"],
                    "tolerance": detect_float_tolerance(pool[pid]["user_prompt"]),
                })

        graded_map: dict[str, dict[str, Any]] = {}
        if to_grade:
            print(f"[daytona-grade] Grading {len(to_grade)} Scala 3 candidates across {args.sandboxes} Daytona sandboxes...", flush=True)
            for res in grade_batches_daytona(
                client, to_grade, tests_all, mode="scala",
                sandboxes=args.sandboxes, workers_per_sandbox=args.workers_per_sandbox,
            ):
                graded_map[res["attempt_id"]] = res

        status_counts: dict[str, int] = {}
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as fh:
            for g in gens:
                aid = g["attempt_id"]
                if aid in existing_graded:
                    merged = existing_graded[aid]
                else:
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
                fh.flush()

        print(json.dumps({"total_graded": len(gens), "status_counts": status_counts}, indent=2), flush=True)
    finally:
        cleanup_grader_sandboxes(client)


if __name__ == "__main__":
    main()
