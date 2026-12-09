"""Isolated Rust compilation, stdin/stdout test execution, and compiler/idiom diagnostics.

Supports Baseten Sandboxes (via authenticated ``baseten`` CLI), Modal Sandboxes (gVisor, network-blocked),
and local ``rustc`` (strictly for benign unit tests). All remote sandboxes carry hard TTLs and guaranteed
``finally``/``atexit`` teardown so nothing is left billing.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Borrow-checker, ownership, move, mutability, and lifetime compiler error codes.
BORROW_CHECKER_CODES: frozenset[str] = frozenset(
    {
        "E0106",  # missing lifetime specifier
        "E0381",  # use of possibly-uninitialized variable
        "E0382",  # borrow / use of moved value
        "E0384",  # cannot assign twice to immutable variable
        "E0499",  # cannot borrow as mutable more than once at a time
        "E0502",  # cannot borrow as mutable because it is also borrowed as immutable
        "E0503",  # cannot use because it was mutably borrowed
        "E0505",  # cannot move out of because it is borrowed
        "E0506",  # cannot assign to because it is borrowed
        "E0507",  # cannot move out of borrowed content / behind shared ref
        "E0508",  # cannot move out of type [T; N]
        "E0515",  # cannot return reference to local variable
        "E0516",  # typeof / lifetime
        "E0521",  # borrowed data escapes outside of closure/function
        "E0594",  # cannot assign to data in an immutable borrow
        "E0596",  # cannot borrow as mutable, as it is not declared as mutable
        "E0597",  # borrowed value does not live long enough
        "E0716",  # temporary value dropped while borrowed
    }
)

TYPE_TRAIT_CODES: frozenset[str] = frozenset(
    {
        "E0271",  # type mismatch resolving associated type
        "E0277",  # trait bound not satisfied
        "E0282",  # type annotations needed
        "E0308",  # mismatched types
        "E0369",  # cannot apply binary op to types
        "E0599",  # no method named ... found for type
        "E0605",  # non-primitive cast
        "E0606",  # casting ... is invalid
    }
)

NAME_SYNTAX_CODES: frozenset[str] = frozenset(
    {
        "E0412",  # cannot find type in this scope
        "E0425",  # cannot find value in this scope
        "E0432",  # unresolved import
        "E0433",  # failed to resolve: use of undeclared crate or module
    }
)

_RUSTC_ERROR_CODE_RE = re.compile(r"error\[(E\d{4})\]")
_FENCED_BLOCK_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+#-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_YOUR_CODE_HERE_RE = re.compile(r"^\s*(?://+|#+)\s*YOUR CODE HERE\s*$", re.MULTILINE | re.IGNORECASE)
_CLONE_CALL_RE = re.compile(r"\.\s*clone\s*\(\s*\)")
_UNSAFE_BLOCK_RE = re.compile(r"\bunsafe\b")

# Float tolerance parsing (aligned with halo.environments.tasks.coding.verdicts).
_STATED_TOLERANCE_RE = re.compile(
    r"10\s*\^\s*[{(]?\s*[-\u2212\u2013]\s*(\d{1,2})\s*[})]?(?!\d)"
    r"|(?:exceeds?|than|of|most|within|\u2264|<=|<)\s+10\s*[-\u2212\u2013]\s*(\d{1,2})(?!\d)"
    r"|\b1\s*[eE]\s*[-\u2212\u2013]\s*(\d{1,2})\b|\b0\.(0{1,11})1\b"
)
_TOLERANCE_CONTEXT_RE = re.compile(r"\berror\b|\bprecision\b|\btolerance\b", re.IGNORECASE)


@dataclass
class RustGradeResult:
    extracted: bool
    compiled: bool
    passed: int
    total: int
    all_passed: bool
    status: str  # pass | wrong_answer | compile_error | runtime_error | tle | output_limit_exceeded | no_code | infra_error
    compile_ms: float = 0.0
    run_ms: float = 0.0
    error_excerpt: str = ""
    rustc_error_codes: list[str] = field(default_factory=list)
    borrow_checker_error_codes: list[str] = field(default_factory=list)
    borrow_checker_error_count: int = 0
    has_borrow_checker_error: bool = False
    type_trait_error_count: int = 0
    name_syntax_error_count: int = 0
    loc: int = 0
    clone_count: int = 0
    clone_per_100_loc: float = 0.0
    unsafe_block_count: int = 0
    clippy_ran: bool = False
    clippy_warnings: int = 0
    clippy_redundant_clone_count: int = 0
    clippy_lint_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_rust_source(final_text: str | None) -> str:
    """Extract Rust source code from Harmony final text (matches Multi-LCB + prefers rust fences)."""
    if not final_text or not final_text.strip():
        return ""
    blocks = _FENCED_BLOCK_RE.findall(final_text)
    if not blocks:
        return ""
    rust_blocks = [code for lang, code in blocks if lang.strip().lower() in ("rust", "rs")]
    chosen = rust_blocks[-1] if rust_blocks else blocks[-1][1]
    chosen = _YOUR_CODE_HERE_RE.sub("", chosen).strip()
    return chosen


def _strip_rust_comments_and_strings(code: str) -> str:
    """Best-effort comment & string stripper for accurate .clone() / unsafe / LOC counts."""
    out: list[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    while i < n:
        if block_depth > 0:
            if code.startswith("/*", i):
                block_depth += 1
                i += 2
            elif code.startswith("*/", i):
                block_depth -= 1
                i += 2
            else:
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if code.startswith("//", i):
            nl = code.find("\n", i)
            if nl < 0:
                break
            out.append("\n")
            i = nl + 1
        elif code.startswith("/*", i):
            block_depth = 1
            i += 2
        elif code[i] == '"':
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == '"':
                    i += 1
                    break
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            out.append('""')
        else:
            out.append(code[i])
            i += 1
    return "".join(out)


def analyze_source_idioms(code: str) -> dict[str, Any]:
    """Count non-comment LOC, .clone() calls per 100 LOC, and unsafe occurrences."""
    if not code.strip():
        return {"loc": 0, "clone_count": 0, "clone_per_100_loc": 0.0, "unsafe_block_count": 0}
    cleaned = _strip_rust_comments_and_strings(code)
    loc = sum(1 for line in cleaned.splitlines() if line.strip())
    clone_count = len(_CLONE_CALL_RE.findall(cleaned))
    unsafe_count = len(_UNSAFE_BLOCK_RE.findall(cleaned))
    clone_per_100 = round(100.0 * clone_count / loc, 3) if loc > 0 else 0.0
    return {
        "loc": loc,
        "clone_count": clone_count,
        "clone_per_100_loc": clone_per_100,
        "unsafe_block_count": unsafe_count,
    }


def parse_rustc_diagnostics(stderr: str) -> dict[str, Any]:
    """Extract structured Rust compiler error codes and borrow-checker counts from rustc stderr."""
    codes = _RUSTC_ERROR_CODE_RE.findall(stderr or "")
    borrow_codes = [c for c in codes if c in BORROW_CHECKER_CODES]
    type_count = sum(1 for c in codes if c in TYPE_TRAIT_CODES)
    name_count = sum(1 for c in codes if c in NAME_SYNTAX_CODES)
    return {
        "rustc_error_codes": codes,
        "borrow_checker_error_codes": borrow_codes,
        "borrow_checker_error_count": len(borrow_codes),
        "has_borrow_checker_error": len(borrow_codes) > 0,
        "type_trait_error_count": type_count,
        "name_syntax_error_count": name_count,
    }


def parse_clippy_json(stderr: str) -> dict[str, Any]:
    """Parse newline-delimited JSON messages from ``clippy-driver --message-format=json``."""
    warnings = 0
    redundant_clones = 0
    lint_counts: Counter[str] = Counter()
    for line in (stderr or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("level") != "warning":
            continue
        code_obj = msg.get("code") or {}
        lint = code_obj.get("code") or ""
        if not lint:
            continue
        warnings += 1
        lint_counts[lint] += 1
        if lint in ("clippy::redundant_clone", "clippy::clone_on_copy", "clippy::unnecessary_to_owned"):
            redundant_clones += 1
    return {
        "clippy_warnings": warnings,
        "clippy_redundant_clone_count": redundant_clones,
        "clippy_lint_counts": dict(lint_counts),
    }


def detect_float_tolerance(statement: str) -> float:
    """Return the stated float tolerance if mentioned near error/precision/tolerance, else 1e-6."""
    tol = 1e-6
    for match in _STATED_TOLERANCE_RE.finditer(statement or ""):
        window = statement[max(0, match.start() - 200) : match.end() + 200]
        if not _TOLERANCE_CONTEXT_RE.search(window):
            continue
        power, lost_power, e_power, zeros = match.groups()
        digits = power or lost_power or e_power
        exp = int(digits) if digits else len(zeros) + 1
        if 1 <= exp <= 12:
            tol = max(tol, 10.0 ** (-exp))
    return tol


def compare_outputs(expected: str, actual: str, tolerance: float = 1e-6) -> bool:
    """Whitespace-tokenized exact comparison with float tolerance on float-like tokens."""
    et = (expected or "").split()
    at = (actual or "").split()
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
        if abs(ev - av) > max(tolerance, tolerance * abs(ev)):
            return False
    return True


# Self-contained Python 3 script executed INSIDE an isolated sandbox (Baseten / Modal / local test).
# Reads JSON request on stdin; prints JSON result on stdout.
SANDBOX_WORKER_PY = r'''
import json, os, re, shutil, subprocess, sys, tempfile, time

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

req_raw = sys.stdin.read().strip()
def _grade_one(req):
    code = req["code"]
    tests = req["tests"]
    tol = float(req.get("tolerance", 1e-6))
    compile_timeout = float(req.get("compile_timeout", 20.0))
    run_timeout = float(req.get("run_timeout", 6.0))
    run_clippy = bool(req.get("run_clippy", True))
    stop_on_first = bool(req.get("stop_on_first_failure", True))

    workdir = tempfile.mkdtemp(prefix="rust_eval_")
    try:
        src = os.path.join(workdir, "main.rs")
        bin_path = os.path.join(workdir, "main")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)

        t0 = time.monotonic()
        try:
            comp = subprocess.run(
                ["rustc", "--edition=2021", "-O", "-o", bin_path, src],
                cwd=workdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=compile_timeout,
            )
            compile_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            return {
                "id": req.get("id"),
                "compiled": False, "passed": 0, "total": len(tests), "all_passed": False,
                "status": "compile_error", "compile_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "run_ms": 0.0, "compile_stderr": "rustc compile timeout", "error_excerpt": "rustc compile timeout",
                "clippy_ran": False, "clippy_stderr": "",
            }

        comp_stderr = comp.stderr.decode("utf-8", errors="replace")
        if comp.returncode != 0 or not os.path.isfile(bin_path):
            return {
                "id": req.get("id"),
                "compiled": False, "passed": 0, "total": len(tests), "all_passed": False,
                "status": "compile_error", "compile_ms": compile_ms, "run_ms": 0.0,
                "compile_stderr": comp_stderr[:20000],
                "error_excerpt": comp_stderr[:500],
                "clippy_ran": False, "clippy_stderr": "",
            }

        clippy_ran = False
        clippy_stderr = ""
        if run_clippy and shutil.which("clippy-driver"):
            try:
                cp = subprocess.run(
                    ["clippy-driver", "--edition=2021", "--crate-name", "main", "--emit=metadata",
                     "--error-format=json", "-o", os.path.join(workdir, "main.rmeta"), src],
                    cwd=workdir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=compile_timeout,
                )
                clippy_ran = True
                clippy_stderr = cp.stderr.decode("utf-8", errors="replace")[:40000]
            except Exception:
                clippy_ran = False

        passed = 0
        first_fail_status = None
        first_fail_excerpt = ""
        t_run = time.monotonic()
        for idx, tc in enumerate(tests):
            inp = tc.get("input", "")
            if inp and not inp.endswith("\n"):
                inp += "\n"
            exp = tc.get("output", "")
            max_out = max(1_000_000, 4 * len(exp))
            try:
                res = subprocess.run(
                    [bin_path],
                    cwd=workdir,
                    input=inp.encode("utf-8", errors="replace"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=run_timeout,
                )
            except subprocess.TimeoutExpired:
                if first_fail_status is None:
                    first_fail_status = "tle"
                    first_fail_excerpt = f"test {idx}: TLE ({run_timeout}s)"
                if stop_on_first:
                    break
                continue

            if res.returncode != 0:
                if first_fail_status is None:
                    first_fail_status = "runtime_error"
                    err_txt = res.stderr.decode("utf-8", errors="replace")[:300]
                    first_fail_excerpt = f"test {idx}: exit={res.returncode} {err_txt}"
                if stop_on_first:
                    break
                continue

            if len(res.stdout) > max_out:
                if first_fail_status is None:
                    first_fail_status = "output_limit_exceeded"
                    first_fail_excerpt = f"test {idx}: stdout {len(res.stdout)} > {max_out}"
                if stop_on_first:
                    break
                continue

            actual = res.stdout.decode("utf-8", errors="replace")
            if compare_tokens(exp, actual, tol):
                passed += 1
            else:
                if first_fail_status is None:
                    first_fail_status = "wrong_answer"
                    first_fail_excerpt = f"test {idx}: expected={exp.strip()[:80]!r} got={actual.strip()[:80]!r}"
                if stop_on_first:
                    break

        run_ms = round((time.monotonic() - t_run) * 1000.0, 2)
        all_passed = passed == len(tests) and len(tests) > 0
        status = "pass" if all_passed else (first_fail_status or "wrong_answer")
        return {
            "id": req.get("id"),
            "compiled": True, "passed": passed, "total": len(tests), "all_passed": all_passed,
            "status": status, "compile_ms": compile_ms, "run_ms": run_ms,
            "compile_stderr": comp_stderr[:4000],
            "error_excerpt": first_fail_excerpt,
            "clippy_ran": clippy_ran, "clippy_stderr": clippy_stderr,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

if "--batch" in sys.argv:
    for line in req_raw.splitlines():
        line = line.strip()
        if not line:
            continue
        print(json.dumps(_grade_one(json.loads(line))), flush=True)
else:
    print(json.dumps(_grade_one(json.loads(req_raw))), flush=True)
'''


def _assemble_result(code: str, raw: dict[str, Any], total_tests: int) -> RustGradeResult:
    idioms = analyze_source_idioms(code)
    comp_diag = parse_rustc_diagnostics(raw.get("compile_stderr", ""))
    clippy_diag = parse_clippy_json(raw.get("clippy_stderr", "")) if raw.get("clippy_ran") else {
        "clippy_warnings": 0,
        "clippy_redundant_clone_count": 0,
        "clippy_lint_counts": {},
    }
    return RustGradeResult(
        extracted=True,
        compiled=bool(raw.get("compiled", False)),
        passed=int(raw.get("passed", 0)),
        total=int(raw.get("total", total_tests)),
        all_passed=bool(raw.get("all_passed", False)),
        status=str(raw.get("status", "infra_error")),
        compile_ms=float(raw.get("compile_ms", 0.0)),
        run_ms=float(raw.get("run_ms", 0.0)),
        error_excerpt=str(raw.get("error_excerpt", ""))[:400],
        **comp_diag,
        **idioms,
        clippy_ran=bool(raw.get("clippy_ran", False)),
        **clippy_diag,
    )


def grade_local_rust(
    code: str,
    tests: list[dict[str, str]],
    *,
    statement: str = "",
    compile_timeout: float = 20.0,
    run_timeout: float = 6.0,
    run_clippy: bool = True,
    stop_on_first_failure: bool = True,
) -> RustGradeResult:
    """Local rustc grader (strictly for benign unit tests, NOT untrusted completions)."""
    if not code or not code.strip():
        return RustGradeResult(extracted=False, compiled=False, passed=0, total=len(tests), all_passed=False, status="no_code")
    payload = {
        "code": code,
        "tests": tests,
        "tolerance": detect_float_tolerance(statement),
        "compile_timeout": compile_timeout,
        "run_timeout": run_timeout,
        "run_clippy": run_clippy,
        "stop_on_first_failure": stop_on_first_failure,
    }
    proc = subprocess.run(
        [sys.executable, "-c", SANDBOX_WORKER_PY],
        input=json.dumps(payload).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=compile_timeout + run_timeout * max(1, len(tests)) + 30.0,
    )
    if proc.returncode != 0:
        return RustGradeResult(
            extracted=True, compiled=False, passed=0, total=len(tests), all_passed=False,
            status="infra_error", error_excerpt=proc.stderr.decode("utf-8", errors="replace")[:300],
            **analyze_source_idioms(code),
        )
    return _assemble_result(code, json.loads(proc.stdout.decode("utf-8")), len(tests))


class BasetenRustSandboxPool:
    """Pool of isolated Baseten microVMs running rustc + clippy-driver via the authenticated ``baseten`` CLI.

    Every sandbox is created with ``--idle-ttl 15m --max-age 45m`` AND deleted explicitly on ``close()``
    and ``atexit`` so no sandbox is ever left running.
    """

    def __init__(
        self,
        pool_size: int = 4,
        *,
        image: str = "docker.io/library/rust:1.85",
        cpu: int = 2,
        memory_mb: int = 4096,
        idle_ttl: str = "15m",
        max_age: str = "45m",
        prefix: str = "td-rust",
    ):
        if not 1 <= pool_size <= 8:
            raise ValueError("Baseten org cap is 10 sandboxes; keep pool_size in 1..8")
        self.pool_size = pool_size
        self.image = image
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.idle_ttl = idle_ttl
        self.max_age = max_age
        self.prefix = prefix
        self._names: list[str] = []
        self._available: queue.Queue[str] = queue.Queue()
        self._closed = False
        self._lock = threading.Lock()
        atexit.register(self.close)

    def start(self) -> None:
        tag = uuid.uuid4().hex[:6]
        names = [f"{self.prefix}-{tag}-{i}" for i in range(self.pool_size)]

        def _boot_one(name: str) -> str:
            cmd = [
                "baseten", "sandbox", "create",
                "--name", name,
                "--image", self.image,
                "--cpu", str(self.cpu),
                "--memory", str(self.memory_mb),
                "--idle-ttl", self.idle_ttl,
                "--max-age", self.max_age,
                "-o", "json",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
            if res.returncode != 0:
                raise RuntimeError(f"Failed creating Baseten sandbox {name}: {res.stderr.strip()}")
            with self._lock:
                self._names.append(name)
            # Wait for newly deployed sandbox endpoint to accept exec (transient 404 right after create).
            deadline = time.monotonic() + 90.0
            last_err = ""
            while time.monotonic() < deadline:
                probe = subprocess.run(
                    ["baseten", "sandbox", "exec", "--name", name, "--timeout", "30s", "--", "true"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=45,
                )
                if probe.returncode == 0:
                    break
                last_err = probe.stderr.strip() or probe.stdout.strip()
                time.sleep(3.0)
            else:
                raise RuntimeError(f"Sandbox {name} never became ready: {last_err}")
            # Upload worker script (supports single-item and batch JSONL modes) + install clippy once.
            setup_cmd = (
                "rustup component add clippy >/dev/null 2>&1 || true; "
                "cat > /tmp/td_rust_worker.py && rustc --version && clippy-driver --version && python3 --version"
            )
            setup = subprocess.run(
                ["baseten", "sandbox", "exec", "--name", name, "--stdin", "--timeout", "180s", "--", setup_cmd],
                input=SANDBOX_WORKER_PY,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=200,
            )
            if setup.returncode != 0:
                raise RuntimeError(f"Sandbox {name} bootstrap failed: {setup.stderr.strip()} {setup.stdout.strip()}")
            return name

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.pool_size) as ex:
                for name in ex.map(_boot_one, names):
                    self._available.put(name)
        except Exception:
            self.close()
            raise

    def grade(
        self,
        code: str,
        tests: list[dict[str, str]],
        *,
        statement: str = "",
        compile_timeout: float = 20.0,
        run_timeout: float = 6.0,
        run_clippy: bool = True,
        stop_on_first_failure: bool = True,
    ) -> RustGradeResult:
        if not code or not code.strip():
            return RustGradeResult(extracted=False, compiled=False, passed=0, total=len(tests), all_passed=False, status="no_code")
        name = self._available.get()
        try:
            payload = {
                "code": code,
                "tests": tests,
                "tolerance": detect_float_tolerance(statement),
                "compile_timeout": compile_timeout,
                "run_timeout": run_timeout,
                "run_clippy": run_clippy,
                "stop_on_first_failure": stop_on_first_failure,
            }
            wall_budget = int(compile_timeout + run_timeout * min(len(tests), 40) + 60)
            proc = subprocess.run(
                [
                    "baseten", "sandbox", "exec",
                    "--name", name,
                    "--stdin",
                    "--timeout", f"{wall_budget}s",
                    "--",
                    "python3 /tmp/td_rust_worker.py",
                ],
                input=json.dumps(payload),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=wall_budget + 30,
            )
            if proc.returncode != 0:
                return RustGradeResult(
                    extracted=True, compiled=False, passed=0, total=len(tests), all_passed=False,
                    status="infra_error",
                    error_excerpt=f"baseten exec exit={proc.returncode}: {proc.stderr.strip()[:240]}",
                    **analyze_source_idioms(code),
                )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            if not lines:
                return RustGradeResult(
                    extracted=True, compiled=False, passed=0, total=len(tests), all_passed=False,
                    status="infra_error",
                    error_excerpt=f"no JSON from sandbox: {proc.stdout[:200]} {proc.stderr[:200]}",
                    **analyze_source_idioms(code),
                )
            return _assemble_result(code, json.loads(lines[-1]), len(tests))
        except Exception as exc:
            return RustGradeResult(
                extracted=True, compiled=False, passed=0, total=len(tests), all_passed=False,
                status="infra_error",
                error_excerpt=f"sandbox exception: {exc}"[:300],
                **analyze_source_idioms(code),
            )
        finally:
            self._available.put(name)

    def grade_batch(
        self,
        batch: list[tuple[int, str, list[dict[str, str]], str]],
        *,
        compile_timeout: float = 20.0,
        run_timeout: float = 6.0,
        run_clippy: bool = True,
        stop_on_first_failure: bool = True,
    ) -> dict[int, RustGradeResult]:
        """Grade a chunk of submissions inside one Baseten sandbox exec call to eliminate per-item RPC latency."""
        if not batch:
            return {}
        name = self._available.get()
        try:
            lines_in = []
            by_id: dict[int, tuple[str, int]] = {}
            for item_id, code, tests, statement in batch:
                by_id[item_id] = (code, len(tests))
                lines_in.append(
                    json.dumps(
                        {
                            "id": item_id,
                            "code": code,
                            "tests": tests,
                            "tolerance": detect_float_tolerance(statement),
                            "compile_timeout": compile_timeout,
                            "run_timeout": run_timeout,
                            "run_clippy": run_clippy,
                            "stop_on_first_failure": stop_on_first_failure,
                        }
                    )
                )
            wall_budget = max(300, int(len(batch) * 25))
            proc = subprocess.run(
                [
                    "baseten", "sandbox", "exec",
                    "--name", name,
                    "--stdin",
                    "--timeout", f"{wall_budget}s",
                    "--",
                    "python3 /tmp/td_rust_worker.py --batch",
                ],
                input="\n".join(lines_in) + "\n",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=wall_budget + 60,
            )
            results: dict[int, RustGradeResult] = {}
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item_id = raw.get("id")
                if item_id in by_id:
                    code, n_tests = by_id[item_id]
                    results[item_id] = _assemble_result(code, raw, n_tests)
            for item_id, (code, n_tests) in by_id.items():
                if item_id not in results:
                    results[item_id] = RustGradeResult(
                        extracted=True, compiled=False, passed=0, total=n_tests, all_passed=False,
                        status="infra_error",
                        error_excerpt=f"batch exec missing id={item_id} rc={proc.returncode}: {proc.stderr.strip()[:200]}",
                        **analyze_source_idioms(code),
                    )
            return results
        finally:
            self._available.put(name)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            names = list(self._names)
        if not names:
            return

        def _delete_one(name: str) -> None:
            subprocess.run(
                ["baseten", "sandbox", "delete", "--name", name, "--yes"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as ex:
            list(ex.map(_delete_one, names))

    def __enter__(self) -> "BasetenRustSandboxPool":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def list_active_baseten_sandboxes() -> list[dict[str, Any]]:
    """Return active (non-terminated) Baseten sandboxes from ``baseten sandbox list -o json``."""
    res = subprocess.run(
        ["baseten", "sandbox", "list", "-o", "json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
        check=True,
    )
    data = json.loads(res.stdout)
    return [item for item in data.get("items", []) if item.get("status") not in ("TERMINATED", "DELETED")]


def wait_until_baseten_clean(names: set[str] | None = None, timeout: float = 90.0) -> list[dict[str, Any]]:
    """Wait until deleted Baseten sandboxes finish asynchronous teardown."""
    deadline = time.monotonic() + timeout
    while True:
        active = list_active_baseten_sandboxes()
        relevant = [x for x in active if names is None or x.get("name") in names]
        if not relevant or time.monotonic() >= deadline:
            return relevant
        time.sleep(3.0)
