"""Calibrated Multi-LCB Scala 3.4.2 + OpenJDK 23 sandbox grader and compiler-error analyzer.

Matches ``Multi-LCB/Multi-LCB`` (``scala3==3.4.2``, ``openjdk>=23.0.2``, ``scalac -d <dir> main.scala``,
``run_timeout=15s``, case-insensitive boolean + float-tolerant token comparison) while running inside
an isolated Baseten microVM with hard TTLs and guaranteed teardown.
"""

from __future__ import annotations

import atexit
import json
import re
import subprocess
import tarfile
import io
import base64
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCALA_VERSION = "3.4.2"
SCALA_TARBALL_URL = f"https://github.com/scala/scala3/releases/download/{SCALA_VERSION}/scala3-{SCALA_VERSION}.tar.gz"

_FENCED_BLOCK_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+#-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_YOUR_CODE_HERE_RE = re.compile(r"^\s*(?://+|#+)\s*YOUR CODE HERE\s*$", re.MULTILINE | re.IGNORECASE)
_OBJECT_MAIN_RE = re.compile(r"\bobject\s+Main\b")
_OBJECT_ANY_RE = re.compile(r"\bobject\s+(\w+)\b")
_AT_MAIN_DEF_RE = re.compile(r"@main\s+def\s+(\w+)\b")

_STATED_TOLERANCE_RE = re.compile(
    r"10\s*\^\s*[{(]?\s*[-\u2212\u2013]\s*(\d{1,2})\s*[})]?(?!\d)"
    r"|(?:exceeds?|than|of|most|within|\u2264|<=|<)\s+10\s*[-\u2212\u2013]\s*(\d{1,2})(?!\d)"
    r"|\b1\s*[eE]\s*[-\u2212\u2013]\s*(\d{1,2})\b|\b0\.(0{1,11})1\b"
)
_TOLERANCE_CONTEXT_RE = re.compile(r"\berror\b|\bprecision\b|\btolerance\b", re.IGNORECASE)


@dataclass
class ScalaGradeResult:
    extracted: bool
    compiled: bool
    passed: int
    total: int
    all_passed: bool
    status: str  # pass | wrong_answer | compile_error | runtime_error | tle | output_limit_exceeded | truncated | no_code | infra_error
    entrypoint: str = ""
    compile_ms: float = 0.0
    run_ms: float = 0.0
    error_excerpt: str = ""
    error_categories: list[str] = field(default_factory=list)
    has_type_error: bool = False
    has_syntax_error: bool = False
    has_name_error: bool = False
    has_scala2_migration_error: bool = False
    loc: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_scala_source(final_text: str | None) -> str:
    """Extract Scala code block from Harmony final text (matches Multi-LCB, prefers scala fence)."""
    if not final_text or not final_text.strip():
        return ""
    blocks = _FENCED_BLOCK_RE.findall(final_text)
    if not blocks:
        return ""
    scala_blocks = [code for lang, code in blocks if lang.strip().lower() in ("scala", "scala3", "sc")]
    chosen = scala_blocks[-1] if scala_blocks else blocks[-1][1]
    return _YOUR_CODE_HERE_RE.sub("", chosen).strip()


def extract_scala_entrypoint(code: str) -> str:
    """Match Multi-LCB's ``_extract_scala_object_name`` plus Scala 3 ``@main def`` support."""
    if _OBJECT_MAIN_RE.search(code):
        return "Main"
    m_obj = _OBJECT_ANY_RE.search(code)
    if m_obj:
        return m_obj.group(1)
    m_at = _AT_MAIN_DEF_RE.search(code)
    if m_at:
        return m_at.group(1)
    return "Main"


def parse_scalac_diagnostics(stderr: str) -> dict[str, Any]:
    """Bucket Scala 3 compiler stderr into structured diagnostic categories."""
    text = stderr or ""
    cats: list[str] = []
    has_type = bool(
        re.search(
            r"Found:\s+|Required:\s+|Type Mismatch|No given instance|is not a member of(?! package)|cannot be applied to|Overloaded or recursive",
            text,
        )
    )
    has_name = bool(re.search(r"Not found:|is not a member of package|object \w+ is not a member", text))
    has_mig = bool(
        re.search(
            r"procedure syntax|Auto-application|deprecated|Scala 2|no longer supported|under -source|do\s+expected|then\s+expected|end of statement expected",
            text,
            re.IGNORECASE,
        )
    )
    has_syntax = bool(
        re.search(
            r"Syntax Error|illegal start|expected but|unclosed|identifier expected|eof expected|';' expected",
            text,
            re.IGNORECASE,
        )
    )
    if has_type:
        cats.append("type_implicit")
    if has_name:
        cats.append("name_import")
    if has_mig:
        cats.append("scala2_migration")
    if has_syntax:
        cats.append("syntax")
    if text.strip() and not cats:
        cats.append("other_compile")
    return {
        "error_categories": cats,
        "has_type_error": has_type,
        "has_syntax_error": has_syntax,
        "has_name_error": has_name,
        "has_scala2_migration_error": has_mig,
    }


def detect_float_tolerance(statement: str) -> float:
    tol = 1e-5  # Matches Multi-LCB test_scala.py (3.141592653589793 == 3.14159)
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


def compare_outputs_multilcb(expected: str, actual: str, tolerance: float = 1e-5) -> bool:
    """Token comparison aligned with Multi-LCB (case-insensitive booleans + float tolerance)."""
    et = (expected or "").split()
    at = (actual or "").split()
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
                if abs(ev - av) <= max(tolerance, tolerance * abs(ev)):
                    continue
            except ValueError:
                pass
        return False
    return True


def list_active_baseten_sandboxes() -> list[dict[str, Any]]:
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
    deadline = time.monotonic() + timeout
    while True:
        active = list_active_baseten_sandboxes()
        relevant = [x for x in active if names is None or x.get("name") in names]
        if not relevant or time.monotonic() >= deadline:
            return relevant
        time.sleep(3.0)


def _pack_prompt_enhancer_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for py in sorted((HERE / "prompt_enhancer").glob("*.py")):
            tar.add(py, arcname=f"prompt_enhancer/{py.name}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# Self-contained streaming Scala 3.4.2 grader executed inside a 2-vCPU / 4-GB Baseten microVM.
IN_SANDBOX_SCALA_GRADER_PY = r'''
import base64, concurrent.futures, gc, glob, io, json, os, pickle, re, shutil, subprocess, sys, tempfile, time, zlib
from collections import defaultdict

sys.path.insert(0, "/tmp")
from prompt_enhancer.unified_converter import ConverterFactory

SCALA_HOME = "/opt/scala3"
SCALAC = f"{SCALA_HOME}/bin/scalac"
SCALA_BIN = f"{SCALA_HOME}/bin/scala"
SCALA_JARS = ":".join(sorted(glob.glob(f"{SCALA_HOME}/lib/*.jar")))

class _StrOnly(pickle.Unpickler):
    def find_class(self, mod, name):
        raise pickle.UnpicklingError(f"Refused {mod}.{name}")

def decode_raw_tests(raw):
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        payload = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        items = json.loads(_StrOnly(io.BytesIO(payload)).load())
    return [t for t in items if isinstance(t, dict)]

def parse_raw_json_param(data):
    if not data.strip():
        return {"param_0": data}
    lines = [raw for raw in data.split("\n") if raw.strip() != ""]
    vals = [json.loads(raw) for raw in lines]
    if len(vals) > 1:
        return {f"param_{i}": v for i, v in enumerate(vals)}
    if len(vals) == 1:
        return {"param_0": vals[0]}
    return {"param_0": ""}

def convert_tests_to_stdin(raw_tests):
    func_idx, func_data, out = [], [], []
    for idx, t in enumerate(raw_tests):
        tt = str(t.get("testtype", "stdin")).lower()
        inp, exp = str(t.get("input", "")), str(t.get("output", ""))
        if tt == "functional":
            func_idx.append(idx)
            func_data.append({"input": parse_raw_json_param(inp), "output": parse_raw_json_param(exp)["param_0"]})
            out.append({"input": "", "output": ""})
        else:
            out.append({"input": inp, "output": exp})
    if func_data:
        conv = ConverterFactory.create_converter("v2").convert_all_tests(func_data)
        for pos, c in zip(func_idx, conv):
            s_in, s_out = c["stdin"], c["stdout"]
            if s_in and not s_in.endswith("\n"):
                s_in += "\n"
            if s_out and not s_out.endswith("\n"):
                s_out += "\n"
            out[pos] = {"input": s_in, "output": s_out}
    return out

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
    # Fallback: pick class with a static main method via javap if preferred wasn't emitted directly.
    for cls in classes:
        jp = subprocess.run(["javap", "-cp", wdir, cls], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if "public static void main(java.lang.String[])" in jp.stdout:
            return cls
    return preferred

def run_smoke_tests():
    """Verify scalac 3.4.2 + direct java -cp matches scala -cp before grading any model outputs."""
    wdir = tempfile.mkdtemp(prefix="scala_smoke_")
    try:
        src = os.path.join(wdir, "Main.scala")
        with open(src, "w", encoding="utf-8") as f:
            f.write('object Main {\n  def main(args: Array[String]): Unit = {\n    val s = scala.io.StdIn.readLine()\n    println(s.trim.toInt * 2)\n  }\n}\n')
        comp = subprocess.run([SCALAC, "-d", wdir, src], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        assert comp.returncode == 0, f"smoke scalac failed: {comp.stderr}"
        r_java = subprocess.run(["java", "-Xmx512m", "-cp", f"{wdir}:{SCALA_JARS}", "Main"], input="21\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
        r_scala = subprocess.run([SCALA_BIN, "-cp", wdir, "Main"], input="21\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
        assert r_java.returncode == 0 and r_java.stdout.strip() == "42", f"java smoke failed: {r_java.stdout} {r_java.stderr}"
        assert r_scala.returncode == 0 and r_scala.stdout.strip() == "42", f"scala smoke failed: {r_scala.stdout} {r_scala.stderr}"

        # Also test Scala 3 @main syntax.
        wdir2 = tempfile.mkdtemp(prefix="scala_smoke_atmain_")
        try:
            src2 = os.path.join(wdir2, "App.scala")
            with open(src2, "w", encoding="utf-8") as f:
                f.write('@main def solve(): Unit = {\n  println("true")\n}\n')
            c2 = subprocess.run([SCALAC, "-d", wdir2, src2], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
            assert c2.returncode == 0, f"@main scalac failed: {c2.stderr}"
            cls2 = resolve_entry_class(wdir2, "solve")
            r2 = subprocess.run(["java", "-Xmx512m", "-cp", f"{wdir2}:{SCALA_JARS}", cls2], input="", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            assert r2.returncode == 0 and compare_tokens("True", r2.stdout, 1e-5), f"@main run failed: {r2.stdout} {r2.stderr}"
        finally:
            shutil.rmtree(wdir2, ignore_errors=True)
    finally:
        shutil.rmtree(wdir, ignore_errors=True)

run_smoke_tests()
print("[sandbox] Scala 3.4.2 + OpenJDK smoke tests PASSED (java -cp == scala -cp, @main OK)", file=sys.stderr, flush=True)

if "--smoke-only" in sys.argv:
    print(json.dumps({"smoke": "ok"}))
    sys.exit(0)

req = json.loads(open("/tmp/td_scala_submissions.json", encoding="utf-8").read())
subs = req["submissions"]
run_timeout = float(req.get("run_timeout", 15.0))
compile_timeout = float(req.get("compile_timeout", 60.0))
release_files = req.get("release_files", ["test6.jsonl"])

root_tmp = tempfile.mkdtemp(prefix="td_scala_eval_")
try:
    def _compile_one(sub):
        sid = sub["id"]
        wdir = os.path.join(root_tmp, f"s_{sid}")
        os.makedirs(wdir, exist_ok=True)
        src = os.path.join(wdir, "main.scala")
        with open(src, "w", encoding="utf-8") as f:
            f.write(sub["code"])
        t0 = time.monotonic()
        try:
            comp = subprocess.run(
                [SCALAC, "-d", wdir, src],
                cwd=wdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout,
            )
            compile_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            return sid, {
                "id": sid, "compiled": False, "passed": 0, "total": sub["num_tests"], "all_passed": False,
                "status": "compile_error", "entrypoint": sub["entrypoint"],
                "compile_ms": round((time.monotonic() - t0) * 1000.0, 2), "run_ms": 0.0,
                "compile_stderr": "scalac compile timeout", "error_excerpt": "scalac compile timeout",
            }, None
        stderr = comp.stderr.decode("utf-8", errors="replace")
        stdout = comp.stdout.decode("utf-8", errors="replace")
        combined_err = stderr if stderr.strip() else stdout
        if comp.returncode != 0:
            return sid, {
                "id": sid, "compiled": False, "passed": 0, "total": sub["num_tests"], "all_passed": False,
                "status": "compile_error", "entrypoint": sub["entrypoint"],
                "compile_ms": compile_ms, "run_ms": 0.0,
                "compile_stderr": combined_err[:20000], "error_excerpt": combined_err[:500],
            }, None
        entry = resolve_entry_class(wdir, sub["entrypoint"])
        return sid, {
            "id": sid, "compiled": True, "entrypoint": entry, "compile_ms": compile_ms,
            "compile_stderr": stderr[:4000],
        }, (wdir, entry)

    t_comp = time.monotonic()
    compiled_by_pid = defaultdict(list)
    final_results = {}
    sub_by_id = {s["id"]: s for s in subs}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for sid, info, paths in ex.map(_compile_one, subs):
            if paths is None:
                final_results[sid] = info
            else:
                compiled_by_pid[sub_by_id[sid]["problem_id"]].append((sub_by_id[sid], info, paths))

    print(
        f"[sandbox] scalac done in {time.monotonic() - t_comp:.1f}s: "
        f"{sum(len(v) for v in compiled_by_pid.values())}/{len(subs)} compiled across {len(compiled_by_pid)} problems",
        file=sys.stderr, flush=True,
    )

    needed_pids = set(compiled_by_pid.keys())
    seen_pids = set()

    def _run_one_jvm(sub, info, paths, tests):
        wdir, entry = paths
        tol = float(sub["tolerance"])
        passed = 0
        first_fail_status = None
        first_fail_excerpt = ""
        t_run = time.monotonic()
        cp = f"{wdir}:{SCALA_JARS}"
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
            **info, "passed": passed, "total": len(tests), "all_passed": all_passed,
            "status": status, "run_ms": run_ms, "error_excerpt": first_fail_excerpt,
        }

    t_eval = time.monotonic()
    for fn in release_files:
        if not needed_pids:
            break
        url = f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{fn}"
        local_fn = os.path.join(root_tmp, fn)
        print(f"[sandbox] downloading {fn} ({len(needed_pids)} problems left)...", file=sys.stderr, flush=True)
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", local_fn], check=True, timeout=300)
        try:
            with open(local_fn, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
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
                    pub_raw = decode_raw_tests(row.get("public_test_cases"))
                    priv_raw = decode_raw_tests(row.get("private_test_cases"))
                    del row
                    tests = convert_tests_to_stdin(pub_raw + priv_raw)
                    del pub_raw, priv_raw
                    entries = compiled_by_pid[qid]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(entries))) as ex:
                        futs = [ex.submit(_run_one_jvm, s, inf, pth, tests) for s, inf, pth in entries]
                        for fut in futs:
                            sid, res_obj = fut.result()
                            final_results[sid] = res_obj
                    del tests
                    gc.collect()
                    print(
                        f"[sandbox] graded {qid} ({len(entries)} bins), {len(needed_pids)} left, elapsed={time.monotonic() - t_eval:.1f}s",
                        file=sys.stderr, flush=True,
                    )
                    if not needed_pids:
                        break
        finally:
            try:
                os.remove(local_fn)
            except OSError:
                pass

    for sid in sorted(final_results):
        print(json.dumps(final_results[sid]), flush=True)
finally:
    shutil.rmtree(root_tmp, ignore_errors=True)
'''


def _assemble_scala_result(code: str, raw: dict[str, Any], total_tests: int) -> ScalaGradeResult:
    diag = parse_scalac_diagnostics(raw.get("compile_stderr", ""))
    loc = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("//"))
    return ScalaGradeResult(
        extracted=True,
        compiled=bool(raw.get("compiled", False)),
        passed=int(raw.get("passed", 0)),
        total=int(raw.get("total", total_tests)),
        all_passed=bool(raw.get("all_passed", False)),
        status=str(raw.get("status", "infra_error")),
        entrypoint=str(raw.get("entrypoint", "")),
        compile_ms=float(raw.get("compile_ms", 0.0)),
        run_ms=float(raw.get("run_ms", 0.0)),
        error_excerpt=str(raw.get("error_excerpt", ""))[:400],
        **diag,
        loc=loc,
    )


def run_scala_on_baseten(
    submissions: list[dict[str, Any]] | None = None,
    *,
    smoke_only: bool = False,
    run_timeout: float = 15.0,
    compile_timeout: float = 60.0,
    release_files: list[str] | None = None,
) -> dict[int, ScalaGradeResult]:
    """Boot a 2-vCPU / 4-GB Baseten microVM with OpenJDK 23 + Scala 3.4.2, grade all submissions, and tear down."""
    name = f"td-scala-{uuid.uuid4().hex[:6]}"
    created = False

    def _cleanup() -> None:
        if created:
            subprocess.run(
                ["baseten", "sandbox", "delete", "--name", name, "--yes"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )

    atexit.register(_cleanup)
    try:
        print(f"[scala-sbx] Creating 2-vCPU / 4-GB Baseten microVM {name} (OpenJDK 23 + Scala {SCALA_VERSION})...", flush=True)
        create = subprocess.run(
            [
                "baseten", "sandbox", "create",
                "--name", name,
                "--image", "docker.io/library/eclipse-temurin:23-jdk",
                "--cpu", "2",
                "--memory", "4096",
                "--filesystem-max-memory-usage", "80%",
                "--idle-ttl", "15m",
                "--max-age", "45m",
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

        print(f"[scala-sbx] Installing python3 + Scala {SCALA_VERSION} + prompt_enhancer inside {name}...", flush=True)
        enhancer_b64 = _pack_prompt_enhancer_b64()
        boot_cmd = (
            "set -e; "
            "command -v python3 >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq python3 curl tar >/dev/null); "
            f"curl -fsSL {SCALA_TARBALL_URL} -o /tmp/scala3.tgz; "
            "mkdir -p /opt/scala3 && tar -xzf /tmp/scala3.tgz -C /opt/scala3 --strip-components=1 && rm -f /tmp/scala3.tgz; "
            f"echo '{enhancer_b64}' | base64 -d | tar -xzf - -C /tmp; "
            "cat > /tmp/td_scala_grader.py; "
            "java -version 2>&1 | head -n 1; /opt/scala3/bin/scalac -version 2>&1"
        )
        boot = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--stdin", "--timeout", "240s", "--", boot_cmd],
            input=IN_SANDBOX_SCALA_GRADER_PY,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=260,
        )
        if boot.returncode != 0:
            raise RuntimeError(f"Scala sandbox bootstrap failed: {boot.stderr.strip()} {boot.stdout.strip()}")
        print(f"[scala-sbx] Bootstrap OK: {boot.stdout.strip()}", flush=True)

        if smoke_only:
            sm = subprocess.run(
                ["baseten", "sandbox", "exec", "--name", name, "--timeout", "180s", "--", "python3 /tmp/td_scala_grader.py --smoke-only"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=200,
            )
            print(sm.stderr.strip(), flush=True)
            if sm.returncode != 0:
                raise RuntimeError(f"Scala smoke failed: {sm.stderr} {sm.stdout}")
            return {}

        subs = submissions or []
        payload_str = json.dumps(
            {
                "submissions": subs,
                "run_timeout": run_timeout,
                "compile_timeout": compile_timeout,
                "release_files": release_files or ["test6.jsonl"],
            }
        )
        print(f"[scala-sbx] Uploading {len(subs)} Scala submissions ({len(payload_str) / 1024:.1f} KB)...", flush=True)
        up = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--stdin", "--timeout", "120s", "--", "cat > /tmp/td_scala_submissions.json"],
            input=payload_str,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=150,
        )
        if up.returncode != 0:
            raise RuntimeError(f"Upload failed: {up.stderr.strip()}")

        print(f"[scala-sbx] Running scalac 3.4.2 + streaming test6.jsonl grading inside {name}...", flush=True)
        run = subprocess.run(
            ["baseten", "sandbox", "exec", "--name", name, "--timeout", "1800s", "--", "python3 /tmp/td_scala_grader.py"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1860,
        )
        for ln in run.stderr.splitlines():
            if ln.strip():
                print(ln, flush=True)
        if run.returncode != 0:
            raise RuntimeError(f"In-sandbox Scala grader exited {run.returncode}: {run.stderr[-1200:]}")

        sub_by_id = {s["id"]: s for s in subs}
        out: dict[int, ScalaGradeResult] = {}
        for ln in run.stdout.splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            raw = json.loads(ln)
            sid = raw.get("id")
            if sid in sub_by_id:
                s = sub_by_id[sid]
                out[sid] = _assemble_scala_result(s["code"], raw, s["num_tests"])
        for sid, s in sub_by_id.items():
            if sid not in out:
                out[sid] = ScalaGradeResult(
                    extracted=True, compiled=False, passed=0, total=s["num_tests"], all_passed=False,
                    status="infra_error", error_excerpt="missing result from streaming Scala sandbox grader",
                )
        return out
    finally:
        _cleanup()
        created = False
