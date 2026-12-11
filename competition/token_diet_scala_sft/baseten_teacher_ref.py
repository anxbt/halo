"""Fetch Python 3 reference solutions via Baseten Model APIs (``baseten model-api predict``).

Uses the authenticated ``baseten`` CLI OAuth session directly (zero raw secret handling) and
queries ``deepseek-ai/DeepSeek-V4-Pro-0813`` (or ``--model``) on unsolved problems.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

_BLOCK_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+#-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)

# Baseten published rates ($ / 1M tokens) from `baseten model-api list`
PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
    "zai-org/GLM-5.4": (1.40, 4.40),
    "openai/gpt-oss-120b": (0.10, 0.50),
}


def _extract_code(text: str, lang: str = "python") -> str:
    blocks = _BLOCK_RE.findall(text or "")
    if not blocks:
        return ""
    want = ("python", "py", "python3") if lang == "python" else ("java",)
    matched = [code for tag, code in blocks if tag.strip().lower() in want]
    chosen = matched[-1] if matched else blocks[-1][1]
    return chosen.strip()


def _build_body(problem_row: dict[str, Any], model: str, lang: str, max_tokens: int, reasoning_effort: str | None = None) -> dict[str, Any]:
    # Keep the "### Format:" section: it carries the stdin layout and samples (LeetCode-style rows are not self-evident).
    body = re.sub(r"```scala.*?```", "", problem_row["user_prompt"], flags=re.DOTALL)
    body = body.split("### Answer:")[0].replace("scala program", "Python 3 program").strip()
    fmt = (
        "Write a fast, self-contained Python 3 program (standard library only, no numpy) that reads from standard "
        "input (`sys.stdin`) in exactly the format shown above and writes to standard output (`print`), passing all "
        "hidden edge cases and time limits. Output the complete runnable code inside a single ```python code block."
    )
    body_json = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a Grandmaster competitive programmer writing optimal Python 3 solutions."},
            {"role": "user", "content": f"{body}\n\n### Output Requirement\n{fmt}"},
        ],
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        body_json["reasoning_effort"] = reasoning_effort
    return body_json


def stream_chat(body: dict[str, Any], label: str, timeout_s: int = 1200) -> dict[str, Any]:
    """Stream one chat request through ``baseten model-api predict``, retrying transient errors 3 times.

    Returns content, reasoning, finish_reason, prompt/completion tokens and the last error ("" on success).
    """
    model = body["model"]
    payload = json.dumps(body)
    transient = (
        "connection reset",
        "connection refused",
        "eof",
        "unexpected end",
        "timeout",
        "temporarily",
        "502",
        "503",
        "504",
        "429",
        "broken pipe",
        "stream",
    )
    content = ""
    reasoning = ""
    finish_reason: str | None = None
    ptok = 0
    ctok = 0
    last_err = ""

    for attempt in range(4):
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason = None
        ptok = 0
        ctok = 0
        saw_done = False
        stream_err = ""
        timed_out = False

        proc = subprocess.Popen(
            ["baseten", "model-api", "predict", "--model", model, "--file", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def _kill_on_timeout(p: subprocess.Popen[str] = proc) -> None:
            nonlocal timed_out
            timed_out = True
            try:
                p.kill()
            except OSError:
                pass

        timer = threading.Timer(timeout_s, _kill_on_timeout)
        timer.daemon = True
        timer.start()
        stderr_text = ""
        try:
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    continue
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    stream_err = str(chunk["error"])
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0.get("finish_reason")
                    delta = c0.get("delta") or c0.get("message") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        reasoning_parts.append(rc)
                u = chunk.get("usage") or {}
                if u.get("prompt_tokens"):
                    ptok = int(u["prompt_tokens"])
                if u.get("completion_tokens"):
                    ctok = int(u["completion_tokens"])

            stderr_text = proc.stderr.read()
            proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        ok = (proc.returncode == 0) and not timed_out and not stream_err and (saw_done or finish_reason is not None)
        if ok:
            last_err = ""
            break

        err_pieces = [stderr_text.strip(), stream_err.strip()]
        if timed_out:
            err_pieces.append(f"timeout after {timeout_s}s")
        elif proc.returncode == 0 and not saw_done and finish_reason is None:
            err_pieces.append("unexpected end of SSE stream before [DONE]")
        last_err = " | ".join(p for p in err_pieces if p) or f"exit_code={proc.returncode}"
        err_low = last_err.lower()
        if attempt < 3 and any(t in err_low for t in transient):
            print(
                f"[baseten] {label} transient error (attempt {attempt + 1}/4), retrying in 30s: {last_err[:160]}",
                flush=True,
            )
            time.sleep(30)
            continue
        break

    return {"content": content, "reasoning": reasoning, "finish_reason": finish_reason,
            "prompt_tokens": ptok, "completion_tokens": ctok, "error": last_err}


def _call_one(row: dict[str, Any], model: str, lang: str, max_tokens: int, timeout_s: int = 1200, reasoning_effort: str | None = None) -> dict[str, Any]:
    pid = row["problem_id"]
    res = stream_chat(_build_body(row, model, lang, max_tokens, reasoning_effort), pid, timeout_s)
    content, reasoning, finish_reason = res["content"], res["reasoning"], res["finish_reason"]
    ptok, ctok, last_err = res["prompt_tokens"], res["completion_tokens"], res["error"]

    if last_err and not (content or reasoning):
        return {
            "problem_id": pid,
            "teacher_model": model,
            "lang": lang,
            "code": "",
            "error": last_err[:400],
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "est_cost_usd": 0.0,
        }

    code = _extract_code(content, lang) or _extract_code(reasoning, lang)
    if ctok == 0 and (content or reasoning):
        ctok = max(1, (len(content) + len(reasoning)) // 4)
    pin, pout = PRICING_PER_1M.get(model, (1.5, 4.5))
    cost = (ptok * pin + ctok * pout) / 1e6
    rec: dict[str, Any] = {
        "problem_id": pid,
        "teacher_model": model,
        "lang": lang,
        "code": code,
        "finish_reason": finish_reason,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "est_cost_usd": round(cost, 6),
    }
    if last_err:
        rec["error"] = last_err[:400]
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--graded-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    p.add_argument("--lang", choices=["python", "java"], default="python")
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--timeout-s", type=int, default=1200)
    p.add_argument("--reasoning-effort", default=None)
    p.add_argument("--only-problem-ids", nargs="*", default=None)
    p.add_argument("--only-dryrun", action="store_true")
    p.add_argument("--exclude-dryrun", action="store_true")
    p.add_argument("--include-existing-ref", action="store_true")
    p.add_argument("--verified-refs-jsonl", type=Path, nargs="*", default=[])
    args = p.parse_args()

    pool = [json.loads(l) for l in args.pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only_dryrun:
        pool = [r for r in pool if r.get("is_dryrun_50")]
    if args.exclude_dryrun:
        pool = [r for r in pool if not r.get("is_dryrun_50")]

    passed_pids: set[str] = set()
    for gp in args.graded_jsonl:
        if gp.exists():
            for l in gp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    if obj.get("all_passed"):
                        passed_pids.add(obj["problem_id"])
    for vp in args.verified_refs_jsonl:
        if vp.exists():
            for l in vp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    if obj.get("verified_pass") and obj.get("code"):
                        passed_pids.add(obj["problem_id"])

    existing: dict[str, dict[str, Any]] = {}
    if args.out_jsonl.exists():
        for l in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("code"):
                    existing[r["problem_id"]] = r

    missing = [
        r for r in pool
        if r["problem_id"] not in passed_pids
        and r["problem_id"] not in existing
        and (args.include_existing_ref or not r.get("reference_solution"))
    ]
    if args.only_problem_ids:
        missing = [r for r in missing if r["problem_id"] in set(args.only_problem_ids)]
    print(f"[baseten-teacher] Querying {args.model} ({args.lang}) on {len(missing)} unsolved problems...", flush=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    results = list(existing.values())

    if missing:
        with args.out_jsonl.open("w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(_call_one, row, args.model, args.lang, args.max_tokens, args.timeout_s, args.reasoning_effort) for row in missing]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    results.append(rec)
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    print(
                        f"[baseten-teacher] {idx}/{len(missing)} {rec['problem_id']} "
                        f"has_code={bool(rec.get('code'))} out_tok={rec['completion_tokens']} cost=${rec['est_cost_usd']:.4f}",
                        flush=True,
                    )

    spent = round(sum(float(r.get("est_cost_usd") or 0.0) for r in results), 4)
    with_code = sum(1 for r in results if r.get("code"))
    print(json.dumps({"model": args.model, "total": len(results), "with_code": with_code, "est_baseten_usd": spent}, indent=2), flush=True)


if __name__ == "__main__":
    main()
