"""Fetch Python or Java reference solutions from an OpenRouter teacher model for 0-pass Scala problems.

Reads ``OPENROUTER_API_KEY`` (or ``openrouter_api`` / ``openrouter_key``) from ``.env`` without
logging or persisting the secret. Tracks cumulative OpenRouter spend against ``--budget-cap-usd``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

DEFAULT_ENV = Path(__file__).resolve().parents[3] / ".env"
_BLOCK_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+#-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def _load_openrouter_key(env_path: Path) -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip().rstrip("\r")
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip().lower() in ("openrouter_api_key", "openrouter_api", "openrouter_key", "openrouter"):
                val = v.strip().strip('"').strip("'").rstrip("\r\n")
                if val:
                    return val
    raise RuntimeError(f"OpenRouter API key not found in env or {env_path}")


def _extract_code(text: str, lang: str) -> str:
    blocks = _BLOCK_RE.findall(text or "")
    if not blocks:
        return ""
    want = ("python", "py", "python3") if lang == "python" else ("java",)
    matched = [code for tag, code in blocks if tag.strip().lower() in want]
    chosen = matched[-1] if matched else blocks[-1][1]
    return chosen.strip()


def _teacher_prompt(problem_row: dict[str, Any], lang: str) -> list[dict[str, str]]:
    title = problem_row.get("question_title") or ""
    # Strip the Scala suffix from user_prompt and extract raw question statement
    raw_up = problem_row["user_prompt"]
    body = raw_up.split("### Format:")[0].split("```scala")[0].strip()
    if lang == "java":
        fmt = (
            "Write a fast, correct Java 21+ program (`public class Main` reading from stdin and printing to stdout) "
            "that solves this problem and passes all hidden test cases and time limits. "
            "Return the complete program inside a single ```java code block."
        )
    else:
        fmt = (
            "Write a fast, correct Python 3 program (reading from stdin and printing to stdout; handle large input "
            "with `sys.stdin.buffer.read()` if needed) that solves this problem and passes all hidden test cases. "
            "Return the complete program inside a single ```python code block."
        )
    return [
        {"role": "system", "content": f"You are a Grandmaster competitive programmer writing optimal {lang} solutions."},
        {"role": "user", "content": f"{body}\n\n### Requirements\n{fmt}"},
    ]


async def _fetch_all(
    missing_rows: list[dict[str, Any]],
    *,
    api_key: str,
    model: str,
    lang: str,
    max_tokens: int,
    reasoning_effort: str,
    budget_cap_usd: float,
    concurrency: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                existing[r["problem_id"]] = r

    pending = [r for r in missing_rows if r["problem_id"] not in existing]
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in existing.values())
    results = list(existing.values())
    sem = asyncio.Semaphore(max(1, concurrency))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    with out_jsonl.open("a", encoding="utf-8") as fh:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
            async def _one(row: dict[str, Any]) -> dict[str, Any] | None:
                nonlocal total_cost
                if total_cost >= budget_cap_usd:
                    return None
                async with sem:
                    if total_cost >= budget_cap_usd:
                        return None
                    resp = await client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json={
                            "model": model,
                            "messages": _teacher_prompt(row, lang),
                            "temperature": 0.4,
                            "max_tokens": max_tokens,
                            "reasoning": {"effort": reasoning_effort},
                            "usage": {"include": True},
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    msg = data["choices"][0]["message"]
                    text = msg.get("content") or ""
                    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
                    usage = data.get("usage") or {}
                    cost = float(usage.get("cost") or 0.0)
                    total_cost += cost
                    code = _extract_code(text, lang) or _extract_code(reasoning, lang)
                    rec = {
                        "problem_id": row["problem_id"],
                        "teacher_model": model,
                        "lang": lang,
                        "code": code,
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "cost_usd": round(cost, 6),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    print(
                        f"[openrouter] {row['problem_id']} has_code={bool(code)} "
                        f"out_tok={rec['completion_tokens']} cost=${cost:.4f} cum=${total_cost:.4f}",
                        flush=True,
                    )
                    return rec

            for coro in asyncio.as_completed([_one(r) for r in pending]):
                r = await coro
                if r is not None:
                    results.append(r)

    return {"model": model, "lang": lang, "count": len(results), "spent_usd": round(total_cost, 4)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--graded-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--lang", choices=["python", "java"], default="python")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--budget-cap-usd", type=float, default=15.0)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--only-dryrun", action="store_true")
    p.add_argument("--include-existing-ref", action="store_true", help="Also query teacher even if TACO ref existed but failed.")
    p.add_argument("--env-path", type=Path, default=DEFAULT_ENV)
    args = p.parse_args()

    api_key = _load_openrouter_key(args.env_path)
    pool = [json.loads(l) for l in args.pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only_dryrun:
        pool = [r for r in pool if r.get("is_dryrun_50")]

    passed_pids: set[str] = set()
    for gp in args.graded_jsonl:
        if gp.exists():
            for l in gp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    if obj.get("all_passed"):
                        passed_pids.add(obj["problem_id"])

    missing = [
        r for r in pool
        if r["problem_id"] not in passed_pids and (args.include_existing_ref or not r.get("reference_solution"))
    ]
    print(f"[openrouter] Querying {args.model} ({args.lang}) for {len(missing)} unsolved problems (cap=${args.budget_cap_usd:.2f})...")
    summary = asyncio.run(
        _fetch_all(
            missing,
            api_key=api_key,
            model=args.model,
            lang=args.lang,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            budget_cap_usd=args.budget_cap_usd,
            concurrency=args.concurrency,
            out_jsonl=args.out_jsonl,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
