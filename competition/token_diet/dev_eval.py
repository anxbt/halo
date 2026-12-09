"""Measure the same held-out Token Diet questions at the base and during training."""

import asyncio
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from statistics import fmean

import httpx
from math_verify import parse, verify

from halo.data.chat_render import render_generation_prompt, tokenize_rendered
from halo.rewards.graders.token_diet import TokenDietGrader, reference, score_final

DATA = Path(__file__).resolve().parent
SEED = 101
CONCURRENCY = 16
logger = logging.getLogger(__name__)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def row_key(row):
    return row["source"], row["problem_id"]


def score_summary(rows, budget):
    return {
        "questions": len(rows),
        "accuracy": fmean(row["correct"] for row in rows),
        "mean_tokens": fmean(row["tokens"] for row in rows),
        "accuracy_within_budget": fmean(row["correct"] and row["tokens"] <= budget for row in rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
    }


def score_smallmath(metadata, final, tokens, finish_reason):
    if finish_reason not in ("length", "stop"):
        raise ValueError(f"Unexpected SmallMath finish reason {finish_reason!r}")
    if finish_reason == "length" or not final.strip():
        return 0
    predicted = parse(final)
    return int(bool(predicted) and verify(reference(metadata["gold"]), predicted))


def stop_checks(base, current):
    return {
        "accuracy_drop": current["accuracy"] - base["accuracy"] <= -0.05,
        "no_gain": current["accuracy"] <= base["accuracy"]
        and current["accuracy_within_budget"] <= base["accuracy_within_budget"],
    }


def common_stop_checks(probe_history):
    if len(probe_history) < 2:
        return []
    previous, current = probe_history[-2:]
    return [key for key, failed in current["checks"].items() if failed and previous["checks"][key]]


class StopRequested(Exception):
    """The launcher needs the trainer to checkpoint and exit."""


async def generate(trainer, rows, run_dir, step, fold, *, experiment_seed=SEED, score=score_final):
    settings = trainer.args
    tokenizer = trainer.processing_class
    endpoint = settings.vllm_server_base_url.rstrip("/") + "/v1/completions"
    gate = asyncio.Semaphore(CONCURRENCY)
    progress = run_dir / "dev-progress.json"
    stop_file = run_dir / "STOP_REQUESTED"
    started = time.monotonic()
    grader = TokenDietGrader(tokenizer)
    write_json(progress, {"step": step, "fold": fold, "completed": 0, "total": len(rows), "phase": "running"})

    async with httpx.AsyncClient(timeout=httpx.Timeout(240, connect=10)) as client:
        async def one(row):
            source, problem_id = row_key(row)
            seed = int.from_bytes(hashlib.sha256(f"{experiment_seed}|{source}|{problem_id}".encode()).digest()[:4], "big")
            prompt = render_generation_prompt(
                tokenizer, [{"role": "user", "content": row["prompt"]}],
                max_prompt_length=4096, reasoning_effort="low",
            )
            if prompt is None:
                raise ValueError(f"Evaluation prompt {source}/{problem_id} exceeds its token limit")
            ids = tokenize_rendered(tokenizer, prompt, for_generation=True)["input_ids"]
            async with gate:
                if stop_file.exists():
                    raise StopRequested
                response = await client.post(
                    endpoint,
                    json={
                        "prompt": ids, "return_token_ids": True, "n": 1, "seed": seed,
                        "max_tokens": settings.max_completion_length, "temperature": settings.temperature,
                        "top_p": settings.top_p, "top_k": settings.top_k, "min_p": settings.min_p,
                        "repetition_penalty": settings.repetition_penalty,
                    },
                )
                response.raise_for_status()
            choice, = response.json()["choices"]
            completion = choice["token_ids"]
            reason = choice["finish_reason"]
            text = grader.final_text(completion)
            tokens = len(completion)
            correct = score(json.loads(row["solution"]), text, tokens, reason) > 0
            return {
                "source": source, "problem_id": problem_id, "seed": seed, "prompt_tokens": len(ids),
                "tokens": tokens, "correct": correct, "finish_reason": reason, "final": text,
            }

        results = []
        tasks = [asyncio.create_task(one(row)) for row in rows]
        try:
            for task in asyncio.as_completed(tasks):
                results.append(await task)
                write_json(progress, {
                    "step": step, "fold": fold, "completed": len(results), "total": len(rows), "phase": "running",
                })
                if stop_file.exists():
                    raise StopRequested
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    write_json(progress, {
        "step": step, "fold": fold, "completed": len(results), "total": len(rows), "phase": "done",
        "elapsed_seconds": time.monotonic() - started,
    })
    return sorted(results, key=row_key)


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")
    temporary.replace(path)


def evaluate(trainer, step, run_dir):
    """Return an early-stop reason only after confirming a repeated signal on all 599 development rows."""
    out = run_dir / "development"
    out.mkdir(exist_ok=True)
    history_file = out / "history.json"
    probe = read_jsonl(DATA / "dev-100.jsonl")
    full = read_jsonl(DATA / "dev.jsonl")
    probe_ids = {row_key(row) for row in probe}
    try:
        if step == 0:
            if history_file.exists():
                raise RuntimeError("A fresh training run must not replace its development baseline")
            results = asyncio.run(generate(trainer, full, run_dir, step, "full"))
            baseline = math.floor(1.1 * fmean(row["tokens"] for row in results))
            write_rows(out / "step-0000-full.jsonl", results)
            entry = {
                "step": 0, "budget": baseline,
                "probe": score_summary([row for row in results if row_key(row) in probe_ids], baseline),
                "full": score_summary(results, baseline),
            }
            write_json(history_file, [entry])
            logger.info("[development] %s", json.dumps(entry))
            return None

        history = json.loads(history_file.read_text())
        if history[-1]["step"] >= step:
            raise RuntimeError(f"Development history is already at step {history[-1]['step']}")
        base = history[0]
        results = asyncio.run(generate(trainer, probe, run_dir, step, "probe"))
        write_rows(out / f"step-{step:04d}-probe.jsonl", results)
        entry = {"step": step, "probe": score_summary(results, base["budget"])}
        entry["checks"] = stop_checks(base["probe"], entry["probe"])
        history.append(entry)
        repeated = common_stop_checks(history[1:])
        if repeated:
            remainder = [row for row in full if row_key(row) not in probe_ids]
            results += asyncio.run(generate(trainer, remainder, run_dir, step, "confirm"))
            write_rows(out / f"step-{step:04d}-full.jsonl", sorted(results, key=row_key))
            entry["full"] = score_summary(results, base["budget"])
            full_checks = stop_checks(base["full"], entry["full"])
            entry["stop_reasons"] = [reason for reason in repeated if full_checks[reason]]
        write_json(history_file, history)
        logger.info("[development] %s", json.dumps(entry))
        if entry.get("stop_reasons"):
            return "confirmed development stop: " + ", ".join(entry["stop_reasons"])
        return None
    except StopRequested:
        return "budget stop requested during development evaluation"
