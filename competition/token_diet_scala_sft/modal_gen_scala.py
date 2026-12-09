"""Batched RTX-PRO-6000 (96 GB) Modal vLLM generator for Scala 3 training data.

Supports three stages driven by ``--jobs-jsonl``:
  1. ``initial``: 8 drafts per problem (5 low + 3 medium across temps 0.6 / 0.8 / 1.0)
  2. ``repair_and_high``: compiler-repair turns (low/medium) + capped high-effort fallback (12,288 tok)
  3. ``python_bridge``: Python-reference -> Scala 3 translation fallback on remaining misses

Every job specifies its own ``effort``, ``temperature``, ``max_tokens``, ``request_seed``, and ``messages``.
Checkpoints incrementally to Modal volume ``token-diet`` and downloads the output locally on exit.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CACHE = "/mnt/pilot-hf-cache"
VOL_ROOT = Path("/vol/scala_diet")
GPU = "RTX-PRO-6000"
CPU_CORES = 8
HOST_MIB = 96 * 1024
HOURLY_USD = 3600 * (0.000942 + CPU_CORES * 0.0000131 + 96 * 0.00000222)
BUDGET_CAP_USD = 25.0
STREAM_BUDGET_USD = 30.0  # whole streaming run (one container); matches datagen_status OVER_BUDGET
MAX_CONTEXT = 32768
MAX_PROMPT = 12288
PINNED_DATE = "2026-12-08"

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' httpx",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1"})
)
cache = modal.Volume.from_name("hf-cache")
results_vol = modal.Volume.from_name("token-diet")
app = modal.App("token-diet-scala-datagen")


def _parse_harmony_channels(tokenizer: Any, token_ids: list[int]) -> dict[str, Any]:
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    analysis_hdr = encode("<|channel|>analysis<|message|>")
    direct_hdr = encode("<|channel|>final<|message|>")
    transition = encode("<|end|><|start|>assistant<|channel|>final<|message|>")
    end_id = tokenizer.convert_tokens_to_ids("<|return|>")
    special = set(tokenizer.all_special_ids)
    special.update(idx for idx, tok in tokenizer.added_tokens_decoder.items() if tok.special)

    total_tokens = len(token_ids)
    end_idx = total_tokens - 1 if token_ids and token_ids[-1] == end_id else total_tokens

    if token_ids[: len(direct_hdr)] == direct_hdr:
        final_ids = token_ids[len(direct_hdr) : end_idx]
        valid_final = bool(final_ids) and not any(t in special for t in final_ids)
        return {
            "total_tokens": total_tokens,
            "reasoning_tokens": 0,
            "final_tokens": len(final_ids),
            "reasoning_text": "",
            "final_text": tokenizer.decode(final_ids, skip_special_tokens=False) if valid_final else "",
            "valid_harmony": valid_final,
        }

    if token_ids[: len(analysis_hdr)] == analysis_hdr:
        a_start = len(analysis_hdr)
        stop = next((i for i in range(a_start, total_tokens) if token_ids[i] in special), total_tokens)
        analysis_ids = token_ids[a_start:stop]
        reasoning_text = tokenizer.decode(analysis_ids, skip_special_tokens=False)
        if token_ids[stop : stop + len(transition)] != transition:
            return {
                "total_tokens": total_tokens,
                "reasoning_tokens": len(analysis_ids),
                "final_tokens": 0,
                "reasoning_text": reasoning_text,
                "final_text": "",
                "valid_harmony": False,
            }
        f_start = stop + len(transition)
        final_ids = token_ids[f_start:end_idx]
        valid_final = bool(final_ids) and not any(t in special for t in final_ids)
        return {
            "total_tokens": total_tokens,
            "reasoning_tokens": len(analysis_ids),
            "final_tokens": len(final_ids),
            "reasoning_text": reasoning_text,
            "final_text": tokenizer.decode(final_ids, skip_special_tokens=False) if valid_final else "",
            "valid_harmony": valid_final,
        }

    return {
        "total_tokens": total_tokens,
        "reasoning_tokens": 0,
        "final_tokens": 0,
        "reasoning_text": "",
        "final_text": "",
        "valid_harmony": False,
    }


def _await_vllm_ready(proc: subprocess.Popen, log_path: Path, started: float) -> None:
    import httpx

    deadline = time.monotonic() + 15 * 60
    next_log = 0.0
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
                raise RuntimeError(f"vLLM exited ({proc.returncode})\n{tail}")
            try:
                if client.get("http://127.0.0.1:8000/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            now = time.monotonic()
            if now >= next_log:
                elapsed = now - started
                print(f"[boot] elapsed_s={int(elapsed)} est_usd={elapsed * HOURLY_USD / 3600:.2f}", flush=True)
                next_log = now + 30.0
            time.sleep(2.0)
    raise RuntimeError("vLLM startup exceeded 15 minutes")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


SERVED_NAME = "gpt-oss-20b-base"
SNAPSHOT = Path(HF_CACHE) / "hub/models--unsloth--gpt-oss-20b-BF16/snapshots" / REVISION
FN_KW = dict(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=HOST_MIB,
    timeout=14400,
    startup_timeout=420,
    retries=0,
    max_containers=1,
    single_use_containers=True,
    volumes={HF_CACHE: cache, "/vol": results_vol},
)


def _load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    if not (SNAPSHOT / "config.json").is_file():
        raise FileNotFoundError(f"Expected cached base snapshot at {SNAPSHOT}")
    tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    dynamic_date = 'strftime_now("%Y-%m-%d")'
    if dynamic_date in (tokenizer.chat_template or ""):
        tokenizer.chat_template = tokenizer.chat_template.replace(dynamic_date, f'"{PINNED_DATE}"')
    return tokenizer


def _prepare(tokenizer: Any, job: dict[str, Any]) -> dict[str, Any] | None:
    """Render + tokenize one job; None when the prompt is over MAX_PROMPT."""
    rendered = tokenizer.apply_chat_template(
        job["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort=job["reasoning_effort"]
    )
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_PROMPT:
        return None
    return {**job, "prompt_tokens": len(ids), "prompt_ids": ids}


def _start_vllm(log_path: Path, started: float) -> subprocess.Popen:
    vllm_cmd = [
        "vllm", "serve", str(SNAPSHOT),
        "--tokenizer", str(SNAPSHOT),
        "--served-model-name", SERVED_NAME,
        "--host", "127.0.0.1",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", str(MAX_CONTEXT),
        "--max-num-seqs", "128",
        "--max-num-batched-tokens", "16384",
        "--gpu-memory-utilization", "0.92",
        "--seed", "42",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
        "--return-tokens-as-token-ids",
    ]
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(
            vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
        )
    try:
        _await_vllm_ready(proc, log_path, started)
    except BaseException:
        _stop_proc(proc)
        raise
    return proc


async def _generate(client: Any, tokenizer: Any, job: dict[str, Any]) -> dict[str, Any]:
    """One /v1/completions call for a prepared job -> generation record."""
    max_tok = min(int(job["max_tokens"]), MAX_CONTEXT - job["prompt_tokens"])
    resp = await client.post(
        "http://127.0.0.1:8000/v1/completions",
        json={
            "model": SERVED_NAME,
            "prompt": job["prompt_ids"],
            "return_token_ids": True,
            "n": 1,
            "seed": int(job["request_seed"]),
            "max_tokens": max_tok,
            "temperature": float(job["temperature"]),
            "top_p": 1.0,
        },
    )
    resp.raise_for_status()
    choice = resp.json()["choices"][0]
    parsed = _parse_harmony_channels(tokenizer, list(choice["token_ids"]))
    return {
        "attempt_id": job["attempt_id"],
        "parent_attempt_id": job.get("parent_attempt_id"),
        "problem_id": job["problem_id"],
        "stage_kind": job["stage_kind"],
        "turn_index": int(job["turn_index"]),
        "model_id": MODEL,
        "model_revision": REVISION,
        "reasoning_effort": job["reasoning_effort"],
        "temperature": float(job["temperature"]),
        "request_seed": int(job["request_seed"]),
        "prompt_tokens": job["prompt_tokens"],
        "analysis_tokens": parsed["reasoning_tokens"],
        "final_tokens": parsed["final_tokens"],
        "total_output_tokens": parsed["total_tokens"],
        "finish_reason": choice["finish_reason"],
        "valid_harmony": parsed["valid_harmony"],
        "harmony_analysis": parsed["reasoning_text"],
        "harmony_final": parsed["final_text"],
    }


def _load_partial(partial_path: Path) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["attempt_id"]] = rec
        print(f"[resume] Loaded {len(existing)} completed records", flush=True)
    return existing


@app.function(**FN_KW)
def run_generation_remote(run_id: str, jobs: list[dict[str, Any]], concurrency: int = 64) -> dict[str, Any]:
    import httpx

    started = time.monotonic()
    out_dir = VOL_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = _load_tokenizer()

    prepared: list[dict[str, Any]] = []
    skipped_overlong = 0
    for j in jobs:
        pj = _prepare(tokenizer, j)
        if pj is None:
            skipped_overlong += 1
        else:
            prepared.append(pj)

    proc: subprocess.Popen | None = None
    try:
        proc = _start_vllm(out_dir / "vllm.log", started)
        boot_s = round(time.monotonic() - started, 2)
        print(f"[ready] boot_s={boot_s} jobs={len(prepared)} skipped_overlong={skipped_overlong}", flush=True)

        partial_path = out_dir / "generations_partial.jsonl"
        existing = _load_partial(partial_path)

        async def _run_all() -> list[dict[str, Any]]:
            done = len(existing)
            total_toks = sum(r["total_output_tokens"] for r in existing.values())
            gen_start = time.monotonic()
            last_log = gen_start
            last_commit = done
            out_records: list[dict[str, Any]] = list(existing.values())
            pending = [j for j in prepared if j["attempt_id"] not in existing]

            phases = [
                ("low_med", [j for j in pending if j["reasoning_effort"] != "high"], max(1, concurrency)),
                ("high", [j for j in pending if j["reasoning_effort"] == "high"], min(24, max(1, concurrency))),
            ]

            with partial_path.open("a", encoding="utf-8") as pfh:
                async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30.0)) as client:
                    for phase_name, phase_jobs, phase_conc in phases:
                        if not phase_jobs:
                            continue
                        print(f"[phase] {phase_name}: {len(phase_jobs)} jobs @ concurrency={phase_conc}", flush=True)
                        sem = asyncio.Semaphore(phase_conc)

                        async def _one(job: dict[str, Any], _sem: asyncio.Semaphore = sem) -> dict[str, Any]:
                            nonlocal done, total_toks, last_log, last_commit
                            elapsed = time.monotonic() - started
                            if elapsed * HOURLY_USD / 3600.0 > BUDGET_CAP_USD:
                                raise RuntimeError(f"Budget cap ${BUDGET_CAP_USD} reached at {elapsed:.0f}s")
                            async with _sem:
                                rec = await _generate(client, tokenizer, job)
                            pfh.write(json.dumps(rec) + "\n")
                            done += 1
                            total_toks += rec["total_output_tokens"]
                            now = time.monotonic()
                            if now - last_log >= 20.0:
                                rate = total_toks / max(1e-6, now - gen_start)
                                el = now - started
                                print(
                                    f"[gen] {done}/{len(prepared)} ({100*done/max(1,len(prepared)):.1f}%) "
                                    f"tok/s={rate:.1f} est_usd={el * HOURLY_USD / 3600:.2f}",
                                    flush=True,
                                )
                                last_log = now
                            if done - last_commit >= 100:
                                pfh.flush()
                                await results_vol.commit.aio()
                                last_commit = done
                            return rec

                        for coro in asyncio.as_completed([_one(j) for j in phase_jobs]):
                            out_records.append(await coro)

                    pfh.flush()
            await results_vol.commit.aio()
            return out_records

        records = asyncio.run(_run_all())
        final_path = out_dir / "generations.jsonl"
        with final_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        elapsed = time.monotonic() - started
        summary = {
            "run_id": run_id,
            "count": len(records),
            "skipped_overlong": skipped_overlong,
            "elapsed_s": round(elapsed, 2),
            "est_usd": round(elapsed * HOURLY_USD / 3600.0, 3),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        results_vol.commit()
        return {"summary": summary, "records": records}
    finally:
        _stop_proc(proc)
        results_vol.commit()


@app.function(**FN_KW)
def serve_queue(
    run_id: str,
    jobs_q: modal.Queue,
    results_q: modal.Queue,
    concurrency: int = 128,
    idle_exit_s: float = 180.0,  # ~boot time (128 s): idling longer costs more than a re-boot
    budget_usd: float = STREAM_BUDGET_USD,
) -> dict[str, Any]:
    """Long-lived streaming generator for stream_scala_datagen.py.

    Pulls jobs from ``jobs_q`` (the orchestrator keeps it topped up in priority order) and pushes one item per
    job to ``results_q``: a generation record, or ``{"attempt_id", "gen_error"}`` when the job could not run.
    ``None`` on ``jobs_q`` = drain in-flight work and exit. Also exits after ``idle_exit_s`` with nothing to do,
    so a dead orchestrator never leaves the GPU billed until the 4 h timeout.
    """
    import httpx

    started = time.monotonic()
    out_dir = VOL_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = _load_tokenizer()
    partial_path = out_dir / "generations_partial.jsonl"
    existing = _load_partial(partial_path)

    def _usd() -> float:
        return (time.monotonic() - started) * HOURLY_USD / 3600.0

    async def _main(proc: subprocess.Popen) -> dict[str, Any]:
        n_done = n_err = toks = 0
        since_commit = 0
        last_activity = last_log = time.monotonic()
        gen_start = time.monotonic()
        stopping = False
        inflight: set[asyncio.Task] = set()

        async def _one(job: dict[str, Any]) -> dict[str, Any]:
            pj = _prepare(tokenizer, job)
            if pj is None:
                return {"attempt_id": job["attempt_id"], "gen_error": "prompt_overlong"}
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    return await _generate(client, tokenizer, pj)
                except (httpx.HTTPError, KeyError, ValueError) as exc:
                    last_exc = exc
                    await asyncio.sleep(5 * (attempt + 1))
            return {"attempt_id": job["attempt_id"], "gen_error": f"{type(last_exc).__name__}: {last_exc}"[:500]}

        with partial_path.open("a", encoding="utf-8") as pfh:
            async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30.0)) as client:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"vLLM exited ({proc.returncode})")
                    if _usd() > budget_usd:
                        print(f"[stop] budget ${budget_usd} reached", flush=True)
                        break
                    room = concurrency - len(inflight)
                    if not stopping and room > 0:
                        try:
                            got = await jobs_q.get_many.aio(room, block=True, timeout=0.5 if inflight else 5.0)
                        except queue.Empty:
                            got = []
                        for job in got:
                            if job is None:
                                stopping = True
                                continue
                            last_activity = time.monotonic()
                            if job["attempt_id"] in existing:
                                await results_q.put.aio(existing[job["attempt_id"]])
                                continue
                            inflight.add(asyncio.create_task(_one(job)))
                    if inflight:
                        done, inflight = await asyncio.wait(inflight, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
                        out = [t.result() for t in done]
                        if out:
                            last_activity = time.monotonic()
                            for rec in out:
                                if "gen_error" in rec:
                                    n_err += 1
                                    print(f"[gen_error] {rec['attempt_id']}: {rec['gen_error']}", flush=True)
                                else:
                                    pfh.write(json.dumps(rec) + "\n")
                                    existing[rec["attempt_id"]] = rec
                                    n_done += 1
                                    toks += rec["total_output_tokens"]
                                    since_commit += 1
                            await results_q.put_many.aio(out)
                    elif stopping:
                        break
                    elif time.monotonic() - last_activity > idle_exit_s:
                        print(f"[stop] idle for {idle_exit_s:.0f}s", flush=True)
                        break
                    now = time.monotonic()
                    if since_commit >= 100:
                        pfh.flush()
                        await results_vol.commit.aio()
                        since_commit = 0
                    if now - last_log >= 30.0:
                        print(
                            f"[gen] done={n_done} err={n_err} inflight={len(inflight)} "
                            f"tok/s={toks / max(1e-6, now - gen_start):.0f} est_usd={_usd():.2f}",
                            flush=True,
                        )
                        last_log = now
                for t in inflight:
                    t.cancel()
                pfh.flush()
        return {"run_id": run_id, "generated": n_done, "errors": n_err, "elapsed_s": round(time.monotonic() - started, 1), "est_usd": round(_usd(), 3)}

    proc: subprocess.Popen | None = None
    try:
        proc = _start_vllm(out_dir / "vllm.log", started)
        print(f"[ready] boot_s={time.monotonic() - started:.1f}", flush=True)
        summary = asyncio.run(_main(proc))
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        _stop_proc(proc)
        results_vol.commit()


@app.local_entrypoint()
def main(
    run_id: str,
    jobs_jsonl: str,
    out_jsonl: str,
    concurrency: int = 64,
) -> None:
    jobs = [json.loads(line) for line in Path(jobs_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[local] Submitting {len(jobs)} jobs for run_id={run_id}...", flush=True)
    result = run_generation_remote.remote(run_id=run_id, jobs=jobs, concurrency=concurrency)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in result["records"]:
            fh.write(json.dumps(rec) + "\n")
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(result["summary"], indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)
